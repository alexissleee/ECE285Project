"""
Diagnostic: did the failure model learn something *collision-specific*, or only the style of planner outputs?

    cd scripts/failure
    python diagnose_failure_model.py --model_id EnvConveyor2D-RobotPlanarDisk

Uses the held-out (validation) planning problems of train_failure_model.py (same split) and compares, on candidates
from those problems:
    C = candidates that collided with a higher-priority robot (what the failure model was trained on)
    N = candidates that did not collide (never seen in training)

Every sample is scored by every model with the same noise and timesteps (paired), averaged over --draws draws.

Readouts:
    Loss table            mean denoising loss per model on C and on N.
    Collision gap         [log L_f(N) - log L_f(C)] - [log L_s(N) - log L_s(C)]. How much more (relatively) the
                          failure model prefers colliding over non-colliding candidates than the success model does.
                          Log scale so a uniform style-shift shrink counts as 0. ~0 => no collision knowledge.
    Context gap           same, failure model vs itself without tau_H. > 0 => tau_H helps specifically on C.
    AUC                   per-sample score (L_s - L_f) used to classify C vs N. 0.5 = chance.
"""
import argparse
import os

import numpy as np
import torch

from _common import REPO_DIR, DEFAULT_MODEL_ID, seed_everything
from train_failure_model import load_success
from mmd.common.failure_data import FailureTrajectoryDataset
from mmd.models.diffusion_models.failure_guidance import load_failure_diffusion_model, FAILURE_MODEL_SUFFIX


@torch.no_grad()
def per_sample_losses(models, ds, idxs, draws, batch_size, seed):
    """Returns {name: [len(idxs)] mean loss over draws}. models: {name: (diffusion_model, use_context)}."""
    out = {name: torch.zeros(len(idxs)) for name in models}
    any_model = next(iter(models.values()))[0]
    g = torch.Generator(device=ds.trajs.device).manual_seed(seed)
    for s in range(0, len(idxs), batch_size):
        b = idxs[s:s + batch_size]
        x0, ctx, _ = ds.collate(b)
        for _ in range(draws):
            t = torch.randint(0, any_model.n_diffusion_steps, (len(b),), device=x0.device, generator=g)
            noise = torch.randn(x0.shape, device=x0.device, generator=g)
            x_t = any_model.q_sample(x0, t, noise)
            for name, (m, use_ctx) in models.items():
                c = m.context_model(ctx) if (use_ctx and m.context_model is not None) else None
                eps = m.model(x_t, t, c)
                err = ((eps - noise)[:, 1:-1] ** 2).mean(dim=(1, 2)).cpu()  # Exclude inpainted endpoints.
                out[name][s:s + len(b)] += err / draws
    return out


def auc(scores_pos, scores_neg):
    """P(score of a random positive > score of a random negative) (Mann-Whitney U / AUC)."""
    s = np.concatenate([scores_pos, scores_neg])
    ranks = s.argsort().argsort() + 1.0
    r_pos = ranks[:len(scores_pos)].sum()
    n_p, n_n = len(scores_pos), len(scores_neg)
    return (r_pos - n_p * (n_p + 1) / 2) / (n_p * n_n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', default=DEFAULT_MODEL_ID)
    p.add_argument('--data_dir', default=None)
    p.add_argument('--failure_dir', default=None, help='Default: data_trained_models/<model_id>-Failure')
    p.add_argument('--val_frac', type=float, default=0.1, help='Must match train_failure_model.py.')
    p.add_argument('--seed', type=int, default=0, help='Must match train_failure_model.py.')
    p.add_argument('--max_per_class', type=int, default=3000)
    p.add_argument('--draws', type=int, default=8)
    args = p.parse_args()

    seed_everything(args.seed)
    tensor_args = {'device': 'cuda', 'dtype': torch.float32}
    data_dir = args.data_dir or os.path.join(REPO_DIR, 'data_failures')
    failure_dir = args.failure_dir or os.path.join(REPO_DIR, 'data_trained_models', args.model_id + FAILURE_MODEL_SUFFIX)

    success_args, dataset, success_model, _ = load_success(args.model_id, tensor_args)
    failure_model = load_failure_diffusion_model(failure_dir, success_args, dataset.state_dim,
                                                 dataset.n_support_points, tensor_args)

    # 1) Reproduce the training split (failures only) to find the held-out problems.
    ds_fail = FailureTrajectoryDataset(data_dir, args.model_id, dataset, tensor_args=tensor_args)
    _, val_idxs = ds_fail.split_by_problem(args.val_frac, seed=args.seed)
    val_files = set(ds_fail.groups[val_idxs].tolist())
    del ds_fail
    # 2) Load ALL candidates (colliding and not) of those held-out problems only.
    ds = FailureTrajectoryDataset(data_dir, args.model_id, dataset, include_successes=True,
                                  only_files=val_files, tensor_args=tensor_args)
    labels = ds.labels.numpy()
    rng = np.random.default_rng(args.seed)
    pos = np.flatnonzero(labels)
    neg = np.flatnonzero(~labels)
    pos = rng.choice(pos, min(len(pos), args.max_per_class), replace=False)
    neg = rng.choice(neg, min(len(neg), args.max_per_class), replace=False)
    print(f'\nHeld-out problems: {len(val_files)} | colliding candidates (C): {len(pos)} | '
          f'non-colliding (N): {len(neg)}  (subsampled to <= {args.max_per_class} each)')

    models = {'success': (success_model, False), 'failure': (failure_model, True),
              'failure_no_ctx': (failure_model, False)}
    idxs = np.concatenate([pos, neg]).tolist()
    L = per_sample_losses(models, ds, idxs, args.draws, batch_size=512, seed=args.seed)
    L = {k: v.numpy() for k, v in L.items()}
    nP = len(pos)
    C = {k: v[:nP] for k, v in L.items()}
    N = {k: v[nP:] for k, v in L.items()}

    def se(x):
        return x.std(ddof=1) / np.sqrt(len(x))

    print(f'\n{"model":18s} {"loss on C (collide)":>22s} {"loss on N (no collide)":>24s} {"N - C":>10s}')
    for k in models:
        print(f'{k:18s} {C[k].mean():14.4f} ± {se(C[k]):.4f} {N[k].mean():16.4f} ± {se(N[k]):.4f} '
              f'{N[k].mean() - C[k].mean():10.4f}')

    # Log scale: the failure model shrinks loss roughly multiplicatively everywhere (style shift), and a uniform
    # shrink would fake a positive gap on a linear scale. On log scale a uniform shrink gives exactly 0.
    lC = {k: np.log(v) for k, v in C.items()}
    lN = {k: np.log(v) for k, v in N.items()}

    def log_did(f, s, ic=slice(None), inn=slice(None)):
        return (lN[f][inn].mean() - lC[f][ic].mean()) - (lN[s][inn].mean() - lC[s][ic].mean())

    did = log_did('failure', 'success')
    did_noctx = log_did('failure_no_ctx', 'success')
    ctx_gap = log_did('failure', 'failure_no_ctx')
    boots = []
    for _ in range(1000):
        ip, ineg = rng.integers(0, nP, nP), rng.integers(0, len(neg), len(neg))
        boots.append(log_did('failure', 'success', ip, ineg))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    auc_full = auc(C['success'] - C['failure'], N['success'] - N['failure'])
    auc_noctx = auc(C['success'] - C['failure_no_ctx'], N['success'] - N['failure_no_ctx'])
    auc_ctx_only = auc(C['failure_no_ctx'] - C['failure'], N['failure_no_ctx'] - N['failure'])

    print('\nGaps are on log-loss scale: +0.05 ~ the model fits C about 5% better, relative to N, than the reference.')
    print(f'Collision gap, failure vs success      : {did:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]')
    print(f'Collision gap, failure(no ctx) vs succ.: {did_noctx:+.4f}')
    print(f'Context gap, failure vs failure(no ctx): {ctx_gap:+.4f}   (tau_H helps more on C)')
    print(f'AUC  C vs N, score = L_s - L_f          : {auc_full:.3f}')
    print(f'AUC  C vs N, score = L_s - L_f(no ctx)  : {auc_noctx:.3f}')
    print(f'AUC  C vs N, score = L_f(no ctx) - L_f  : {auc_ctx_only:.3f}   (tau_H alone)')

    share_ctx = ctx_gap / did if did > 0 else float('nan')
    print(f'\nFailure-correlated signal : {"yes" if lo > 0 and auc_full > 0.6 else "weak"} '
          f'(gap {did:+.3f}, AUC {auc_full:.2f})')
    print(f'Of which from tau_H        : {ctx_gap:+.3f} (~{100 * share_ctx:.0f}% of the gap); the rest is '
          f'context-free (what colliding trajectories look like on their own)')


if __name__ == '__main__':
    main()
