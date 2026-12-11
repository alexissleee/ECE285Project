"""
Offline test for the version-2 (blocking) failure model, before any planning runs.

For every held-out robot decision (same problem split as training), score each valid candidate with the failure
model and ask: does the score rank blocking candidates above safe ones? Reported as the within-decision ROC AUC
(0.5 = chance), next to the simple rules from build_blocking_dataset.py.

Scores (higher = looks more like a blocking failure), from denoising errors with shared noise / timesteps:
    vs_success   : err_success - err_failure(lines)        (failure model explains it better than the success model)
    contrastive  : err_failure(null) - err_failure(lines)  (the later robots' lines make it more failure-like)

    python score_blocking.py --model_id EnvHighways2D-RobotPlanarDisk --failure_suffix=-FailureBlock
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from _common import REPO_DIR
from mmd.common.failure_data import BlockingTrajectoryDataset
from mmd.models.diffusion_models.failure_guidance import load_failure_diffusion_model, null_context
from train_failure_model import load_success


@torch.no_grad()
def denoise_err(model, ds, idxs, t, noise, ctx_mode):
    """Per-sample denoising error [len(idxs)] for given timesteps t and noise (endpoints excluded)."""
    x0, ctx, _ = ds.collate(idxs)
    x_t = model.q_sample(x0, t, noise)
    if ctx_mode is None:
        c = None
    else:
        c = model.context_model(null_context(ctx) if ctx_mode == 'null' else ctx)
    eps = model.model(x_t, t, c)
    return ((eps - noise)[:, 1:-1] ** 2).mean(dim=(1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_id', default='EnvHighways2D-RobotPlanarDisk')
    ap.add_argument('--failure_suffix', default='-FailureBlock')
    ap.add_argument('--n_draws', type=int, default=16, help='Noise/timestep draws per candidate (averaged).')
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0, help='Must match the training --seed for a held-out split.')
    args = ap.parse_args()
    tensor_args = {'device': 'cuda', 'dtype': torch.float32}

    success_args, dataset, success_model, _ = load_success(args.model_id, tensor_args)
    fdir = os.path.join(REPO_DIR, 'data_trained_models', args.model_id + args.failure_suffix)
    failure_model = load_failure_diffusion_model(fdir, success_args, dataset.state_dim, dataset.n_support_points,
                                                 tensor_args)
    data_file = os.path.join(REPO_DIR, 'data_blocking', args.model_id.split('-')[0] + '.pt')
    full = BlockingTrajectoryDataset(data_file, dataset, include_safe=True, tensor_args=tensor_args)
    samples = torch.load(data_file, map_location='cpu', weights_only=False)['samples']  # same order as `full`
    _, val = full.split_by_problem(args.val_frac, seed=args.seed)
    print(f'Held-out candidates: {len(val)} ({int(full.labels[val].sum())} blocking)')

    g = torch.Generator(device='cuda').manual_seed(0)
    T = success_model.n_diffusion_steps
    scores = defaultdict(lambda: np.zeros(len(val)))
    bs = 512
    for s in range(0, len(val), bs):
        b = val[s:s + bs]
        acc = defaultdict(float)
        for _ in range(args.n_draws):
            t = torch.randint(0, T, (len(b),), device='cuda', generator=g)
            noise = torch.randn((len(b), dataset.n_support_points, dataset.state_dim), device='cuda', generator=g)
            e_s = denoise_err(success_model, full, b, t, noise, None)
            e_f = denoise_err(failure_model, full, b, t, noise, 'ctx')
            e_n = denoise_err(failure_model, full, b, t, noise, 'null')
            acc['vs_success'] = acc['vs_success'] + (e_s - e_f)
            acc['contrastive'] = acc['contrastive'] + (e_n - e_f)
            acc['vs_success_null_ctx'] = acc['vs_success_null_ctx'] + (e_s - e_n)
        for k, v in acc.items():
            scores[k][s:s + len(b)] = (v / args.n_draws).cpu().numpy()

    # Simple rule for reference: path length.
    trajs = torch.stack([samples[i]['traj'] for i in val])
    scores['path_length (rule)'] = torch.linalg.norm(trajs[:, 1:, :2] - trajs[:, :-1, :2], dim=-1).sum(1).numpy()

    labels = np.array([bool(samples[i]['label']) for i in val])
    groups = defaultdict(list)
    for k, i in enumerate(val):
        groups[samples[i]['group']].append(k)
    mixed = [ix for ix in groups.values() if 0 < labels[ix].sum() < len(ix)]
    print(f'Held-out decisions with both blocking and safe options: {len(mixed)}')
    print(f"{'score':<26}{'within-decision AUC':>22}{'pooled AUC':>12}")
    for k, sc in scores.items():
        auc_w = np.mean([roc_auc_score(labels[ix], sc[ix]) for ix in mixed])
        print(f'{k:<26}{auc_w:>22.3f}{roc_auc_score(labels, sc):>12.3f}')
    # Would picking the lowest-score candidate avoid blocking more often than a random valid pick?
    print('\nPick the least failure-like candidate in each mixed decision -> fraction that block:')
    rnd = np.mean([labels[ix].mean() for ix in mixed])
    print(f"  {'random valid candidate':<26}{rnd:.3f}")
    for k, sc in scores.items():
        print(f'  {k:<26}{np.mean([labels[ix][np.argmin(sc[ix])] for ix in mixed]):.3f}')


if __name__ == '__main__':
    main()
