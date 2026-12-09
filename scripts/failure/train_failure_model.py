"""
Step 2: train the interaction-conditioned failure diffusion model p_theta_f(tau_i | c_i, tau_H_i) on D_f.

    cd scripts/failure
    python train_failure_model.py --steps 30000

L_f = E_{(tau_0, tau_H) ~ D_f, eps, k} || eps - eps_theta_f(sqrt(abar_k) tau_0 + sqrt(1 - abar_k) eps, k, c_i, E_phi(tau_H)) ||^2

The U-Net is warm-started from the success model (same noise schedule, same normalization), and the interaction
pathway is zero-initialized, so training learns only how failures differ from successes given tau_H.
Output: data_trained_models/<model_id>-Failure/{failure_args.yaml, failure_model_ema_state_dict.pth}
"""
import argparse
import copy
import os
import time

import numpy as np
import torch

from _common import REPO_DIR, DEFAULT_MODEL_ID, seed_everything
from mmd.common.failure_data import FailureTrajectoryDataset, collision_threshold
from mmd.models import TemporalUnet, UNET_DIM_MULTS
from mmd.models.diffusion_models.failure_guidance import (build_failure_diffusion_model, init_failure_from_success,
                                                          save_failure_diffusion_model, FAILURE_MODEL_SUFFIX,
                                                          null_context)
from mmd.trainer import get_dataset, get_model
from mmd.utils.loading import load_params_from_yaml


def load_success(model_id, tensor_args):
    model_dir = os.path.join(REPO_DIR, 'data_trained_models', model_id)
    args = load_params_from_yaml(os.path.join(model_dir, 'args.yaml'))
    train_subset, *_ = get_dataset(dataset_class='TrajectoryDataset', use_extra_objects=True,
                                   obstacle_cutoff_margin=0.01, **args, tensor_args=tensor_args)
    dataset = train_subset.dataset
    unet_cfg = dict(state_dim=dataset.state_dim, n_support_points=dataset.n_support_points,
                    unet_input_dim=args['unet_input_dim'], dim_mults=UNET_DIM_MULTS[args['unet_dim_mults_option']])
    model = get_model(model_class=args['diffusion_model_class'], model=TemporalUnet(**unet_cfg),
                      tensor_args=tensor_args, variance_schedule=args['variance_schedule'],
                      n_diffusion_steps=args['n_diffusion_steps'], predict_epsilon=args['predict_epsilon'], **unet_cfg)
    ckpt = 'ema_model_current_state_dict.pth' if args['use_ema'] else 'model_current_state_dict.pth'
    state_dict = torch.load(os.path.join(model_dir, 'checkpoints', ckpt), map_location=tensor_args['device'])
    model.load_state_dict(state_dict)
    model.eval()
    return args, dataset, model, state_dict


@torch.no_grad()
def eval_loss(model, ds, idxs, batch_size, use_context=True, seed=0, null_ctx=False):
    """Mean denoising loss with fixed noise/timesteps (comparable across models).
    null_ctx: feed the masked-out 'no robots' context instead of tau_H (for models trained with --ctx_dropout)."""
    g = torch.Generator(device=ds.trajs.device).manual_seed(seed)
    total, n = 0.0, 0
    for s in range(0, len(idxs), batch_size):
        b = idxs[s:s + batch_size]
        x0, ctx, hard = ds.collate(b)
        if null_ctx:
            ctx = null_context(ctx)
        t = torch.randint(0, model.n_diffusion_steps, (len(b),), device=x0.device, generator=g)
        noise = torch.randn(x0.shape, device=x0.device, generator=g)
        x_t = model.q_sample(x0, t, noise)
        c = model.context_model(ctx) if (use_context and model.context_model is not None) else None
        eps = model.model(x_t, t, c)
        # Exclude inpainted endpoints (they are overwritten at sampling time).
        total += ((eps - noise)[:, 1:-1] ** 2).mean().item() * len(b)
        n += len(b)
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_id', default=DEFAULT_MODEL_ID)
    p.add_argument('--data_dir', default=None,
                   help='Default: data_failures/ (shared by all maps; samples are filtered by --model_id per tile).')
    p.add_argument('--out_dir', default=None, help='Default: data_trained_models/<model_id><suffix>')
    p.add_argument('--suffix', default=FAILURE_MODEL_SUFFIX,
                   help='Model folder suffix, e.g. -FailureCtr for a contrastive model (keeps the old one intact).')
    p.add_argument('--ctx_dropout', type=float, default=0.0,
                   help='Fraction of samples trained with tau_H masked out, so the model also learns eps_f(null). '
                        'Needed for contrastive guidance (e.g. 0.2).')
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--ema_decay', type=float, default=0.995)
    p.add_argument('--ctx_emb_dim', type=int, default=64)
    p.add_argument('--encoder', default='global', choices=['global', 'rel'],
                   help="'global': encode tau_H alone (original). 'rel': encode tau_H relative to the trajectory "
                        "being denoised (relative position/distance per robot and timestep).")
    p.add_argument('--collision_dist', type=float, default=None,
                   help=f'Min-distance threshold for a failure label. Default 2 * robot radius '
                        f'({collision_threshold():.3f}).')
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--no_init_from_success', action='store_true')
    p.add_argument('--eval_every', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    seed_everything(args.seed)
    tensor_args = {'device': 'cuda', 'dtype': torch.float32}
    data_dir = args.data_dir or os.path.join(REPO_DIR, 'data_failures')
    out_dir = args.out_dir or os.path.join(REPO_DIR, 'data_trained_models', args.model_id + args.suffix)

    success_args, dataset, success_model, success_sd = load_success(args.model_id, tensor_args)
    ds = FailureTrajectoryDataset(data_dir, args.model_id, dataset, collision_dist=args.collision_dist,
                                  tensor_args=tensor_args)
    print(f'Failure samples: {len(ds)} from {ds.n_records} records')

    train_idxs, val_idxs = ds.split_by_problem(args.val_frac, seed=args.seed)
    print(f'Train samples: {len(train_idxs)}  val samples: {len(val_idxs)} (split by planning problem)')

    model = build_failure_diffusion_model(success_args, dataset.state_dim, dataset.n_support_points,
                                          ctx_emb_dim=args.ctx_emb_dim, tensor_args=tensor_args,
                                          encoder=args.encoder)
    if not args.no_init_from_success:
        n_loaded, new_keys = init_failure_from_success(model, success_sd)
        print(f'Warm-started {n_loaded} tensors from the success model; new: {len(new_keys)}')
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    val_success = eval_loss(success_model, ds, val_idxs, 512, use_context=False)
    print(f'[val] success model on failure data: {val_success:.5f}')
    history = []
    best_val = float('inf')
    startt = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        b = [train_idxs[i] for i in np.random.randint(0, len(train_idxs), args.batch_size)]
        x0, ctx, hard = ds.collate(b)
        if args.ctx_dropout > 0:
            drop = torch.rand(ctx['mask'].shape[0], device=ctx['mask'].device) < args.ctx_dropout
            ctx['mask'][drop] = False
            ctx['tau_H'][drop] = 0.0
        loss, _ = model.loss(x0, ctx, hard)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema_decay).add_(pm.detach(), alpha=1 - args.ema_decay)

        if step % args.eval_every == 0 or step == args.steps:
            v_ctx = eval_loss(ema, ds, val_idxs, 512, use_context=True)
            # Same model with the interaction context removed: how much does tau_H help?
            # (With --ctx_dropout this is the learned null context, i.e. the eps_f(null) used for guidance.)
            v_noctx = eval_loss(ema, ds, val_idxs, 512, use_context=args.ctx_dropout > 0,
                                null_ctx=args.ctx_dropout > 0)
            history.append({'step': step, 'train_loss': loss.item(), 'val_failure_model': v_ctx,
                            'val_failure_model_no_ctx': v_noctx, 'val_success_model': val_success})
            print(f'step {step:6d} | train {loss.item():.5f} | val failure {v_ctx:.5f} '
                  f'(no ctx {v_noctx:.5f}) | success {val_success:.5f} | {time.time() - startt:.0f}s')
            failure_args = {
                'model_id': args.model_id, 'ctx_emb_dim': args.ctx_emb_dim, 'encoder': args.encoder,
                'steps': step, 'lr': args.lr,
                'batch_size': args.batch_size, 'ema_decay': args.ema_decay,
                'collision_dist': args.collision_dist if args.collision_dist is not None else collision_threshold(),
                'n_train': len(train_idxs), 'n_val': len(val_idxs), 'data_dir': data_dir,
                'init_from_success': not args.no_init_from_success, 'ctx_dropout': args.ctx_dropout,
                'history': history,
            }
            if v_ctx < best_val:
                best_val = v_ctx
                save_failure_diffusion_model(out_dir, ema, failure_args)
            save_failure_diffusion_model(out_dir, ema, failure_args, tag='last')
    print(f'Saved best (val {best_val:.5f}) to {out_dir}')


if __name__ == '__main__':
    main()
