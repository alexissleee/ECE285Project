"""
Step 1: collect D_f by running baseline MMD-PP on random problems and recording every candidate batch together with
the higher-priority trajectories (labels are computed at training time).

    cd scripts/failure
    python collect_failure_data.py --num_trials 400

MMD-PP draws B = MMDParams.n_samples candidates per robot and keeps the obstacle-free one with the fewest conflicts;
every discarded candidate that collides with tau_H is a failure sample. Use congested maps / many robots (default:
Conveyor, Drop-Region and Highways with 9-15 robots). Each trial draws a sphere-constraint weight scale from
--constraint_scales (lambda_c = scale * MMDParams.weight_grad_cost_constraints); 1.0 is real MMD-PP, smaller values
yield more failures at the cost of a slight train/test mismatch. The scale is stored in each record.

All tiles are saved into one folder; train_failure_model.py picks the samples of a given tile model.
"""
import argparse
import glob
import os
import time
import traceback
from collections import defaultdict
from datetime import datetime

import torch

from _common import REPO_DIR, sample_problem, make_trial_config, seed_everything, check_models_available
from inference_multi_agent import run_multi_agent_trial


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instances', nargs='+',
                   default=['EnvConveyor2DRobotPlanarDiskRandom', 'EnvDropRegion2DRobotPlanarDiskRandom',
                            'EnvHighways2DRobotPlanarDiskRandom'])
    p.add_argument('--num_agents', nargs='+', type=int, default=[9, 12, 15])
    p.add_argument('--num_trials', type=int, default=400)
    p.add_argument('--constraint_scales', nargs='+', type=float, default=[1.0, 1.0, 0.5, 0.25, 0.1],
                   help='Per-trial lambda_c multipliers, sampled uniformly (repeat a value to weight it).')
    p.add_argument('--out_dir', default=os.path.join(REPO_DIR, 'data_failures'))
    p.add_argument('--seed', type=int, default=100000, help='Keep disjoint from evaluate seeds.')
    p.add_argument('--stop_on_failure', action='store_true',
                   help='Stop a trial at the first robot with no obstacle-free candidate (original MMD-PP). By '
                        'default the remaining robots are still planned, so late-priority robots in hard '
                        'problems are not under-represented in the data.')
    args = p.parse_args()

    check_models_available(args.instances)
    os.makedirs(args.out_dir, exist_ok=True)
    time_str = 'collect_' + datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    gen = torch.Generator().manual_seed(args.seed)
    startt = time.time()
    for k in range(args.num_trials):
        instance = args.instances[int(torch.randint(len(args.instances), (1,), generator=gen))]
        n = args.num_agents[int(torch.randint(len(args.num_agents), (1,), generator=gen))]
        scale = args.constraint_scales[int(torch.randint(len(args.constraint_scales), (1,), generator=gen))]
        trial_seed = args.seed + k
        print(f'\n===== [collect {k + 1}/{args.num_trials}] {instance} n={n} lambda_c scale={scale} '
              f'seed={trial_seed} =====')
        try:
            problem = sample_problem(instance, n, trial_seed)
            cfg = make_trial_config(problem, instance, n, time_str, k, trial_seed,
                                    pp_use_constraints=scale > 0, constraint_weight_scale=scale,
                                    continue_on_failure=not args.stop_on_failure,
                                    failure_data_dir=args.out_dir)
            run_multi_agent_trial(cfg)
        except Exception:
            traceback.print_exc()

    files = glob.glob(os.path.join(args.out_dir, '*.pt'))
    print(f'\nDone in {time.time() - startt:.0f}s. {len(files)} files in {args.out_dir}')
    summarize(args.out_dir)


def summarize(out_dir):
    """Colliding candidates per tile model and per lambda_c scale (the training set is the colliding ones)."""
    from mmd.common.failure_data import collision_threshold
    counts = defaultdict(lambda: [0, 0])  # (model_id, scale) -> [colliding, total]
    for f in glob.glob(os.path.join(out_dir, '*.pt')):
        for rec in torch.load(f, map_location='cpu'):
            scale = rec.get('constraint_weight_scale', 1.0 if rec['used_constraints'] else 0.0)
            for m, mid in enumerate(rec['model_ids']):
                coll = rec['min_dist_per_tile'][:, m] < collision_threshold()
                counts[(mid, scale)][0] += int(coll.sum())
                counts[(mid, scale)][1] += coll.numel()
    print(f'{"model_id":40s} {"lambda_c scale":>14s} {"colliding":>10s} {"total":>8s}')
    for (mid, scale), (c, t) in sorted(counts.items()):
        print(f'{mid:40s} {scale:14g} {c:10d} {t:8d}  ({100 * c / max(t, 1):.1f}%)')


if __name__ == '__main__':
    main()
