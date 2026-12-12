"""
Step 3: compare baseline MMD-PP against failure-informed MMD-PP on identical problems and sampling seeds.

    cd scripts/failure
    python evaluate_failure_guidance.py --num_agents 3 6 9 --num_trials 20 --scales 0.5 1.0 2.0 --alphas 1.0

Metrics (per trial, then averaged per variant x num_agents):
    cand_hp_collision_rate  Main generative metric: fraction of the 64 candidates of each robot (first call, robots with
                            >= 1 higher-priority robot) that collide with a higher-priority robot.
    cand_valid_rate         Fraction that are obstacle-free AND higher-priority-collision-free.
    success                 Full planner success (no collisions in the final solution).
    planning_time, num_replans, path_length_per_agent, mean_path_acceleration_per_agent
Outputs: results_failure/<time>/{trials.csv, summary.csv}
"""
import argparse
import os
import traceback
from datetime import datetime

import pandas as pd

from _common import REPO_DIR, sample_problem, make_trial_config, check_models_available
from inference_multi_agent import run_multi_agent_trial
from mmd.common.experiments import TrialSuccessStatus


def build_variants(args):
    variants = [] if args.no_baseline else [('baseline', False, None)]
    prefix = 'fic' if args.contrastive else 'fi'
    common = {'form': args.form, 't_min': args.t_min, 'contrastive': args.contrastive,
              'failure_model_suffix': args.failure_suffix}
    for s in args.scales:
        variants.append((f'{prefix}_fixed_{s:g}', True, {'scale': s, 'adaptive': False, **common}))
    for a in args.alphas:
        variants.append((f'{prefix}_adaptive_{a:g}', True, {'adaptive': True, 'alpha': a, **common}))
    return variants


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instance', default='EnvConveyor2DRobotPlanarDiskRandom')
    p.add_argument('--num_agents', nargs='+', type=int, default=[9, 12, 15])
    p.add_argument('--num_trials', type=int, default=20)
    p.add_argument('--scales', nargs='*', type=float, default=[0.5, 1.0, 2.0], help='Fixed lambda values.')
    p.add_argument('--alphas', nargs='*', type=float, default=[1.0], help='Adaptive lambda alpha values.')
    p.add_argument('--form', default='cfg', choices=['cfg', 'report'])
    p.add_argument('--t_min', type=int, default=0)
    p.add_argument('--contrastive', action='store_true',
                   help='eps = eps_s + lambda * (eps_f(null) - eps_f(tau_H)). Needs a model trained with '
                        '--ctx_dropout; use with --failure_suffix -FailureCtr. Variants are named fic_*.')
    p.add_argument('--failure_suffix', default='-Failure', help='Failure model folder suffix.')
    p.add_argument('--failure_context', default='higher', choices=['higher', 'lower_lines'],
                   help="Failure-model context. 'higher' (version 1): paths of robots already planned. "
                        "'lower_lines' (version 2, blocking model, e.g. --failure_suffix=-FailureBlock): straight "
                        "start->goal lines of the robots still to be planned.")
    p.add_argument('--no_baseline', action='store_true',
                   help='Skip the baseline variant (e.g. if it was already run with the same --seed).')
    p.add_argument('--no_constraints', action='store_true',
                   help='Disable MMD sphere-constraint guidance (pure generative comparison).')
    p.add_argument('--max_replans', type=int, default=0)
    p.add_argument('--guide_replans_only', action='store_true',
                   help='Use failure guidance only on re-plans (needs --max_replans > 0). The first attempt is plain '
                        'MMD; the baseline variant re-plans with plain MMD too (same budget).')
    p.add_argument('--replan_mode', default='fresh', choices=['fresh', 'refine', 'alternate'],
                   help="Re-plans (needs --max_replans > 0): 'fresh' = new noise (MMD-PP); 'refine' = noise the best "
                        "near-miss to --refine_t and denoise again (SDEdit); 'alternate' = refine on re-plans 1, 3, .. "
                        "and fresh on 2, 4, ... Applies to every variant, baseline too.")
    p.add_argument('--refine_t', type=int, default=10, help='Noise level for --replan_mode refine (of 25 steps).')
    p.add_argument('--stop_on_failure', action='store_true',
                   help='Stop a trial at the first robot with no obstacle-free candidate (original MMD-PP). By '
                        'default planning continues so every variant measures every robot; success/failure '
                        'outcomes are identical either way.')
    p.add_argument('--strict_obstacles', action='store_true',
                   help='Re-check obstacles on the smoothed trajectories MMD actually uses (original MMD checks only '
                        'the raw samples, so returned paths can clip walls). Applies to every variant.')
    p.add_argument('--render_animation', action='store_true',
                   help='Save an animated GIF per trial (slow; use with few trials).')
    p.add_argument('--runtime_limit', type=float, default=180)
    p.add_argument('--seed', type=int, default=0, help='Keep disjoint from the collection seeds (default 1000+).')
    args = p.parse_args()
    from mmd.config.mmd_params import MMDParams
    MMDParams.check_obstacles_after_smoothing = args.strict_obstacles
    if args.guide_replans_only and args.max_replans == 0:
        p.error('--guide_replans_only needs --max_replans > 0')
    if args.replan_mode != 'fresh' and args.max_replans == 0:
        p.error('--replan_mode refine/alternate needs --max_replans > 0')
    check_models_available([args.instance], need_failure_model=bool(args.scales or args.alphas),
                           failure_suffix=args.failure_suffix)

    time_str = 'eval_' + datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    out_dir = os.path.join(REPO_DIR, 'results_failure', time_str)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'args.txt'), 'w') as f:
        f.write(str(vars(args)))
    variants = build_variants(args)

    rows = []
    for n in args.num_agents:
        for k in range(args.num_trials):
            trial_seed = args.seed + 1000 * n + k
            for name, use_fg, fg_kwargs in variants:
                print(f'\n===== [eval] n={n} trial={k} variant={name} =====')
                row = {'variant': name, 'num_agents': n, 'trial': k, 'seed': trial_seed}
                try:
                    problem = sample_problem(args.instance, n, trial_seed)  # Same problem for every variant.
                    cfg = make_trial_config(problem, args.instance, n, f'{time_str}_{name}', k, trial_seed,
                                            runtime_limit=args.runtime_limit, use_failure_guidance=use_fg,
                                            failure_guidance_kwargs=fg_kwargs, pp_max_replans=args.max_replans,
                                            pp_use_constraints=not args.no_constraints,
                                            continue_on_failure=not args.stop_on_failure)
                    cfg.render_animation = args.render_animation
                    cfg.pp_guide_replans_only = args.guide_replans_only
                    cfg.pp_failure_context = args.failure_context
                    cfg.pp_replan_mode = args.replan_mode
                    cfg.pp_refine_t = args.refine_t
                    r = run_multi_agent_trial(cfg)
                    st = r.pp_stats or {}
                    row.update({
                        'success': int(r.success_status == TrialSuccessStatus.SUCCESS),
                        'status': r.success_status.name,
                        'num_collisions_in_solution': r.num_collisions_in_solution,
                        'planning_time': r.planning_time,
                        'cand_hp_collision_rate': st.get('cand_hp_collision_rate'),
                        'cand_valid_rate': st.get('cand_valid_rate'),
                        'cand_obstacle_free_rate': st.get('cand_obstacle_free_rate'),
                        'num_replans': st.get('num_replans'),
                        'num_refines': st.get('num_refines', 0),
                        'replan_hp_collision_rate': st.get('replan_hp_collision_rate'),
                        'replan_valid_rate': st.get('replan_valid_rate'),
                        'robots_no_free_candidate': st.get('num_robots_no_free_candidate'),
                        'path_length_per_agent': r.path_length_per_agent if r.success_status else None,
                        'mean_path_acceleration_per_agent':
                            r.mean_path_acceleration_per_agent if r.success_status else None,
                        'fg_lambda_mean': _mean([c['fg_lambda_mean'] for c in st.get('per_call', [])]),
                        'fg_cos_mean': _mean([c['fg_cos_mean'] for c in st.get('per_call', [])]),
                    })
                except Exception as e:
                    traceback.print_exc()
                    row.update({'success': 0, 'status': f'ERROR: {e}'})
                rows.append(row)
                pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'trials.csv'), index=False)

    df = pd.DataFrame(rows)
    metrics = ['success', 'cand_hp_collision_rate', 'cand_valid_rate', 'robots_no_free_candidate',
               'num_collisions_in_solution',
               'planning_time', 'num_replans', 'num_refines', 'replan_hp_collision_rate', 'replan_valid_rate',
               'path_length_per_agent', 'mean_path_acceleration_per_agent',
               'fg_lambda_mean', 'fg_cos_mean']
    summary = df.groupby(['num_agents', 'variant'])[[m for m in metrics if m in df]].mean(numeric_only=True)
    summary.to_csv(os.path.join(out_dir, 'summary.csv'))
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary)
    print('Saved to', out_dir)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


if __name__ == '__main__':
    main()
