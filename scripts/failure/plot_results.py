"""
Step 4: report figures. Reads outputs of evaluate_failure_guidance.py and train_failure_model.py.

    cd scripts/failure
    python plot_results.py --eval_dir ../../results_failure/<time>
    python plot_results.py --eval_dir ../../results_failure/<time> --train_dirs \
        ../../data_trained_models/EnvConveyor2D-RobotPlanarDisk-Failure ../../data_trained_models/EnvHighways2D-RobotPlanarDisk-Failure

Several --eval_dir values are allowed (e.g. one per map); each gets its own figures.
Writes PNG + PDF to <eval_dir>/figures/ (training curves go to <train_dir>/figures/).

Figures (one metric per figure, x = number of robots, one line per variant, error bars = standard error over trials):
    success_rate        full MMD-PP success (no robot-robot collision in the solution)
    cand_collision      fraction of the B candidates colliding with a higher-priority robot (main generative metric)
    cand_valid          fraction of candidates that are obstacle-free and collision-free
    planning_time       seconds per problem
    overview            the first three side by side
    training_curves     val loss: failure model with / without tau_H, and the success model (reference)
"""
import argparse
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# Default categorical palette, slots 1-8 in fixed order. Colour follows the variant, never its rank.
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']  # Secondary encoding so identity is never colour-alone.
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'

METRICS = {
    'success': ('Success rate', 'Planner success rate', True),
    'cand_hp_collision_rate': ('Colliding candidates', 'Candidates colliding with higher-priority robots', True),
    'cand_valid_rate': ('Valid candidates', 'Candidates free of obstacles and robots', True),
    'robots_no_free_candidate': ('Robots', 'Robots with no obstacle-free candidate', False),
    'planning_time': ('Planning time (s)', 'Planning time per problem', False),
}
FILE_NAMES = {'success': 'success_rate', 'cand_hp_collision_rate': 'cand_collision',
              'cand_valid_rate': 'cand_valid', 'robots_no_free_candidate': 'robots_no_free_candidate',
              'planning_time': 'planning_time'}


def variant_order(variants):
    """baseline first, then fixed lambdas ascending, then adaptive alphas ascending, then anything else."""
    def key(v):
        if v == 'baseline':
            return (0, 0.0, v)
        for i, prefix in enumerate(['fi_fixed_', 'fi_adaptive_', 'fic_fixed_', 'fic_adaptive_'], start=1):
            if v.startswith(prefix):
                try:
                    return (i, float(v[len(prefix):]), v)
                except ValueError:
                    pass
        return (5, 0.0, v)
    return sorted(variants, key=key)


def pretty(v):
    if v == 'baseline':
        return 'MMD-PP (baseline)'
    if v.startswith('fi_fixed_'):
        return f'Failure-informed, λ = {v[len("fi_fixed_"):]}'
    if v.startswith('fi_adaptive_'):
        return f'Failure-informed, adaptive α = {v[len("fi_adaptive_"):]}'
    if v.startswith('fic_fixed_'):
        return f'Contrastive FI, λ = {v[len("fic_fixed_"):]}'
    if v.startswith('fic_adaptive_'):
        return f'Contrastive FI, adaptive α = {v[len("fic_adaptive_"):]}'
    return v


def style_axes(ax, ylabel, percent):
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT_2, labelsize=9)
    if percent:
        ax.set_ylim(-0.02, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def plot_metric(ax, df, metric, colors, variants):
    agents = sorted(df['num_agents'].unique())
    n_v = len(variants)
    # Small horizontal dodge so error bars of different variants don't overlap.
    spacing = np.diff(agents).min() if len(agents) > 1 else 1
    width = 0.25 * spacing / max(n_v - 1, 1)  # All variants together span 25% of the gap between robot counts.
    for k, v in enumerate(variants):
        sub = df[df['variant'] == v]
        g = sub.groupby('num_agents')[metric]
        mean = g.mean().reindex(agents)
        se = (g.std(ddof=1) / np.sqrt(g.count())).reindex(agents).fillna(0)
        x = np.array(agents, dtype=float) + (k - (n_v - 1) / 2) * width
        ax.errorbar(x, mean.values, yerr=se.values, color=colors[v], marker=MARKERS[variants.index(v) % 8],
                    markersize=6, linewidth=2, capsize=3, elinewidth=1.2,
                    markeredgecolor='white', markeredgewidth=1.2, label=pretty(v))
    ax.set_xticks(agents)
    ax.set_xlabel('Number of robots', color=TEXT_2)


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved', os.path.join(out_dir, name + '.{png,pdf}'))


def instance_label(eval_dir):
    args_file = os.path.join(eval_dir, 'args.txt')
    if os.path.exists(args_file):
        try:
            args = eval(open(args_file).read(), {'__builtins__': {}})
            inst = args.get('instance', '')
            tag = ', no sphere constraints' if args.get('no_constraints') else ''
            return inst.replace('RobotPlanarDisk', ' / ').replace('Env', '').strip(' /') + tag
        except Exception:
            pass
    return os.path.basename(os.path.normpath(eval_dir))


def plot_eval(eval_dir):
    df = pd.read_csv(os.path.join(eval_dir, 'trials.csv'))
    df = df[~df['status'].astype(str).str.startswith('ERROR')]
    variants = variant_order(df['variant'].unique())
    colors = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(variants)}
    out_dir = os.path.join(eval_dir, 'figures')
    label = instance_label(eval_dir)
    n_trials = df.groupby(['num_agents', 'variant']).size().min()

    for metric, (ylabel, title, percent) in METRICS.items():
        if metric not in df or df[metric].isna().all():
            continue
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        plot_metric(ax, df, metric, colors, variants)
        style_axes(ax, ylabel, percent)
        ax.set_title(f'{title}\n{label} · {n_trials} trials per point', color=TEXT, fontsize=10, loc='left')
        # Legend outside the plot area so it can never cover data.
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        save(fig, out_dir, FILE_NAMES[metric])

    # Overview: three key metrics side by side, one shared legend above.
    keys = [m for m in ('success', 'cand_hp_collision_rate', 'cand_valid_rate') if m in df and not df[m].isna().all()]
    if keys:
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6))
        axes = np.atleast_1d(axes)
        for ax, m in zip(axes, keys):
            plot_metric(ax, df, m, colors, variants)
            style_axes(ax, METRICS[m][0], METRICS[m][2])
            ax.set_title(METRICS[m][1], color=TEXT, fontsize=10, loc='left')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=min(len(labels), 5), frameon=False, fontsize=9,
                   labelcolor=TEXT, bbox_to_anchor=(0.5, 1.08))
        fig.suptitle(f'{label} · {n_trials} trials per point', color=TEXT_2, fontsize=9, y=-0.02)
        fig.tight_layout()
        save(fig, out_dir, 'overview')


def plot_training(train_dir):
    with open(os.path.join(train_dir, 'failure_args.yaml')) as f:
        fa = yaml.safe_load(f)
    hist = pd.DataFrame(fa.get('history', []))
    if hist.empty:
        print('No training history in', train_dir)
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    series = [('val_failure_model', 'Failure model (with τ_H)', PALETTE[0], 'o'),
              ('val_failure_model_no_ctx', 'Failure model (τ_H removed)', PALETTE[1], 's')]
    for col, name, c, mk in series:
        ax.plot(hist['step'], hist[col], color=c, linewidth=2, marker=mk, markersize=5,
                markeredgecolor='white', markeredgewidth=1, label=name)
    ref = hist['val_success_model'].iloc[0]
    ax.axhline(ref, color=TEXT_2, linewidth=1.2, linestyle='--', label='Success model (reference)')
    ax.set_xlabel('Training step', color=TEXT_2)
    style_axes(ax, 'Validation denoising loss', percent=False)
    ax.set_title(f'Failure model training · {fa.get("model_id", "")}\n'
                 f'{fa.get("n_train", "?")} train / {fa.get("n_val", "?")} val failures '
                 f'(val = unseen problems)', color=TEXT, fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    save(fig, os.path.join(train_dir, 'figures'), 'training_curves')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--eval_dir', nargs='*', default=[], help='results_failure/<time> folder(s)')
    p.add_argument('--train_dirs', nargs='*', default=[], help='data_trained_models/<model_id>-Failure folder(s)')
    args = p.parse_args()
    if not args.eval_dir and not args.train_dirs:
        p.error('Give --eval_dir and/or --train_dirs.')
    for d in args.eval_dir:
        plot_eval(d)
    for d in args.train_dirs:
        plot_training(d)


if __name__ == '__main__':
    main()
