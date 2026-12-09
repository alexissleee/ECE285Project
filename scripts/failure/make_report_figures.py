"""
Report figures and tables from the existing evaluation / training outputs (CPU only, no planning).

    cd scripts/failure
    python make_report_figures.py

Writes to results_failure/report/:
    fig_paired_effects       paired difference vs. baseline (same problems) for every variant, 95% bootstrap CI
    fig_training_gap         how much tau_H helps the failure model (val loss without - with tau_H), per encoder
    fig_training_curves      val loss with / without tau_H over training, per encoder (Highways)
    fig_candidates           one robot's 64 MMD candidates: valid / collide with higher-priority robots / hit obstacles
    sweep_<map>/...          per-lambda sweep figures (plot_results.py) for the 20-problem runs
    summary.md               all numbers behind the figures, plus dataset statistics
Edit RUNS below if you add evaluation folders.
"""
import glob
import os
import shutil
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import binomtest, wilcoxon  # noqa: E402

from _common import REPO_DIR  # noqa: E402
from plot_results import PALETTE, TEXT, TEXT_2, GRID, plot_eval  # noqa: E402

EVAL_DIR = os.path.join(REPO_DIR, 'results_failure')
OUT = os.path.join(EVAL_DIR, 'report')
MODELS = os.path.join(REPO_DIR, 'data_trained_models')

# Highways, paired runs (each folder has its own baseline on the same problems).
RUNS = {
    'orig_s500': 'eval_2026-12-03-11-25-10',  # 12 robots, 60 problems: baseline vs fi_fixed_1
    'ctr_s500': 'eval_2026-12-03-15-09-39',  # 12 robots, 60: baseline vs fic_fixed_3/5/10 (relative encoder)
    'ctr_s600': 'eval_2026-12-03-18-28-24',  # 12 robots, 60 new problems: baseline vs fic_fixed_3/5
    'replan_s700': 'eval_2026-12-03-22-41-26',  # 12+15 robots, 40+40: plain replans vs guided replans (fic 5)
    'scale_s900': 'eval_2026-12-08-16-41-21',  # 6/9/12/15 robots, 40 each: baseline vs fic_fixed_5
}
SWEEPS = {'Highways': 'eval_2026-12-03-03-36-41', 'Conveyor': 'eval_2026-12-03-03-36-50'}

# (label, family, [runs], variant)
ROWS = [
    ('Original guidance, λ = 1', 'orig', ['orig_s500'], 'fi_fixed_1'),
    ('Contrastive + relative encoder, λ = 3', 'ctr', ['ctr_s500', 'ctr_s600'], 'fic_fixed_3'),
    ('Contrastive + relative encoder, λ = 5', 'ctr', ['ctr_s500', 'ctr_s600'], 'fic_fixed_5'),
    ('Contrastive + relative encoder, λ = 10', 'ctr', ['ctr_s500'], 'fic_fixed_10'),
    ('Guided re-plans only, λ = 5\n(baseline also re-plans)', 'replan', ['replan_s700'], 'fic_fixed_5'),
]
FAMILY_COLOR = {'orig': PALETTE[1], 'ctr': PALETTE[0], 'replan': PALETTE[2]}
FAMILY_MARKER = {'orig': 's', 'ctr': 'o', 'replan': '^'}


# ----------------------------------------------------------------------------------------------------------------------
def style(ax):
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT_2, labelsize=9)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved', os.path.join(OUT, name + '.{png,pdf}'))


def load_trials(run):
    df = pd.read_csv(os.path.join(EVAL_DIR, RUNS[run], 'trials.csv'))
    df = df[~df['status'].astype(str).str.startswith('ERROR')].copy()
    df['key'] = run + '_' + df['num_agents'].astype(str) + '_' + df['trial'].astype(str)
    return df


def paired(runs, variant):
    df = pd.concat([load_trials(r) for r in runs])
    b = df[df.variant == 'baseline'].set_index('key')
    v = df[df.variant == variant].set_index('key')
    return b.join(v, lsuffix='_b', rsuffix='_v', how='inner')


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    return wilcoxon(d).pvalue if len(d) and np.any(d != 0) else 1.0


def effects_table():
    rows = []
    for label, fam, runs, variant in ROWS:
        j = paired(runs, variant)
        win = int(((j.success_v == 1) & (j.success_b == 0)).sum())
        loss = int(((j.success_v == 0) & (j.success_b == 1)).sum())
        d_succ = (j.success_v - j.success_b) * 100
        if fam == 'replan':  # First attempts are identical by design; the method acts on re-plan batches only.
            d_coll = pd.Series(dtype=float)
        else:
            d_coll = (j.cand_hp_collision_rate_v - j.cand_hp_collision_rate_b) * 100
        rows.append({
            'label': label, 'family': fam, 'n_problems': len(j),
            'robots': '/'.join(str(n) for n in sorted(j.num_agents_b.unique())),
            'success_base': j.success_b.mean(), 'success_var': j.success_v.mean(),
            'wins': win, 'losses': loss, 'p_success': binomtest(win, win + loss).pvalue if win + loss else 1.0,
            'd_success': boot_ci(d_succ),
            'coll_base': j.cand_hp_collision_rate_b.mean(), 'coll_var': j.cand_hp_collision_rate_v.mean(),
            'd_coll': boot_ci(d_coll), 'p_coll': wilcoxon_p(d_coll) if len(d_coll) else np.nan,
            'valid_base': j.cand_valid_rate_b.mean(), 'valid_var': j.cand_valid_rate_v.mean(),
            'p_valid': wilcoxon_p(j.cand_valid_rate_v - j.cand_valid_rate_b) if fam != 'replan' else np.nan,
            'len_base': j.path_length_per_agent_b.mean(), 'len_var': j.path_length_per_agent_v.mean(),
            'acc_base': j.mean_path_acceleration_per_agent_b.mean(),
            'acc_var': j.mean_path_acceleration_per_agent_v.mean(),
            'time_base': j.planning_time_b.mean(), 'time_var': j.planning_time_v.mean(),
        })
    return rows


def fig_paired_effects(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    y = np.arange(len(rows))[::-1]
    panels = [('d_coll', 'p_coll', 'Δ colliding candidates (percentage points)',
               'Candidates colliding with higher-priority robots\n(lower is better)'),
              ('d_success', 'p_success', 'Δ success rate (percentage points)',
               'Planner success\n(higher is better)')]
    for ax, (key, pkey, xlabel, title) in zip(axes, panels):
        ax.axvline(0, color=TEXT_2, linewidth=1.2)
        for yi, r in zip(y, rows):
            m, lo, hi = r[key]
            c = FAMILY_COLOR[r['family']]
            if np.isnan(m):
                ax.annotate('n/a: first attempts identical by design', (0, yi), xytext=(6, 0),
                            textcoords='offset points', color=TEXT_2, fontsize=8, ha='left', va='center')
                continue
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt=FAMILY_MARKER[r['family']], color=c, markersize=7,
                        capsize=3, elinewidth=1.6, markeredgecolor='white', markeredgewidth=1.2)
            p = r[pkey]
            ax.annotate(f'p = {p:.3f}' if p >= 0.001 else 'p < 0.001', (hi, yi), xytext=(6, 0),
                        textcoords='offset points', va='center', fontsize=8, color=TEXT_2)
        style(ax)
        ax.set_xlabel(xlabel, color=TEXT_2)
        ax.set_title(title, color=TEXT, fontsize=10, loc='left')
        lo_all = min(r[key][1] for r in rows if not np.isnan(r[key][0]))
        hi_all = max(r[key][2] for r in rows if not np.isnan(r[key][0]))
        pad = 0.35 * (hi_all - lo_all)
        ax.set_xlim(min(lo_all, 0) - 0.1 * pad, max(hi_all, 0) + pad)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r['label']}  (n = {r['n_problems']})" for r in rows], color=TEXT, fontsize=9)
    fig.suptitle('Highways, paired against MMD-PP on identical problems · mean and 95% bootstrap CI',
                 color=TEXT_2, fontsize=9, y=-0.02)
    fig.tight_layout()
    save(fig, 'fig_paired_effects')


ABS_GROUPS = [  # (group title, [(label, family, runs, variant)])
    ('Without re-planning · 12 robots', [
        ('MMD-PP (baseline)', 'base', ['ctr_s500', 'ctr_s600'], 'baseline'),
        ('Original guidance, λ = 1', 'orig', ['orig_s500'], 'fi_fixed_1'),
        ('Contrastive + relative, λ = 3', 'ctr', ['ctr_s500', 'ctr_s600'], 'fic_fixed_3'),
        ('Contrastive + relative, λ = 5', 'ctr', ['ctr_s500', 'ctr_s600'], 'fic_fixed_5'),
        ('Contrastive + relative, λ = 10', 'ctr', ['ctr_s500'], 'fic_fixed_10'),
    ]),
    ('With up to 3 re-plans · 12 and 15 robots', [
        ('MMD-PP + plain re-plans', 'base', ['replan_s700'], 'baseline'),
        ('MMD-PP + guided re-plans, λ = 5', 'replan', ['replan_s700'], 'fic_fixed_5'),
    ]),
]
BASE_COLOR = '#9e9e9e'


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def abs_rows():
    rows = []
    for g, (title, items) in enumerate(ABS_GROUPS):
        for label, fam, runs, variant in items:
            df = pd.concat([load_trials(r) for r in runs])
            df = df[df.variant == variant]
            n, k = len(df), int(df.success.sum())
            lo, hi = wilson(k, n)
            t = df.planning_time.dropna()
            se = t.std(ddof=1) / np.sqrt(len(t))
            rows.append({'group': g, 'group_title': title, 'label': label, 'family': fam, 'n': n,
                         'success': k / n, 'succ_lo': lo, 'succ_hi': hi,
                         'time': t.mean(), 'time_lo': t.mean() - 1.96 * se, 'time_hi': t.mean() + 1.96 * se,
                         'time_per_robot': (df.planning_time / df.num_agents).mean()})
    return rows


def fig_success_time(rows):
    # y positions with a gap between groups.
    ys, y, prev = [], 0.0, None
    for r in rows:
        if prev is not None and r['group'] != prev:
            y += 0.9
        ys.append(y)
        y += 1.0
        prev = r['group']
    ys = -np.array(ys)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.45 * len(rows) + 1.8), sharey=True)
    panels = [('success', 'succ_lo', 'succ_hi', 'Success rate', lambda v: f'{100 * v:.1f}%', '95% Wilson CI'),
              ('time', 'time_lo', 'time_hi', 'Planning time per problem (s)', lambda v: f'{v:.1f} s', '95% CI')]
    for ax, (k, lo, hi, xlabel, fmt, ci) in zip(axes, panels):
        for yi, r in zip(ys, rows):
            c = BASE_COLOR if r['family'] == 'base' else FAMILY_COLOR[r['family']]
            ax.barh(yi, r[k], height=0.62, color=c, edgecolor='white', linewidth=2)
            ax.errorbar(r[k], yi, xerr=[[r[k] - r[lo]], [r[hi] - r[k]]], fmt='none', ecolor=TEXT_2, capsize=3,
                        elinewidth=1.2)
            ax.annotate(fmt(r[k]), (r[hi], yi), xytext=(5, 0), textcoords='offset points', va='center',
                        fontsize=8, color=TEXT)
        style(ax)
        ax.set_xlabel(f'{xlabel} · {ci}', color=TEXT_2)
        ax.set_xlim(0, max(r[hi] for r in rows) * 1.18)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_xlim(0, 1.12)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{r['label']}  (n = {r['n']})" for r in rows], color=TEXT, fontsize=9)
    # Group headers.
    for g, (title, _) in enumerate(ABS_GROUPS):
        top = max(yv for yv, r in zip(ys, rows) if r['group'] == g)
        axes[0].annotate(title, (0, top + 0.62), xycoords=('axes fraction', 'data'), fontsize=9, color=TEXT_2,
                         fontweight='bold', va='center')
    fig.suptitle('Highways · success rate and planning time (n = problems)', color=TEXT, fontsize=10, x=0.02,
                 ha='left', y=1.02)
    fig.tight_layout()
    save(fig, 'fig_success_time')


# ----------------------------------------------------------------------------------------------------------------------
def scaling_rows(run='scale_s900', variant='fic_fixed_5'):
    j = paired([run], variant)
    rows = []
    for n, g in j.groupby('num_agents_b'):
        win = int(((g.success_v == 1) & (g.success_b == 0)).sum())
        loss = int(((g.success_v == 0) & (g.success_b == 1)).sum())
        d_coll = (g.cand_hp_collision_rate_v - g.cand_hp_collision_rate_b) * 100
        rows.append({'n_agents': int(n), 'n': len(g),
                     'succ_b': g.success_b.mean(), 'succ_v': g.success_v.mean(),
                     'ci_b': wilson(int(g.success_b.sum()), len(g)), 'ci_v': wilson(int(g.success_v.sum()), len(g)),
                     'wins': win, 'losses': loss, 'p_success': binomtest(win, win + loss).pvalue if win + loss else 1.0,
                     'coll_b': g.cand_hp_collision_rate_b.mean(), 'coll_v': g.cand_hp_collision_rate_v.mean(),
                     'd_coll': boot_ci(d_coll), 'p_coll': wilcoxon_p(d_coll),
                     'nofree_b': g.robots_no_free_candidate_b.mean(), 'nofree_v': g.robots_no_free_candidate_v.mean(),
                     'time_b': g.planning_time_b.mean(), 'time_v': g.planning_time_v.mean()})
    return rows


def fig_scaling(rows):
    x = np.array([r['n_agents'] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    for key, ci, label, c, mk, dx in (('succ_b', 'ci_b', 'MMD-PP (baseline)', BASE_COLOR, 's', -0.15),
                                      ('succ_v', 'ci_v', 'Contrastive + relative, λ = 5', PALETTE[0], 'o', 0.15)):
        m = np.array([r[key] for r in rows])
        lo = np.array([r[ci][0] for r in rows])
        hi = np.array([r[ci][1] for r in rows])
        ax.errorbar(x + dx, m, yerr=[m - lo, hi - m], color=c, marker=mk, markersize=8, linewidth=2, capsize=3,
                    markeredgecolor='white', markeredgewidth=1.2, label=label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Success rate · 95% Wilson CI', color=TEXT_2)
    ax.set_title('Planner success (higher is better)', color=TEXT, fontsize=10, loc='left')
    ax = axes[1]
    ax.axhline(0, color=TEXT_2, linewidth=1.2)
    m = np.array([r['d_coll'][0] for r in rows])
    lo = np.array([r['d_coll'][1] for r in rows])
    hi = np.array([r['d_coll'][2] for r in rows])
    ax.errorbar(x, m, yerr=[m - lo, hi - m], color=PALETTE[0], marker='o', markersize=8, linewidth=2, capsize=3,
                markeredgecolor='white', markeredgewidth=1.2)
    for xi, hii, r in zip(x, hi, rows):
        ax.annotate(f"p = {r['p_coll']:.3f}" if r['p_coll'] >= 0.001 else 'p < 0.001', (xi, hii),
                    xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8, color=TEXT_2)
    ax.set_ylim(min(lo.min(), 0) - 0.3, hi.max() + 0.5)
    ax.set_ylabel('Δ colliding candidates (pp)', color=TEXT_2)
    ax.set_title('Candidates colliding with higher-priority robots,\nguided − baseline (lower is better)',
                 color=TEXT, fontsize=10, loc='left')
    for ax in axes:
        style(ax)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xlim(x.min() - 1.2, x.max() + 1.2)
        ax.set_xlabel('Number of robots', color=TEXT_2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=TEXT, loc='lower left')
    fig.suptitle(f"Highways · {rows[0]['n']} paired problems per robot count · Δ: mean and 95% bootstrap CI",
                 color=TEXT_2, fontsize=9, y=-0.02)
    fig.tight_layout()
    save(fig, 'fig_scaling')


# ----------------------------------------------------------------------------------------------------------------------
ENCODERS = [  # (folder suffix, label, how "without tau_H" was evaluated)
    ('-Failure', 'Global encoder', 'τ_H pathway bypassed'),
    ('-FailureCtr', 'Global encoder\n+ context dropout', 'learned null context'),
    ('-FailureRel', 'Relative encoder\n+ context dropout', 'learned null context'),
]


def load_history(model_id, suffix):
    f = os.path.join(MODELS, model_id + suffix, 'failure_args.yaml')
    if not os.path.exists(f):
        return None, None
    with open(f) as fh:
        fa = yaml.safe_load(fh)
    return fa, pd.DataFrame(fa.get('history', []))


def gap_rows():
    rows = []
    for model_id, mname in [('EnvHighways2D-RobotPlanarDisk', 'Highways'), ('EnvConveyor2D-RobotPlanarDisk', 'Conveyor')]:
        for suffix, label, how in ENCODERS:
            fa, h = load_history(model_id, suffix)
            if h is None or h.empty:
                continue
            best = h.loc[h['val_failure_model'].idxmin()]
            rows.append({'map': mname, 'encoder': label.replace('\n', ' '), 'label': label, 'without': how,
                         'best_step': int(best['step']), 'val_with': best['val_failure_model'],
                         'val_without': best['val_failure_model_no_ctx'], 'val_success_model': best['val_success_model'],
                         'gap': best['val_failure_model_no_ctx'] - best['val_failure_model'],
                         'n_train': fa.get('n_train'), 'n_val': fa.get('n_val'), 'history': h})
    return rows


def fig_training_gap(rows):
    hw = [r for r in rows if r['map'] == 'Highways']
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    y = np.arange(len(hw))[::-1]
    vals = [r['gap'] * 1e3 for r in hw]
    # Bypassing the pathway also removes a learned constant offset, so that bar is not a measure of tau_H use.
    colors = ['#bdbdbd' if 'bypassed' in r['without'] else PALETTE[0] for r in hw]
    ax.barh(y, vals, height=0.55, color=colors, edgecolor='white', linewidth=2)
    for yi, r, v in zip(y, hw, vals):
        note = '\n(upper bound: also removes a constant offset)' if 'bypassed' in r['without'] else ''
        ax.annotate(f'{v:.2f}  ({100 * r["gap"] / r["val_without"]:.2f}%){note}', (v, yi), xytext=(5, 0),
                    textcoords='offset points', va='center', fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['label']}\n({r['without']})" for r in hw], fontsize=8, color=TEXT)
    style(ax)
    ax.set_xlim(0, max(vals) * 1.9)
    ax.set_xlabel('Val loss without τ_H − with τ_H  (×10⁻³)', color=TEXT_2)
    ax.set_title('How much the failure model uses the higher-priority trajectories\n'
                 'Highways, best checkpoint, held-out planning problems', color=TEXT, fontsize=10, loc='left')
    save(fig, 'fig_training_gap')


def fig_training_curves(rows):
    hw = [r for r in rows if r['map'] == 'Highways']
    fig, axes = plt.subplots(1, len(hw), figsize=(3.6 * len(hw), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, hw):
        h = r['history']
        ax.plot(h['step'], h['val_failure_model'], color=PALETTE[0], marker='o', markersize=5, linewidth=2,
                markeredgecolor='white', label='with τ_H')
        ax.plot(h['step'], h['val_failure_model_no_ctx'], color=PALETTE[1], marker='s', markersize=5, linewidth=2,
                markeredgecolor='white', label='without τ_H')
        ax.axvline(r['best_step'], color='#bdbdbd', linewidth=1.2, linestyle='--')
        style(ax)
        ax.grid(axis='y', color=GRID, linewidth=0.8)
        ax.set_title(f"{r['label'].replace(chr(10), ' ')}\nwithout = {r['without']}", color=TEXT, fontsize=9,
                     loc='left')
        ax.set_xlabel('Training step', color=TEXT_2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axes[0].set_ylabel('Validation denoising loss', color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, fontsize=9, labelcolor=TEXT,
               bbox_to_anchor=(0.5, 1.1))
    fig.suptitle('Failure-model validation loss (Highways; dashed = saved checkpoint)', color=TEXT_2, fontsize=9,
                 y=-0.03)
    fig.tight_layout()
    save(fig, 'fig_training_curves')


# ----------------------------------------------------------------------------------------------------------------------
def dataset_stats():
    from mmd.common.failure_data import collision_threshold
    counts = defaultdict(lambda: [0, 0, 0])  # (map, scale) -> [colliding, total, records]
    n_files = defaultdict(int)
    for f in glob.glob(os.path.join(REPO_DIR, 'data_failures', '*.pt')):
        recs = torch.load(f, map_location='cpu')
        for rec in recs:
            scale = rec.get('constraint_weight_scale', 1.0)
            for m, mid in enumerate(rec['model_ids']):
                coll = rec['min_dist_per_tile'][:, m] < collision_threshold()
                key = (mid.replace('-RobotPlanarDisk', '').replace('Env', '').replace('2D', ''), scale)
                counts[key][0] += int(coll.sum())
                counts[key][1] += coll.numel()
                counts[key][2] += 1
        if recs:
            n_files[recs[0]['instance_name']] += 1
    return counts, n_files


def pick_candidate_record(rng_seed=3):
    """A Highways record at real MMD-PP settings (lambda_c scale 1) with a mix of outcomes."""
    from mmd.common.failure_data import collision_threshold
    files = sorted(glob.glob(os.path.join(REPO_DIR, 'data_failures', '*Highways*.pt')))
    rng = np.random.default_rng(rng_seed)
    for f in rng.permutation(files):
        for rec in torch.load(f, map_location='cpu'):
            if rec.get('constraint_weight_scale', 1.0) != 1.0 or rec['tau_H'].shape[0] < 3:
                continue
            coll = (rec['min_dist_per_tile'][:, 0] < collision_threshold())
            free = rec['obstacle_free'].bool()
            if 8 <= int(coll.sum()) <= 24 and int((free & ~coll).sum()) >= 15:
                return f, rec
    return None, None


def fig_candidates():
    from torch_robotics.environments.env_highways_2d import EnvHighways2D
    from mmd.common.failure_data import collision_threshold
    f, rec = pick_candidate_record()
    if rec is None:
        print('No suitable record for fig_candidates')
        return
    env = EnvHighways2D(tensor_args={'device': 'cpu', 'dtype': torch.float32}, precompute_sdf_obj_fixed=False)
    off = rec['transforms'][0].numpy()
    trajs = rec['trajs_raw'][..., :2].numpy()
    tau = rec['tau_H'][..., :2].numpy()
    coll = (rec['min_dist_per_tile'][:, 0] < collision_threshold()).numpy()
    free = rec['obstacle_free'].bool().numpy()
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    env.render(ax)
    groups = [(free & ~coll, PALETTE[0], f'Valid candidate ({int((free & ~coll).sum())})', 0.55),
              (coll, PALETTE[1], f'Collides with higher-priority robot → D_f ({int(coll.sum())})', 0.9),
              (~free & ~coll, '#9e9e9e', f'Hits obstacle ({int((~free & ~coll).sum())})', 0.5)]
    for mask, c, lab, a in groups:
        for k, i in enumerate(np.where(mask)[0]):
            p = trajs[i] + off
            ax.plot(p[:, 0], p[:, 1], color=c, linewidth=1.0, alpha=a, label=lab if k == 0 else None)
    for k, p in enumerate(tau):
        p = p + off
        ax.plot(p[:, 0], p[:, 1], color=TEXT, linewidth=2.2, linestyle='--', label='Higher-priority robots τ_H' if k == 0 else None)
        ax.plot(p[0, 0], p[0, 1], 'o', color=TEXT, markersize=4)
    s, g = trajs[0, 0] + off, trajs[0, -1] + off
    ax.plot(*s, marker='o', color=PALETTE[2], markersize=9, markeredgecolor='white', label='Start / goal of robot i', linestyle='none')
    ax.plot(*g, marker='*', color=PALETTE[2], markersize=13, markeredgecolor='white', linestyle='none')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
    ax.set_title(f'One MMD-PP call: robot {rec["agent_id"]} of {rec["num_agents"]}, 64 candidates\n'
                 f'(Highways, {rec["tau_H"].shape[0]} higher-priority robots)', color=TEXT, fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    save(fig, 'fig_candidates')
    print('  record from', os.path.basename(f))


# ----------------------------------------------------------------------------------------------------------------------
def pct(x):
    return f'{100 * x:.1f}%'


def ci_str(t, unit=' pp'):
    m, lo, hi = t
    return 'n/a' if np.isnan(m) else f'{m:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}]'


def pstr(p):
    return '' if p is None or np.isnan(p) else ('< 0.001' if p < 0.001 else f'{p:.3f}')


def write_summary(eff, gaps, counts, n_files, absr, scal):
    L = ['# Failure-informed MMD-PP: numbers for the report', '',
         'All comparisons are paired: each variant and its baseline solve the identical problems with identical '
         'sampling seeds. Δ = variant − baseline. CIs: 95% bootstrap over problems. p: exact sign test on discordant '
         'problems (success), Wilcoxon signed-rank (rates).', '',
         '## Main comparison (Highways)', '',
         '| Variant | Robots | Problems | Success (base → var) | Wins / losses | p | Colliding candidates (base → var) '
         '| Δ colliding | p | Valid candidates (base → var) | p |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in eff:
        coll = 'n/a' if r['family'] == 'replan' else f"{pct(r['coll_base'])} → {pct(r['coll_var'])}"
        valid = 'n/a' if r['family'] == 'replan' else f"{pct(r['valid_base'])} → {pct(r['valid_var'])}"
        L.append(f"| {r['label'].replace(chr(10), ' ')} | {r['robots']} | {r['n_problems']} | "
                 f"{pct(r['success_base'])} → {pct(r['success_var'])} | {r['wins']} / {r['losses']} | "
                 f"{pstr(r['p_success'])} | {coll} | {ci_str(r['d_coll'])} | {pstr(r['p_coll'])} | {valid} | "
                 f"{pstr(r['p_valid'])} |")
    L += ['', '## Success rate and planning time (Highways)', '',
          '| Setting | Variant | Problems | Success [95% CI] | Planning time s [95% CI] | Time per robot s |',
          '|---|---|---|---|---|---|']
    for r in absr:
        L.append(f"| {r['group_title']} | {r['label']} | {r['n']} | {pct(r['success'])} "
                 f"[{pct(r['succ_lo'])}, {pct(r['succ_hi'])}] | {r['time']:.1f} [{r['time_lo']:.1f}, "
                 f"{r['time_hi']:.1f}] | {r['time_per_robot']:.2f} |")
    L += ['', '## Scaling with the number of robots (Highways, contrastive + relative encoder, λ = 5)', '',
          '| Robots | Problems | Success (base → var) | Wins / losses | p | Colliding candidates (base → var) | '
          'Δ colliding | p | Robots with no obstacle-free candidate, per problem (base → var) | '
          'Planning time s (base → var) |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for r in scal:
        L.append(f"| {r['n_agents']} | {r['n']} | {pct(r['succ_b'])} → {pct(r['succ_v'])} | {r['wins']} / "
                 f"{r['losses']} | {pstr(r['p_success'])} | {pct(r['coll_b'])} → {pct(r['coll_v'])} | "
                 f"{ci_str(r['d_coll'])} | {pstr(r['p_coll'])} | {r['nofree_b']:.3f} → {r['nofree_v']:.3f} | "
                 f"{r['time_b']:.1f} → {r['time_v']:.1f} |")
    L += ['', '## Path quality and cost (same pairs)', '',
          '| Variant | Path length / robot (base → var) | Mean acceleration (base → var) | Planning time s (base → var) |',
          '|---|---|---|---|']
    for r in eff:
        L.append(f"| {r['label'].replace(chr(10), ' ')} | {r['len_base']:.3f} → {r['len_var']:.3f} | "
                 f"{r['acc_base']:.4f} → {r['acc_var']:.4f} | {r['time_base']:.1f} → {r['time_var']:.1f} |")
    L += ['', '## Does the failure model use τ_H? (best checkpoint, held-out problems)', '',
          '| Map | Encoder | "Without τ_H" means | Best step | Val loss with τ_H | Val loss without | Gap | '
          'Success model on same data | Train / val samples |',
          '|---|---|---|---|---|---|---|---|---|']
    for g in gaps:
        L.append(f"| {g['map']} | {g['encoder']} | {g['without']} | {g['best_step']} | {g['val_with']:.5f} | "
                 f"{g['val_without']:.5f} | {g['gap']:.5f} ({100 * g['gap'] / g['val_without']:.2f}%) | "
                 f"{g['val_success_model']:.5f} | {g['n_train']} / {g['n_val']} |")
    L += ['', '## Failure dataset D_f (all candidates recorded during collection)', '',
          'Files per instance: ' + ', '.join(f'{k}: {v}' for k, v in sorted(n_files.items())), '',
          '| Map | λ_c scale | MMD calls | Candidates | Colliding (= D_f) |', '|---|---|---|---|---|']
    tot = defaultdict(lambda: [0, 0, 0])
    for (m, s), (c, t, n) in sorted(counts.items()):
        L.append(f'| {m} | {s:g} | {n} | {t} | {c} ({100 * c / max(t, 1):.1f}%) |')
        for i, v in enumerate((c, t, n)):
            tot[m][i] += v
    for m, (c, t, n) in sorted(tot.items()):
        L.append(f'| **{m} total** | | {n} | {t} | {c} ({100 * c / max(t, 1):.1f}%) |')
    path = os.path.join(OUT, 'summary.md')
    with open(path, 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('Saved', path)


def main():
    os.makedirs(OUT, exist_ok=True)
    eff = effects_table()
    fig_paired_effects(eff)
    absr = abs_rows()
    fig_success_time(absr)
    scal = scaling_rows()
    fig_scaling(scal)
    gaps = gap_rows()
    fig_training_gap(gaps)
    fig_training_curves(gaps)
    fig_candidates()
    for name, d in SWEEPS.items():
        src = os.path.join(EVAL_DIR, d)
        if os.path.exists(src):
            plot_eval(src)  # Writes into <src>/figures; copied below.
            dst = os.path.join(OUT, f'sweep_{name}')
            os.makedirs(dst, exist_ok=True)
            for f in glob.glob(os.path.join(src, 'figures', '*')):
                shutil.copy(f, os.path.join(dst, os.path.basename(f)))
    counts, n_files = dataset_stats()
    write_summary(eff, gaps, counts, n_files, absr, scal)


if __name__ == '__main__':
    main()
