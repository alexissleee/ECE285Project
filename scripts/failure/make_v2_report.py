"""
Figures and numbers for version 2: failure-guided refinement of re-plans.

Compares, on the same problems (paired by trial seed):
  - MMD-PP as published (no re-plans),
  - MMD-PP + fresh re-plans (same extra budget, plain success-model sampling),
  - ours: re-plans alternate between SDEdit refinement of the best near-miss steered by the failure diffusion model
    (contrastive, relative encoder, cosine-adaptive lambda, alpha = 8) and fresh samples.

Writes failure_mmd_results_v2/{numbers.md, figures/}. Run IDs are set in RUNS below.
    python make_v2_report.py
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, wilcoxon  # noqa: E402

from _common import REPO_DIR  # noqa: E402
from plot_results import PALETTE, TEXT, TEXT_2, GRID  # noqa: E402

EVAL_DIR = os.path.join(REPO_DIR, 'results_failure')
OUT = os.path.join(REPO_DIR, 'failure_mmd_results_v2')
BASE_COLOR = '#9e9e9e'

# Confirmation set: seed 3100, Highways, 15 and 18 robots, 100 problems each, scored with --strict_obstacles
# (obstacles re-checked after MMD's post-sampling smoothing, for every method). Method chosen beforehand on the
# development set (seed 2100, 12 and 15 robots; original scoring).
CONFIRM = {
    'MMD-PP (paper, no re-plans)': ('eval_2026-12-11-23-27-07', 'baseline'),
    'MMD-PP + fresh re-plans': ('eval_2026-12-11-23-27-09', 'baseline'),
    'Ours: failure-guided refinement': ('eval_2026-12-11-23-27-13', 'fic_adaptive_8'),
}
DEV = {
    'MMD-PP + fresh re-plans': ('eval_2026-12-08-23-41-51', 'baseline'),
    'Refine only, fixed λ = 5': ('eval_2026-12-08-23-41-56', 'fic_fixed_5'),
    'Refine only, cosine-adaptive α = 8': ('eval_2026-12-08-23-41-56', 'fic_adaptive_8'),
    'Alternate refine / fresh, cosine-adaptive α = 8': ('eval_2026-12-09-05-07-39', 'fic_adaptive_8'),
}
COLORS = [BASE_COLOR, PALETTE[1], PALETTE[0]]


def load(run, variant):
    df = pd.read_csv(os.path.join(EVAL_DIR, run, 'trials.csv'))
    assert not df.status.astype(str).str.startswith('ERROR').any(), run
    return df[df.variant == variant].set_index('seed')


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def boot_ci(x, B=10000, seed=0):
    m = np.random.default_rng(seed).choice(x, size=(B, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def sign_test(a, b):
    """Paired success: b vs a. Returns wins, losses, exact two-sided p."""
    a, b = a.astype(bool), b.astype(bool)
    w, l = int((b & ~a).sum()), int((a & ~b).sum())
    return w, l, (binomtest(w, w + l).pvalue if w + l else 1.0)


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bdbdbd')
    ax.tick_params(colors=TEXT_2, labelsize=9)


def save(fig, name):
    os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, 'figures', f'{name}.{ext}'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('Saved', name)


def fig_success(dfs, ns):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = list(dfs)
    w = 0.26
    for i, name in enumerate(names):
        for g, n in enumerate(ns):
            s = dfs[name][dfs[name].num_agents == n].success
            k, m = int(s.sum()), len(s)
            lo, hi = wilson(k, m)
            x = g + (i - 1) * (w + 0.02)
            ax.bar(x, k / m, width=w, color=COLORS[i], edgecolor='white', linewidth=2,
                   label=name if g == 0 else None)
            ax.errorbar(x, k / m, yerr=[[k / m - lo], [hi - k / m]], color=TEXT_2, capsize=3, linewidth=1)
            ax.annotate(f'{k / m:.1%}', (x, hi), xytext=(0, 3), textcoords='offset points', ha='center',
                        fontsize=8, color=TEXT)
    ax.set_xticks(range(len(ns)), [f'{n} robots' for n in ns])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Success rate · 95% Wilson CI', color=TEXT_2)
    ax.set_title('Planner success, Highways, 100 new problems per robot count', color=TEXT, fontsize=10,
                 loc='left')
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc='upper right', labelcolor=TEXT)
    save(fig, 'fig_v2_success')


def fig_paired(rows):
    """Wins/losses of ours vs each baseline, per robot count."""
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    labels = [r['label'] for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r['w'] for r in rows], color=PALETTE[0], height=0.55, edgecolor='white', linewidth=2,
            label='Ours solves, baseline fails')
    ax.barh(y, [-r['l'] for r in rows], color=PALETTE[1], height=0.55, edgecolor='white', linewidth=2,
            label='Baseline solves, ours fails')
    for yi, r in zip(y, rows):
        p = f"p = {r['p']:.2g}" if r['p'] >= 1e-4 else 'p < 0.0001'
        ax.annotate(f"{r['w']} / {r['l']}   {p}", (r['w'], yi), xytext=(5, 0), textcoords='offset points',
                    va='center', fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(-max(r['l'] for r in rows) - 5, max(r['w'] for r in rows) + 30)
    ax.set_xlabel('Problems (paired, same problem for both)', color=TEXT_2)
    ax.set_title('Problems where exactly one method succeeds (exact sign test)', color=TEXT, fontsize=10,
                 loc='left')
    style(ax)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc='upper right', labelcolor=TEXT)
    save(fig, 'fig_v2_paired')


def main():
    dfs = {k: load(*v) for k, v in CONFIRM.items()}
    seeds = set.intersection(*[set(d.index) for d in dfs.values()])
    dfs = {k: d.loc[sorted(seeds)] for k, d in dfs.items()}
    ns = sorted(dfs[list(dfs)[0]].num_agents.unique())
    paper, fresh, ours = list(dfs)
    L = ['# Version 2: failure-guided refinement of re-plans', '',
         f'Confirmation set: Highways, seed 3100, {len(seeds)} problems '
         f'({", ".join(str(n) for n in ns)} robots), all methods on the same problems. Method fixed beforehand '
         'on the development set below. Strict scoring: obstacles and joint limits are re-checked after MMD\'s '
         'trajectory smoothing (`--strict_obstacles`), for every method.', '',
         '## Success and planning time', '',
         '| Method | ' + ' | '.join(f'{n} robots' for n in ns) + ' | All | Mean time (s) |',
         '|---|' + '---|' * (len(ns) + 2)]
    for name, d in dfs.items():
        cells = []
        for n in ns:
            s = d[d.num_agents == n].success
            lo, hi = wilson(int(s.sum()), len(s))
            cells.append(f'{s.mean():.1%} [{lo:.1%}, {hi:.1%}]')
        L.append(f'| {name} | ' + ' | '.join(cells) + f' | {d.success.mean():.1%} | {d.planning_time.mean():.1f} |')

    L += ['', '## Paired success (exact sign test)', '', '| Comparison | Robots | Wins / losses | p |', '|---|---|---|---|']
    rows = []
    for base, tag in ((fresh, 'vs fresh re-plans'), (paper, 'vs paper MMD-PP')):
        for n in ns + [None]:
            m = (dfs[ours].num_agents == n) if n else slice(None)
            w, l, p = sign_test(dfs[base].loc[m].success, dfs[ours].loc[m].success)
            L.append(f'| Ours {tag} | {n or "all"} | {w} / {l} | {p:.2g} |')
            rows.append({'label': f'{tag}, {n or "all"}' + (' robots' if n else ''), 'w': w, 'l': l, 'p': p})
    w, l, p = sign_test(dfs[paper].success, dfs[fresh].success)
    L.append(f'| Fresh re-plans vs paper MMD-PP | all | {w} / {l} | {p:.2g} |')

    L += ['', '## Re-plan quality (problems where both re-planned)', '',
          '| Robots | Valid candidates per re-plan: fresh → ours | Diff [95% bootstrap CI] | Wilcoxon p | n |',
          '|---|---|---|---|---|']
    for n in ns + [None]:
        m = (dfs[ours].num_agents == n) if n else slice(None)
        j = pd.concat([dfs[fresh].loc[m].replan_valid_rate, dfs[ours].loc[m].replan_valid_rate], axis=1).dropna()
        d = (j.iloc[:, 1] - j.iloc[:, 0]).values
        lo, hi = boot_ci(d)
        L.append(f'| {n or "all"} | {j.iloc[:, 0].mean():.2%} → {j.iloc[:, 1].mean():.2%} | {d.mean():+.2%} '
                 f'[{lo:+.2%}, {hi:+.2%}] | {wilcoxon(d).pvalue:.2g} | {len(d)} |')

    t60 = {k: (d.success.astype(bool) & (d.planning_time <= 60)).mean() for k, d in dfs.items()}
    L += ['', 'With the paper\'s 60 s runtime limit instead of 180 s: ' +
          ', '.join(f'{k} {v:.1%}' for k, v in t60.items()) + '.']

    L += ['', '## Development set (seed 2100, Highways, 12 and 15 robots, 100 each), used to choose the method', '',
          '| Method | 12 robots | 15 robots | All | W / L vs fresh | p |', '|---|---|---|---|---|---|']
    dev = {k: load(*v) for k, v in DEV.items()}
    base = dev['MMD-PP + fresh re-plans']
    for name, d in dev.items():
        d = d.loc[base.index.intersection(d.index)]
        cells = [f'{d[d.num_agents == n].success.mean():.1%}' for n in (12, 15)]
        if name == 'MMD-PP + fresh re-plans':
            L.append(f'| {name} | ' + ' | '.join(cells) + f' | {d.success.mean():.1%} | – | – |')
        else:
            w, l, p = sign_test(base.loc[d.index].success, d.success)
            L.append(f'| {name} | ' + ' | '.join(cells) + f' | {d.success.mean():.1%} | {w} / {l} | {p:.2g} |')

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'numbers.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    fig_success(dfs, ns)
    fig_paired(rows)


if __name__ == '__main__':
    main()
