"""
Build the "blocking" failure dataset (version 2) from the already-collected data_failures/*.pt. CPU only.

For every robot i and every candidate c of i that was valid when i was planned (obstacle-free, no collision with
higher-priority robots), label whether choosing c would BLOCK a later robot j: j had candidates that were valid
apart from robot i's path, and none of them avoids c.

Each sample: candidate path c [T, 4] (raw, global frame), the starts/goals of the robots still to be planned
[K, 4] = (start_xy, goal_xy), label (blocks any later robot), how many it blocks, whether c is the path PP actually
chose, and the problem id (for train/val splits by problem).

Approximations (same as analyze_blocking.py): candidates are raw diffusion outputs (before smoothing); later robots'
candidates are kept as sampled (they were sampled given i's actual choice); robots between i and j are not re-checked.
All robots start at t = 0 (stagger_start_time_dt = 0), so paths share a time index.

Also prints how well simple, non-learned rules predict blocking (ROC AUC), to see whether learning is needed.

    python build_blocking_dataset.py            # -> data_blocking/<env>.pt
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from _common import REPO_DIR

THRESH = 0.1  # 2 * robot radius, as in mmd.common.failure_data.collision_threshold().


def pair_min_dist(a, b):
    """a: [A, T, D], b: [B, T, D] -> [A, B] min over time of the 2D distance between same-time points."""
    return torch.cdist(a[..., :2].transpose(0, 1).contiguous(), b[..., :2].transpose(0, 1).contiguous()).min(0).values


def seg_dist(points, seg):
    """points: [P, T, 2], seg: [K, 4] (start_xy, goal_xy) -> [P, K] min over the path of distance to each segment."""
    a, b = seg[:, :2], seg[:, 2:]
    ab = b - a  # [K, 2]
    ap = points[:, :, None, :] - a  # [P, T, K, 2]
    t = ((ap * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)).clamp(0, 1)  # [P, T, K]
    closest = a + t[..., None] * ab
    return torch.linalg.norm(points[:, :, None, :] - closest, dim=-1).min(1).values


def process_problem(records, problem_id):
    by_agent = {}
    for r in records:  # Last attempt per agent; tau_H is the same across attempts.
        if r['agent_id'] not in by_agent or r['attempt'] >= by_agent[r['agent_id']]['attempt']:
            by_agent[r['agent_id']] = r
    last = max(by_agent)
    chosen = by_agent[last]['tau_H']  # [last, T, D]: chosen paths of agents 0..last-1.
    T = chosen.shape[1]
    # Start/goal of every agent (0..last).
    sg = [torch.cat([chosen[k, 0, :2], chosen[k, -1, :2]]) for k in range(last)]
    c_last = by_agent[last]['trajs_raw']
    sg.append(torch.cat([c_last[0, 0, :2], c_last[0, -1, :2]]))
    sg = torch.stack(sg)  # [last+1, 4]

    # Per later robot j: candidates and their collisions with each higher-priority robot.
    cand, base_coll = {}, {}
    for j, rj in by_agent.items():
        if rj['trajs_raw'].shape[1] != T:
            return []  # Multi-tile/other length; not handled.
        cand[j] = rj['trajs_raw']
        base_coll[j] = pair_min_dist(cand[j], rj['tau_H']) < THRESH  # [B, j]

    samples = []
    for i in range(1, last):  # Agent 0 has no recorded candidates; the last agent blocks nobody.
        if i not in by_agent:
            continue
        ri = by_agent[i]
        valid = ri['obstacle_free'] & ~base_coll[i].any(1)
        if valid.sum() == 0:
            continue
        ci = cand[i][valid]  # [V, T, D]
        # Index of the chosen path among the valid ones (chosen is smoothed; match by distance).
        d_ch = torch.linalg.norm(ci[..., :2] - chosen[i, :, :2], dim=-1).mean(-1)
        chosen_ix = int(d_ch.argmin()) if d_ch.min() < 0.05 else -1
        n_block = torch.zeros(len(ci), dtype=torch.long)
        for j in range(i + 1, last + 1):
            if j not in by_agent:
                continue
            others = torch.cat([base_coll[j][:, :i], base_coll[j][:, i + 1:]], 1).any(1)
            ok_j = by_agent[j]['obstacle_free'] & ~others  # j's candidates fine apart from robot i
            if ok_j.sum() == 0:
                continue  # j blocked regardless of i.
            free_of_c = pair_min_dist(ci, cand[j][ok_j]) >= THRESH  # [V, Bj]
            n_block += (~free_of_c.any(1)).long()
        remaining = sg[i + 1:]
        for v in range(len(ci)):
            samples.append({'traj': ci[v].clone(), 'remaining_sg': remaining, 'label': bool(n_block[v] > 0),
                            'n_blocked': int(n_block[v]), 'chosen': v == chosen_ix, 'problem': problem_id,
                            'agent': i, 'num_agents': last + 1, 'group': (problem_id, i)})
    return samples


def heuristic_scores(s):
    """Higher = more likely to block. Uses only the candidate path and the remaining robots' starts/goals."""
    p = s['traj'][None, :, :2]
    seg = s['remaining_sg']
    d_seg = seg_dist(p, seg)[0]  # [K] distance to each remaining start->goal line
    d_pts = torch.cdist(s['traj'][:, :2], torch.cat([seg[:, :2], seg[:, 2:]])).min(0).values  # to starts/goals
    return {'near_lines (count < 0.1)': float((d_seg < 0.1).sum()),
            'near_lines (soft)': float(torch.exp(-d_seg / 0.1).sum()),
            'near_starts_goals (soft)': float(torch.exp(-d_pts / 0.1).sum()),
            'path_length': float(torch.linalg.norm(s['traj'][1:, :2] - s['traj'][:-1, :2], dim=-1).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=os.path.join(REPO_DIR, 'data_failures'))
    ap.add_argument('--out_dir', default=os.path.join(REPO_DIR, 'data_blocking'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    by_env = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(args.data_dir, '*.pt'))):
        m = re.search(r'_(Env\w+?)RobotPlanarDisk', os.path.basename(f))
        by_env[m.group(1) if m else '?'].append(f)

    for env, files in sorted(by_env.items()):
        samples = []
        for pid, f in enumerate(files):
            samples += process_problem(torch.load(f, map_location='cpu', weights_only=False), pid)
        if not samples:
            continue
        out = os.path.join(args.out_dir, f'{env}.pt')
        torch.save({'samples': samples, 'files': [os.path.basename(f) for f in files], 'thresh': THRESH}, out)

        y = np.array([s['label'] for s in samples])
        groups = defaultdict(list)
        for s in samples:
            groups[s['group']].append(s)
        n_g = len(groups)
        g_any = sum(any(s['label'] for s in g) for g in groups.values())
        g_mixed = sum(any(s['label'] for s in g) and not all(s['label'] for s in g) for g in groups.values())
        ch = [s for s in samples if s['chosen']]
        ch_block = [s for s in ch if s['label']]
        ch_avoid = sum(any(not t['label'] for t in groups[s['group']]) for s in ch_block)
        print(f'\n=== {env}: {len(files)} problems -> {out}')
        print(f'valid candidates: {len(samples)}, blocking: {y.sum()} ({y.mean():.1%})')
        print(f'robot decisions: {n_g}; with >=1 blocking candidate: {g_any}; '
              f'with both blocking and non-blocking options: {g_mixed} ({g_mixed / n_g:.1%})')
        print(f'chosen paths matched: {len(ch)}/{n_g}; chosen path blocks: {len(ch_block)} '
              f'({len(ch_block) / max(len(ch), 1):.1%}); of those a non-blocking option existed: {ch_avoid}')
        # Within-decision AUC is what matters for ranking candidates; also report the pooled AUC.
        print('How well do simple rules predict blocking? ROC AUC (0.5 = chance)')
        H = [heuristic_scores(s) for s in samples]
        for k in H[0]:
            sc = np.array([h[k] for h in H])
            aucs = [roc_auc_score([s['label'] for s in g], [heuristic_scores(s)[k] for s in g])
                    for g in groups.values() if 0 < sum(s['label'] for s in g) < len(g)]
            print(f'  {k:<28} pooled {roc_auc_score(y, sc):.3f} | within a decision {np.mean(aucs):.3f} '
                  f'({len(aucs)} decisions)')


if __name__ == '__main__':
    main()
