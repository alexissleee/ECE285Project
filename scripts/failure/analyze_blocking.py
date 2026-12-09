"""
CPU-only feasibility check for "blocking-aware" failures, using the already-collected data_failures/*.pt.

Question: when a robot j is BLOCKED (none of its obstacle-free candidates avoids the higher-priority robots), how often
is that caused by ONE earlier robot i, and could i have picked a different valid candidate that unblocks j?
If that happens often, a failure model trained on "chosen paths that blocked later robots" (used to rank i's
candidates) has something MMD-PP does not already check. If it is rare, the idea is not worth building.

Approximations (stated in the output):
  * Candidates are the stored raw diffusion outputs (before smoothing); the chosen paths of earlier robots are exact.
  * j's candidates are kept fixed when i's path is swapped (in reality j would re-sample with new constraints),
    and robots between i and j are not re-checked.

Usage: python analyze_blocking.py [--data_dir ../../data_failures] [--instance Highways]
"""
import argparse
import glob
import os
import re
from collections import defaultdict

import torch

THRESH = 0.1  # 2 * robot_planar_disk_radius (0.05), same as mmd.common.failure_data.collision_threshold().


def pair_dist(a, b):
    """a: [B, T, D], b: [N, T, D] -> [B, N] min over time of the 2D distance."""
    return torch.linalg.norm(a[:, None, :, :2] - b[None, :, :, :2], dim=-1).min(dim=-1).values


def analyze_problem(records):
    # Last attempt per agent (what the planner finally chose from). tau_H is identical across attempts.
    by_agent = {}
    for r in records:
        if r['agent_id'] not in by_agent or r['attempt'] >= by_agent[r['agent_id']]['attempt']:
            by_agent[r['agent_id']] = r
    last = max(by_agent)
    chosen = by_agent[last]['tau_H']  # [N, T, D]: chosen paths of agents 0..last-1 (rows in agent order).
    out = []
    for j, rj in sorted(by_agent.items()):
        cand, free = rj['trajs_raw'], rj['obstacle_free']
        if free.sum() == 0:
            continue  # Obstacle-blocked, not a robot-robot problem.
        d = pair_dist(cand, rj['tau_H'])  # [B, j]
        coll = d < THRESH
        blocked = not (free & ~coll.any(1)).any()
        res = {'blocked': blocked, 'single_blocker': False, 'fixable': False, 'n_hp': rj['tau_H'].shape[0]}
        if blocked:
            # Robots i whose removal alone would leave j a valid candidate.
            blockers = [i for i in range(coll.shape[1])
                        if (free & ~torch.cat([coll[:, :i], coll[:, i + 1:]], 1).any(1)).any()]
            res['single_blocker'] = len(blockers) > 0
            for i in blockers:
                ri = by_agent.get(i)
                if ri is None or i >= chosen.shape[0]:
                    continue  # Agent 0 has no record (nothing to fail against); fall back below.
                # i's alternatives that were valid when i was planned.
                alt = ri['trajs_raw']
                alt_ok = ri['obstacle_free'] & ~(pair_dist(alt, ri['tau_H']) < THRESH).any(1)
                if alt_ok.sum() == 0:
                    continue
                others = torch.cat([coll[:, :i], coll[:, i + 1:]], 1).any(1)  # j-candidates hit by non-i robots
                j_ok = free & ~others  # [B]
                # Does some valid alternative of i leave some j-candidate collision-free?
                d_alt = pair_dist(cand[j_ok], alt[alt_ok])  # [Bj, Bi]
                if (d_alt >= THRESH).any():
                    res['fixable'] = True
                    break
            if not res['fixable'] and 0 in blockers:
                res['agent0_blocker'] = True  # Agent 0's candidates were not recorded; can't test.
        out.append(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=os.path.join(os.path.dirname(__file__), '..', '..', 'data_failures'))
    ap.add_argument('--instance', default=None, help='Substring filter, e.g. Highways or Conveyor.')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, '*.pt')))
    if args.instance:
        files = [f for f in files if args.instance in os.path.basename(f)]
    agg = defaultdict(lambda: defaultdict(int))
    for f in files:
        m = re.search(r'_(Env\w+?)RobotPlanarDisk\w*_n(\d+)_', os.path.basename(f))
        key = (m.group(1), int(m.group(2))) if m else ('?', 0)
        res = analyze_problem(torch.load(f, map_location='cpu', weights_only=False))
        a = agg[key]
        a['problems'] += 1
        a['robots'] += len(res)
        a['blocked'] += sum(r['blocked'] for r in res)
        a['single'] += sum(r['single_blocker'] for r in res)
        a['fixable'] += sum(r['fixable'] for r in res)
        a['agent0'] += sum(r.get('agent0_blocker', False) for r in res)
        a['prob_blocked'] += any(r['blocked'] for r in res)
        a['prob_fixable'] += any(r['fixable'] for r in res)

    print('Approximation: raw (unsmoothed) candidates; j\'s candidates held fixed when i is swapped.\n')
    hdr = f"{'env':<20}{'n':>3}{'problems':>9}{'w/ blocked robot':>18}{'w/ fixable block':>18}" \
          f"{'blocked robots':>16}{'single-blocker':>16}{'fixable':>9}{'agent0':>8}"
    print(hdr)
    for (env, n), a in sorted(agg.items()):
        print(f"{env:<20}{n:>3}{a['problems']:>9}"
              f"{a['prob_blocked']:>9} ({a['prob_blocked'] / a['problems']:5.1%})"
              f"{a['prob_fixable']:>9} ({a['prob_fixable'] / a['problems']:5.1%})"
              f"{a['blocked']:>16}{a['single']:>16}{a['fixable']:>9}{a['agent0']:>8}")
    print('\nblocked robot: obstacle-free candidates exist, but all collide with earlier robots.')
    print('single-blocker: removing ONE earlier robot would leave a valid candidate.')
    print('fixable: that blocker had another valid candidate that would have left j a valid candidate.')
    print('agent0: blocker is robot 0, whose candidates are not recorded (not testable).')


if __name__ == '__main__':
    main()
