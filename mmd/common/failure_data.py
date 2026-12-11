"""
Failure data collection and loading for failure-informed MMD-PP.

D_f = {(tau_i, c_i, tau_H_i) : tau_i collides with higher-priority tau_H_i}

Collection: PrioritizedPlanning calls FailureRecorder.record() after every low-level planner call. Each record keeps
the whole candidate batch (raw diffusion outputs, before smoothing), the higher-priority trajectories time-aligned with
the robot, and per-candidate/per-tile minimum distances to the higher-priority robots. Labels (collided or not) are
computed at training time from the stored distances, so the collision threshold can be changed without re-collecting.
"""
import glob
import os
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from mmd.config import MMDParams as params


# ----------------------------------------------------------------------------------------------------------------------
# Geometry helpers.
# ----------------------------------------------------------------------------------------------------------------------
def min_dist_to_paths(trajs: torch.Tensor, others: torch.Tensor, q_dim: int = 2) -> torch.Tensor:
    """
    trajs:  [B, T, D] candidate trajectories.
    others: [N, T, D] time-aligned trajectories of other robots.
    Returns [B, T] min distance (over the N others) at each time step. +inf when N == 0.
    """
    B, T, _ = trajs.shape
    if others is None or others.shape[0] == 0:
        return torch.full((B, T), float('inf'), device=trajs.device)
    p = trajs[..., :q_dim]  # [B, T, 2]
    o = others[..., :q_dim].to(trajs.device)  # [N, T, 2]
    d = torch.linalg.norm(p[:, None] - o[None], dim=-1)  # [B, N, T]
    return d.min(dim=1).values


def collision_threshold() -> float:
    # Same check as the solution validation in inference_multi_agent.py.
    return 2.0 * params.robot_planar_disk_radius


def candidate_hp_collisions(trajs: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """[B] bool: does candidate b collide with any higher-priority robot at any time."""
    return min_dist_to_paths(trajs, others).min(dim=-1).values < collision_threshold()


# ----------------------------------------------------------------------------------------------------------------------
# Recorder.
# ----------------------------------------------------------------------------------------------------------------------
class FailureRecorder:
    def __init__(self, out_dir: str, horizon: int = params.horizon, meta: Optional[Dict] = None):
        self.out_dir = out_dir
        self.horizon = horizon
        self.meta = dict(meta or {})  # Stored in every record (instance, num_agents, constraint_weight_scale).
        self.records: List[Dict] = []
        os.makedirs(out_dir, exist_ok=True)

    def record(self, agent_id: int, attempt: int, planner, planner_output, hp_paths: torch.Tensor,
               used_constraints: bool):
        if hp_paths is None or hp_paths.shape[0] == 0:
            return  # No higher-priority robots: nothing to fail against.
        trajs_raw = planner_output.trajs_iters[-1]  # [B, T, D] unsmoothed diffusion output (global frame).
        trajs_exec = planner_output.trajs_final  # [B, T, D] smoothed, what PP actually uses.
        n_tiles = trajs_raw.shape[1] // self.horizon
        d_t = min_dist_to_paths(trajs_exec, hp_paths)  # [B, T]
        min_dist_per_tile = d_t.reshape(d_t.shape[0], n_tiles, self.horizon).min(dim=-1).values  # [B, n_tiles]
        obstacle_free = torch.zeros(trajs_raw.shape[0], dtype=torch.bool)
        if planner_output.trajs_final_free_idxs is not None and len(planner_output.trajs_final_free_idxs) > 0:
            obstacle_free[planner_output.trajs_final_free_idxs.cpu()] = True
        model_ids = list(getattr(planner, 'model_ids', [None] * n_tiles))
        transforms = torch.stack([planner.transforms[m].cpu() for m in range(n_tiles)]) \
            if hasattr(planner, 'transforms') else torch.zeros(n_tiles, 2)
        self.records.append({
            'agent_id': agent_id,
            'attempt': attempt,
            'model_ids': model_ids,
            'transforms': transforms,
            'trajs_raw': trajs_raw.detach().cpu(),
            'tau_H': hp_paths.detach().cpu(),
            'min_dist_per_tile': min_dist_per_tile.detach().cpu(),
            'obstacle_free': obstacle_free,
            'used_constraints': used_constraints,
            **self.meta,
        })

    def save(self, name: str):
        if len(self.records) == 0:
            return None
        path = os.path.join(self.out_dir, f'{name}.pt')
        torch.save(self.records, path)
        self.records = []
        return path


# ----------------------------------------------------------------------------------------------------------------------
# Training dataset.
# ----------------------------------------------------------------------------------------------------------------------
class FailureTrajectoryDataset(Dataset):
    """
    One item per (candidate, tile) whose tile model is `model_id` and that collided with a higher-priority robot in
    that tile. Everything is expressed in the tile frame and normalized with the *success* dataset normalizer, so
    eps_f lives in the same space as eps_s.
    """

    def __init__(self, data_dir: str, model_id: str, success_dataset, collision_dist: Optional[float] = None,
                 include_successes: bool = False, only_files: Optional[set] = None, tensor_args=None):
        """only_files: if given, only load these file indices (into the sorted *.pt list); groups keep file indices."""
        self.success_dataset = success_dataset
        self.tensor_args = tensor_args or params.tensor_args
        self.horizon = success_dataset.n_support_points
        thresh = collision_threshold() if collision_dist is None else collision_dist

        trajs, tau_H_l, labels, groups = [], [], [], []
        files = sorted(glob.glob(os.path.join(data_dir, '*.pt')))
        if len(files) == 0:
            raise FileNotFoundError(f'No failure data (*.pt) in {data_dir}')
        n_records = 0
        for file_ix, f in enumerate(files):
            if only_files is not None and file_ix not in only_files:
                continue
            for rec in torch.load(f, map_location='cpu'):
                n_records += 1
                for m, mid in enumerate(rec['model_ids']):
                    if mid != model_id:
                        continue
                    sl = slice(m * self.horizon, (m + 1) * self.horizon)
                    shift = torch.zeros(rec['trajs_raw'].shape[-1])
                    shift[:2] = rec['transforms'][m]
                    collided = rec['min_dist_per_tile'][:, m] < thresh
                    keep = torch.ones_like(collided) if include_successes else collided
                    if keep.sum() == 0:
                        continue
                    hp = rec['tau_H'][:, sl] - shift  # [N, H, D]
                    for b in torch.nonzero(keep).flatten().tolist():
                        trajs.append(rec['trajs_raw'][b, sl] - shift)
                        tau_H_l.append(hp)
                        labels.append(bool(collided[b]))
                        groups.append(file_ix)  # One file = one planning problem; split train/val by this.
        if len(trajs) == 0:
            raise ValueError(f'No failure samples for model {model_id} in {data_dir} ({n_records} records).')

        dev = self.tensor_args['device']
        norm = success_dataset.normalizer
        key = success_dataset.field_key_traj
        self.trajs = norm.normalize(torch.stack(trajs).to(dev), key).clamp(-1, 1)  # [M, H, D]
        self.tau_H = [norm.normalize(h.to(dev), key) for h in tau_H_l]  # list of [N_k, H, D]
        self.labels = torch.tensor(labels)
        self.groups = torch.tensor(groups)
        self.n_records = n_records

    def split_by_problem(self, val_frac: float, seed: int = 0):
        """Train/val split by planning problem (candidates of one batch are near-duplicates, so a per-sample split
        would leak). Returns (train_idxs, val_idxs)."""
        g = torch.Generator().manual_seed(seed)
        problems = self.groups.unique()
        problems = problems[torch.randperm(len(problems), generator=g)]
        n_val = max(1, int(round(val_frac * len(problems)))) if len(problems) > 1 else 0
        val_problems = set(problems[:n_val].tolist())
        is_val = torch.tensor([int(gr) in val_problems for gr in self.groups])
        train = torch.nonzero(~is_val).flatten().tolist()
        val = torch.nonzero(is_val).flatten().tolist()
        if len(val) == 0:  # Single problem: fall back to a per-sample split.
            perm = torch.randperm(len(self), generator=g).tolist()
            val, train = perm[:max(1, int(val_frac * len(self)))], perm[max(1, int(val_frac * len(self))):]
        return train, val

    def __len__(self):
        return self.trajs.shape[0]

    def __getitem__(self, idx):
        return idx

    def collate(self, idxs: List[int]):
        """Returns normalized x0 [B, H, D], context dict (tau_H [B, N_max, H, D], mask [B, N_max]), hard conds."""
        x0 = self.trajs[idxs]
        n_max = max(self.tau_H[i].shape[0] for i in idxs)
        B, H, D = x0.shape
        tau_H = torch.zeros(B, n_max, H, D, device=x0.device)
        mask = torch.zeros(B, n_max, dtype=torch.bool, device=x0.device)
        for k, i in enumerate(idxs):
            n = self.tau_H[i].shape[0]
            tau_H[k, :n] = self.tau_H[i]
            mask[k, :n] = True
        hard_conds = self.get_hard_conds(x0)
        return x0, {'tau_H': tau_H, 'mask': mask}, hard_conds

    def get_hard_conds(self, x0_normalized):
        """Start/goal inpainting identical to TrajectoryDataset.get_hard_conditions (zero velocity at endpoints)."""
        ds = self.success_dataset
        x0 = ds.normalizer.unnormalize(x0_normalized, ds.field_key_traj)
        conds = {}
        for t in (0, x0.shape[1] - 1):
            pos = x0[:, t, :2]
            state = torch.cat([pos, torch.zeros_like(pos)], dim=-1) if x0.shape[-1] == 4 else pos
            conds[t] = ds.normalizer.normalize(state, ds.field_key_traj)
        return conds


# ----------------------------------------------------------------------------------------------------------------------
# Version 2: blocking failures (a robot's path that leaves a LATER robot without a valid candidate).
# ----------------------------------------------------------------------------------------------------------------------
def straight_line_paths(starts_goals: torch.Tensor, traj_len: int, state_dim: int = 4) -> torch.Tensor:
    """
    The lower-priority robots' "intended" paths, used as the failure model's context in version 2: a straight line
    from start to goal, sampled at traj_len time steps, zero velocity (only positions carry information).
    starts_goals: [K, 4] (start_xy, goal_xy). Returns [K, traj_len, state_dim].
    """
    s, g = starts_goals[:, None, :2], starts_goals[:, None, 2:4]
    a = torch.linspace(0, 1, traj_len, device=starts_goals.device, dtype=starts_goals.dtype)[None, :, None]
    pos = s + a * (g - s)
    if state_dim == 2:
        return pos
    return torch.cat([pos, torch.zeros_like(pos)], dim=-1)


class BlockingTrajectoryDataset(FailureTrajectoryDataset):
    """
    Same interface as FailureTrajectoryDataset (collate / split_by_problem / hard conds), built from
    data_blocking/<env>.pt (scripts/failure/build_blocking_dataset.py). One item per valid candidate; the context
    ('tau_H' slot) holds straight-line paths of the robots still to be planned. By default only failures
    (candidates that block a later robot) are kept; include_safe=True keeps both (for diagnostics).
    """

    def __init__(self, data_file: str, success_dataset, include_safe: bool = False, tensor_args=None):
        self.success_dataset = success_dataset
        self.tensor_args = tensor_args or params.tensor_args
        self.horizon = success_dataset.n_support_points
        data = torch.load(data_file, map_location='cpu', weights_only=False)
        samples = [s for s in data['samples'] if include_safe or s['label']]
        if len(samples) == 0:
            raise ValueError(f'No samples in {data_file}')
        dev = self.tensor_args['device']
        norm = success_dataset.normalizer
        key = success_dataset.field_key_traj
        D = samples[0]['traj'].shape[-1]
        self.trajs = norm.normalize(torch.stack([s['traj'] for s in samples]).to(dev), key).clamp(-1, 1)
        # Lines are cached per (problem, agent): every candidate of one decision shares them.
        lines = {}
        self.tau_H = []
        for s in samples:
            g = s['group']
            if g not in lines:
                lines[g] = norm.normalize(straight_line_paths(s['remaining_sg'], self.horizon, D).to(dev), key)
            self.tau_H.append(lines[g])
        self.labels = torch.tensor([s['label'] for s in samples])
        self.groups = torch.tensor([s['problem'] for s in samples])
        self.n_records = len(lines)
