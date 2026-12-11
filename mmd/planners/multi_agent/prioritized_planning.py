"""
MIT License

Copyright (c) 2024 Yorai Shaoul

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
# Standard imports.
import os
import time
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from typing import Tuple, List
from enum import Enum
import concurrent.futures

from mmd.common.experiments import TrialSuccessStatus
# Project imports.
from torch_robotics.visualizers.planning_visualizer import PlanningVisualizer, create_fig_and_axes
from mmd.common.conflicts import VertexConflict, Conflict
from mmd.common.constraints import MultiPointConstraint
from mmd.common.experiences import PathExperience, PathBatchExperience
from mmd.common.pretty_print import *
from mmd.common import densify_trajs, smooth_trajs, is_multi_agent_start_goal_states_valid, global_pad_paths
from mmd.config import MMDParams as params
from mmd.planners.multi_agent.cbs import SearchState  # Holding multi-agent paths and constraints information.
from mmd.common.failure_data import FailureRecorder, candidate_hp_collisions, straight_line_paths


class PrioritizedPlanning:
    """
    Prioritized Planning (PP) algorithm.
    """
    def __init__(self, low_level_planner_l,
                 start_l: List[torch.Tensor],
                 goal_l: List[torch.Tensor],
                 start_time_l: List[int] = None,
                 reference_robot=None,
                 reference_task=None,
                 failure_recorder: FailureRecorder = None,
                 max_replans: int = None,
                 use_constraints: bool = None,
                 continue_on_failure: bool = False,
                 guide_replans_only: bool = False,
                 failure_context: str = 'higher',
                 replan_mode: str = 'fresh',
                 refine_t: int = 10,
                 **kwargs):

        # Some parameters:
        self.low_level_choose_path_from_batch_strategy = params.low_level_choose_path_from_batch_strategy
        # Failure-informed extensions.
        self.failure_recorder = failure_recorder
        self.max_replans = params.pp_max_replans if max_replans is None else max_replans
        self.use_constraints = params.pp_use_constraints if use_constraints is None else use_constraints
        # If True, keep planning the remaining robots after one has no obstacle-free candidate (trial is still marked
        # FAIL_NO_SOLUTION). Only for evaluation, so every variant measures every robot. False = baseline MMD-PP.
        self.continue_on_failure = continue_on_failure
        self.guide_replans_only = guide_replans_only
        # What the failure model is conditioned on. 'higher' (version 1): chosen paths of the robots already planned.
        # 'lower_lines' (version 2, blocking failures): straight start->goal lines of the robots still to be planned.
        assert failure_context in ('higher', 'lower_lines'), failure_context
        self.failure_context = failure_context
        # How re-plans sample. 'fresh': new batch from pure noise (baseline). 'refine': SDEdit-style refinement of the
        # best near-miss so far: noise it to diffusion step refine_t and denoise again (MMD's local inference),
        # with MMD's constraint guidance and, if enabled, failure guidance. Falls back to 'fresh' if there is no
        # near-miss yet (no obstacle-free candidate) or the planner has several tiles.
        # 'alternate': refine on odd re-plans (1, 3, ...), fresh on even ones (2, 4, ...), mixing local repair of the
        # near-miss with the route diversity of fresh samples.
        assert replan_mode in ('fresh', 'refine', 'alternate'), replan_mode
        self.replan_mode = replan_mode
        self.refine_t = refine_t
        self.stats = {}
        # Set the low level planners.
        self.low_level_planner_l = low_level_planner_l
        self.num_agents = len(start_l)
        self.agent_color_l = plt.cm.get_cmap('tab20')(torch.linspace(0, 1, self.num_agents))
        self.start_state_pos_l = start_l
        self.goal_state_pos_l = goal_l
        if start_time_l is None:
            start_time_l = [0] * self.num_agents
        self.start_time_l = start_time_l
        # Keep a reference robot for collision checking in a group of robots.
        if reference_robot is None:
            print(CYAN + 'Using the first robot in the low level planner list as the reference robot.' + RESET)
            self.reference_robot = self.low_level_planner_l[0].robot
        else:
            self.reference_robot = reference_robot
        if reference_task is None:
            print(CYAN + 'Using the first task in the low level planner list as the reference task.' + RESET)
            self.reference_task = self.low_level_planner_l[0].task
        else:
            self.reference_task = reference_task
        self.tensor_args = self.low_level_planner_l[0].tensor_args
        self.results_dir = self.low_level_planner_l[0].results_dir
        # Check for collisions between robots, and between robots and obstacles, in their start and goal states.
        if not is_multi_agent_start_goal_states_valid(self.reference_robot,
                                                      self.reference_task,
                                                      self.start_state_pos_l,
                                                      self.goal_state_pos_l):
            raise ValueError('Start or goal states are invalid.')

    def render_paths(self, paths_l: List[torch.Tensor], constraints_l: List[MultiPointConstraint] = None,
                     animation_duration: float = 10.0, output_fpath=None, n_frames=None, plot_trajs=True,
                     show_robot_in_image=True):
        # Render
        planner_visualizer = PlanningVisualizer(
            task=self.reference_task,
        )

        # Add batch dimension to all paths.
        paths_l = [path.unsqueeze(0) for path in paths_l]

        # If animation_duration is None or 0, don't animate and save an image instead.
        if animation_duration is None or animation_duration == 0:
            fig, ax = create_fig_and_axes()
            for agent_id in range(self.num_agents):
                planner_visualizer.render_robot_trajectories(
                    fig=fig,
                    ax=ax,
                    trajs=paths_l[agent_id],
                    start_state=self.start_state_pos_l[agent_id],
                    goal_state=self.goal_state_pos_l[agent_id],
                    colors=[self.agent_color_l[agent_id]],
                    show_robot_in_image=show_robot_in_image
                )
            if output_fpath is None:
                output_fpath = os.path.join(self.results_dir, 'robot-traj.png')
            if not output_fpath.endswith('.png'):
                output_fpath = output_fpath + '.png'
            print(f'Saving image to: file://{os.path.abspath(output_fpath)}')
            plt.axis('off')
            plt.savefig(output_fpath, dpi=100, bbox_inches='tight', pad_inches=0)
            return

        base_file_name = Path(os.path.basename(__file__)).stem
        if output_fpath is None:
            output_fpath = os.path.join(self.results_dir, f'{base_file_name}-robot-traj.gif')
        # Render the paths.
        print(f'Rendering paths and saving to: file://{os.path.abspath(output_fpath)}')
        planner_visualizer.animate_multi_robot_trajectories(
            trajs_l=paths_l,
            start_state_l=self.start_state_pos_l,
            goal_state_l=self.goal_state_pos_l,
            plot_trajs=plot_trajs,
            video_filepath=output_fpath,
            n_frames=max((2, paths_l[0].shape[1])) if n_frames is None else n_frames,
            # n_frames=pos_trajs_iters[-1].shape[1],
            anim_time=animation_duration,
            constraints=constraints_l,
            colors=self.agent_color_l
        )

    def plan(self, runtime_limit=1000):
        """
        Plan a path from start to goal. Do it for one agent at a time.
        """
        startt = time.time()
        success_status = TrialSuccessStatus.UNKNOWN
        self.stats = {'per_call': [], 'num_replans': 0, 'num_low_level_calls': 0, 'num_robots_no_free_candidate': 0}

        # Empty root node.
        root = SearchState([], [])
        for i in range(len(self.low_level_planner_l)):
            planner_i = self.low_level_planner_l[i]
            constraint_l = []
            if self.use_constraints:
                constraint_l = self.create_soft_constraints_from_other_agents_paths(root, agent_id=i)
                for c in constraint_l:
                    # Make the constraints hard. This makes their collection act as a priority constraint.
                    c.is_soft = False
                    # Clip to range.
                    c.t_range_l = [(max(0, min(t_range[0], params.horizon - 1)),
                                    min(params.horizon - 1, t_range[1]))
                                   for t_range in c.t_range_l]

            # Higher-priority trajectories tau_H_i, time-aligned with agent i (for the failure model and metrics).
            hp_paths = self.get_higher_priority_paths(root, agent_id=i,
                                                      traj_len=self._agent_traj_len(planner_i))
            num_conflicts_before = len(self.get_conflicts(root)) if len(root.path_bl) > 0 else 0
            fail_ctx = hp_paths if self.failure_context == 'higher' else \
                self.get_lower_priority_lines(i, traj_len=self._agent_traj_len(planner_i))

            # best = (num_conflicts, planner_output, ix_in_batch). Attempt 0 is baseline MMD-PP; further attempts
            # are re-plans (fresh noise) taken only if the best candidate still conflicts with higher priorities.
            best = None
            planner_output = None
            for attempt in range(self.max_replans + 1):
                if attempt > 0:
                    self.stats['num_replans'] += 1
                call_kwargs = {'constraints_l': constraint_l}
                if getattr(planner_i, 'accepts_higher_priority_paths', False):
                    # guide_replans_only: attempt 0 is plain MMD (no context -> no failure guidance); only re-plans
                    # (robot is stuck: no valid candidate or new conflicts) are failure-guided.
                    use_ctx = not (self.guide_replans_only and attempt == 0)
                    call_kwargs['higher_priority_paths'] = fail_ctx if use_ctx else None
                do_refine = self.replan_mode == 'refine' or (self.replan_mode == 'alternate' and attempt % 2 == 1)
                if attempt > 0 and do_refine:
                    seed = self._refine_seed(planner_i, best, planner_output)
                    if seed is not None:
                        call_kwargs['experience'] = PathBatchExperience(seed)
                        self.stats['num_refines'] = self.stats.get('num_refines', 0) + 1
                planner_output = planner_i(self.start_state_pos_l[i], self.goal_state_pos_l[i], **call_kwargs)
                self.stats['num_low_level_calls'] += 1
                self._log_candidates(i, attempt, planner_i, planner_output, hp_paths)

                if planner_output.trajs_final_free_idxs.shape[0] > 0:
                    # Pick the obstacle-free candidate with the fewest conflicts (baseline selection rule).
                    temp_state = root.get_copy()
                    temp_state.path_bl.append(planner_output.trajs_final)
                    temp_state.ix_best_path_in_batch_l.append(planner_output.idx_best_traj)
                    ix_best, n_best = planner_output.idx_best_traj, len(self.get_conflicts(temp_state))
                    for ix_traj in planner_output.trajs_final_free_idxs:
                        temp_state.ix_best_path_in_batch_l[i] = ix_traj
                        n_conflicts = len(self.get_conflicts(temp_state))
                        if n_conflicts < n_best:
                            print(f'Found a path with fewer conflicts: {n_conflicts} < {n_best}')
                            ix_best, n_best = ix_traj, n_conflicts
                    if best is None or n_best < best[0]:
                        best = (n_best, planner_output, ix_best)
                    if n_best <= num_conflicts_before:
                        break  # Agent i adds no conflicts.
                if time.time() - startt > runtime_limit:
                    break

            if best is None:
                # No obstacle-free candidate for agent i: the trial has failed either way.
                self.stats['num_robots_no_free_candidate'] += 1
                if success_status == TrialSuccessStatus.UNKNOWN:
                    success_status = TrialSuccessStatus.FAIL_NO_SOLUTION
                if not self.continue_on_failure:
                    break  # Baseline MMD-PP behavior.
                # Evaluation mode: keep the least-conflicting candidate (ignoring obstacles) so every later robot is
                # still planned and measured. Does not change the trial's FAIL_NO_SOLUTION status.
                temp_state = root.get_copy()
                temp_state.path_bl.append(planner_output.trajs_final)
                temp_state.ix_best_path_in_batch_l.append(0)
                n_best, ix_best = None, 0
                for ix_traj in range(planner_output.trajs_final.shape[0]):
                    temp_state.ix_best_path_in_batch_l[i] = ix_traj
                    n_conflicts = len(self.get_conflicts(temp_state))
                    if n_best is None or n_conflicts < n_best:
                        ix_best, n_best = ix_traj, n_conflicts
                best = (n_best, planner_output, ix_best)

            # Update the root node.
            _, planner_output, ix_best = best
            root.path_bl.append(planner_output.trajs_final)
            root.ix_best_path_in_batch_l.append(ix_best)
            root.conflict_l = self.get_conflicts(root)

            # Check if the runtime limit has been reached.
            if time.time() - startt > runtime_limit:
                print('Runtime limit reached.')
                if success_status == TrialSuccessStatus.UNKNOWN:
                    success_status = TrialSuccessStatus.FAIL_RUNTIME_LIMIT
                break

        # Extract the best path from the batch.
        best_path_l = [root.path_bl[i][ix_best_path_in_batch].squeeze(0) for i, ix_best_path_in_batch in
                       enumerate(root.ix_best_path_in_batch_l)]
        # Check for conflicts.
        conflict_l = self.get_conflicts(root)
        print(RED + 'Conflicts root node:', len(conflict_l), RESET)
        if success_status == TrialSuccessStatus.UNKNOWN:
            if len(conflict_l) > 0:
                success_status = TrialSuccessStatus.FAIL_COLLISION_AGENTS
            else:
                success_status = TrialSuccessStatus.SUCCESS

        # Global pad before returning.
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)
        self._summarize_stats()
        # Return the best path, the CT nodes expanded (0), success status, and num collisions in output.
        return best_path_l, 0, success_status, len(conflict_l)

    # ------------------------------------------------------------------------------------------------------------------
    # Failure-informed helpers.
    # ------------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _agent_traj_len(planner) -> int:
        n_tiles = len(planner.models) if hasattr(planner, 'models') and isinstance(planner.models, dict) else 1
        return n_tiles * planner.n_support_points

    def get_higher_priority_paths(self, state: SearchState, agent_id: int, traj_len: int) -> torch.Tensor:
        """
        tau_H_i: chosen paths of all already-planned (higher-priority) agents, re-indexed into agent_id's local time
        (accounting for start-time offsets; agents hold their first/last state outside their own horizon, matching
        global_pad_paths). Returns [N, traj_len, D]; N = 0 for the first agent.
        """
        paths = []
        for j in range(len(state.path_bl)):
            if j == agent_id:
                continue
            path_j = state.path_bl[j][state.ix_best_path_in_batch_l[j]]  # [T_j, D]
            idx = torch.arange(traj_len, device=path_j.device) + self.start_time_l[agent_id] - self.start_time_l[j]
            paths.append(path_j[idx.clamp(0, path_j.shape[0] - 1)])
        if len(paths) == 0:
            return torch.zeros(0, traj_len, self.start_state_pos_l[agent_id].shape[-1] * 2, **self.tensor_args)
        return torch.stack(paths)

    def _refine_seed(self, planner, best, last_output):
        """Normalized [B, H, D] seed batch for local inference: B copies of the best near-miss (each gets its own
        noise), or None to fall back to a fresh re-plan.
        Near-miss = the obstacle-free candidate with the fewest conflicts (`best`); if no candidate was obstacle-free,
        the candidate of the last batch with the fewest waypoints inside obstacles."""
        if not hasattr(planner, 'datasets') or len(planner.models) != 1:
            return None
        if best is not None:
            _, out, ix = best
        elif last_output is not None:
            out = last_output
            trajs = out.trajs_iters[-1]  # [B, H, D]
            # The ensemble task's collision check takes a flat list of states: [B*H, D] -> per-waypoint occupancy.
            occ = planner.task.compute_collision(trajs.reshape(-1, trajs.shape[-1]))
            ix = int(occ.reshape(trajs.shape[0], -1).float().sum(-1).argmin())
            self.stats['num_refines_from_obstacle'] = self.stats.get('num_refines_from_obstacle', 0) + 1
        else:
            return None
        path = out.trajs_iters[-1][ix].clone()  # [H, D] unsmoothed, global frame
        path[..., :2] -= planner.transforms[0]
        ds = planner.datasets[0]
        seed = ds.normalizer.normalize(path, ds.field_key_traj)
        # MMD noises the seed to step index n_noising and denoises indices n_denoising-1 .. 0; keep them consistent.
        planner.n_local_inference_noising_steps = self.refine_t - 1
        planner.n_local_inference_denoising_steps = self.refine_t
        return seed[None].repeat(planner.num_samples, 1, 1)

    def get_lower_priority_lines(self, agent_id: int, traj_len: int) -> torch.Tensor:
        """Context for the blocking failure model: [K, traj_len, D] straight start->goal lines of agents after
        agent_id (K = 0 for the last agent, which then gets no guidance)."""
        D = self.start_state_pos_l[agent_id].shape[-1] * 2
        later = range(agent_id + 1, self.num_agents)
        if len(later) == 0:
            return torch.zeros(0, traj_len, D, **self.tensor_args)
        sg = torch.stack([torch.cat([self.start_state_pos_l[k][:2], self.goal_state_pos_l[k][:2]]) for k in later])
        return straight_line_paths(sg.to(**self.tensor_args), traj_len, D)

    def _log_candidates(self, agent_id, attempt, planner, planner_output, hp_paths):
        """Per-call metrics on the raw candidate batch, plus optional failure recording."""
        trajs = planner_output.trajs_final  # [B, T, D]
        B = trajs.shape[0]
        obstacle_free = torch.zeros(B, dtype=torch.bool, device=trajs.device)
        if planner_output.trajs_final_free_idxs is not None and len(planner_output.trajs_final_free_idxs) > 0:
            obstacle_free[planner_output.trajs_final_free_idxs] = True
        hp_coll = candidate_hp_collisions(trajs, hp_paths)  # [B]
        fg = planner_output.failure_guidance_stats or {}
        lam = [s['lambda_mean'] for steps in fg.values() for s in steps]
        cos = [s['cos_mean'] for steps in fg.values() for s in steps]
        self.stats['per_call'].append({
            'agent_id': agent_id,
            'attempt': attempt,
            'num_higher_priority': int(hp_paths.shape[0]),
            'frac_hp_collision': hp_coll.float().mean().item(),
            'frac_obstacle_free': obstacle_free.float().mean().item(),
            'frac_valid': (obstacle_free & ~hp_coll).float().mean().item(),
            'fg_lambda_mean': sum(lam) / len(lam) if lam else None,
            'fg_cos_mean': sum(cos) / len(cos) if cos else None,
        })
        if self.failure_recorder is not None:
            self.failure_recorder.record(agent_id, attempt, planner, planner_output, hp_paths,
                                         used_constraints=self.use_constraints)

    def _summarize_stats(self):
        """Main generative metric: candidate collision rate with higher-priority robots on the first attempt."""
        first = [c for c in self.stats['per_call'] if c['attempt'] == 0 and c['num_higher_priority'] > 0]
        mean = lambda k: sum(c[k] for c in first) / len(first) if first else None
        self.stats['cand_hp_collision_rate'] = mean('frac_hp_collision')
        self.stats['cand_valid_rate'] = mean('frac_valid')
        self.stats['cand_obstacle_free_rate'] = mean('frac_obstacle_free')
        # Same metrics on re-plan batches only (where guide_replans_only applies the failure guidance).
        replans = [c for c in self.stats['per_call'] if c['attempt'] > 0 and c['num_higher_priority'] > 0]
        rmean = lambda k: sum(c[k] for c in replans) / len(replans) if replans else None
        self.stats['replan_hp_collision_rate'] = rmean('frac_hp_collision')
        self.stats['replan_valid_rate'] = rmean('frac_valid')

    def create_soft_constraints_from_other_agents_paths(self, state: SearchState, agent_id: int) -> List[MultiPointConstraint]:
        """
        Create soft constraints from the paths of other agents.
        """
        if len(state.path_bl) == 0:
            return []

        agent_constraint_l = []  # The output list of soft constraints.
        q_l = []
        t_range_l = []
        radius_l = []
        num_agents_in_state = len(state.path_bl)
        for agent_id_other in range(num_agents_in_state):
            if agent_id_other != agent_id:
                best_path_other_agent = \
                    state.path_bl[agent_id_other][state.ix_best_path_in_batch_l[agent_id_other]].squeeze(0)
                best_path_pos_other_agent = self.reference_robot.get_position(best_path_other_agent)
                for t_other_agent in range(0, len(best_path_other_agent), 1):
                    t_agent = t_other_agent + self.start_time_l[agent_id_other] - self.start_time_l[agent_id]
                    # The last timestep index for this agent is the lenfth of its path - 1.
                    # If it does not have a path stored, then create constraints for all timesteps
                    # in the path of the other agent (starting from zero).
                    T_agent = len(state.path_bl[agent_id_other][0]) - 1
                    if agent_id >= len(state.path_bl):
                        T_agent = len(best_path_other_agent) - 1
                    else:
                        T_agent = len(state.path_bl[agent_id][0]) - 1

                    if 1 <= t_agent <= T_agent:
                        q_l.append(best_path_pos_other_agent[t_other_agent])
                        t_range_l.append((t_agent, t_agent + 1))
                        radius_l.append(params.vertex_constraint_radius)

        if len(q_l) > 0:
            soft_constraint = MultiPointConstraint(q_l=q_l, t_range_l=t_range_l)
            soft_constraint.radius_l = radius_l
            soft_constraint.is_soft = True
            agent_constraint_l.append(soft_constraint)
        return agent_constraint_l


    def get_conflicts(self, state: SearchState) -> List[Conflict]:
        """
        Find conflicts between paths.
        """
        # Get a list of best paths from the search state. Each path is shape (H, q_dim).
        best_path_l = [state.path_bl[i][ix_best_path_in_batch].squeeze(0) for i, ix_best_path_in_batch in
                       enumerate(state.ix_best_path_in_batch_l)]
        # Pad the paths to make them all the same length. Different agents may have different start times, accommodate that.
        best_path_l = global_pad_paths(best_path_l, self.start_time_l)

        # Get the positions of all robots at all times.
        paths_pos_l = [self.reference_robot.get_position(path) for path in best_path_l]
        # Return empty if no paths.
        if len(paths_pos_l) == 0:
            return []
        max_t = max([len(path) for path in paths_pos_l])  # This should be the same for all agents.
        # Find conflicts.
        conflicts = []
        densification_factor = 1
        paths_pos_l_dense = densify_trajs(paths_pos_l, densification_factor)
        for t in range(max_t):
            # Check all robot positions at [t * densification_factor, (t + 1) * densification_factor].
            for t_dense in range(t * densification_factor, (t + 1) * densification_factor):
                # Note(yorai): the last iteration will likely only have the last state in the path repeated. This is ok.
                positions_dense = [path[t_dense] if len(path) > t_dense else path[-1] for path in paths_pos_l_dense]
                positions_dense = torch.stack(positions_dense)  # ..., n_robots, q_dim
                # Find conflicts.
                collisions_pairwise, _ = self.reference_robot.check_rr_collisions(positions_dense)
                if torch.any(collisions_pairwise):
                    # This node may only have paths from a (contiguous) subset of agents.
                    num_agents = positions_dense.shape[0]
                    for agent_id_a in range(num_agents):
                        for agent_id_b in range(agent_id_a + 1, num_agents):
                            if collisions_pairwise[..., agent_id_a, agent_id_b]:
                                t_a = t if len(paths_pos_l[agent_id_a]) > t else len(paths_pos_l[agent_id_a]) - 1
                                t_a_dense = t_dense if len(paths_pos_l_dense[agent_id_a]) > t_dense else len(paths_pos_l_dense[agent_id_a]) - 1
                                t_b = t if len(paths_pos_l[agent_id_b]) > t else len(paths_pos_l[agent_id_b]) - 1
                                t_b_dense = t_dense if len(paths_pos_l_dense[agent_id_b]) > t_dense else len(paths_pos_l_dense[agent_id_b]) - 1
                                # We set the conflict to happen at the beginning of the interpolated time interval,
                                # but use the interpolated states.
                                conflicts.append(
                                    VertexConflict([agent_id_a, agent_id_b],
                                                   # [paths_pos_l[agent_id_a][t_a], paths_pos_l[agent_id_b][t_b]],
                                                   [
                                                       paths_pos_l_dense[agent_id_a][t_a_dense],
                                                       paths_pos_l_dense[agent_id_b][t_b_dense]
                                                   ],
                                                   t))
                                # print(f'Conflict between agents {agent_id_a} and {agent_id_b} at time {t}.')
        return conflicts
