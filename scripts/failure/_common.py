"""
Shared helpers for the failure-informed MMD-PP scripts.
Run every script from inside scripts/failure/ (model paths are relative: ../../data_trained_models).
"""
import os
import random
import sys

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, os.path.join(REPO_DIR, 'scripts', 'inference'))
if os.path.abspath(os.getcwd()) != SCRIPT_DIR:
    os.chdir(SCRIPT_DIR)  # TRAINED_MODELS_DIR in the planners is relative to the cwd.

from mmd.common.experiments import MultiAgentPlanningSingleTrialConfig  # noqa: E402
from mmd.config.mmd_experiment_configs import get_planning_problem  # noqa: E402

DEFAULT_MODEL_ID = 'EnvEmptyNoWait2D-RobotPlanarDisk'


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_problem(instance_name: str, num_agents: int, seed: int):
    seed_everything(seed)
    return get_planning_problem(instance_name, num_agents)


def make_trial_config(problem, instance_name: str, num_agents: int, time_str: str, trial_number: int, seed: int,
                      runtime_limit: float = 180, use_failure_guidance: bool = False,
                      failure_guidance_kwargs: dict = None, pp_max_replans: int = 0, pp_use_constraints: bool = True,
                      constraint_weight_scale: float = 1.0, continue_on_failure: bool = False,
                      failure_data_dir: str = None) -> MultiAgentPlanningSingleTrialConfig:
    cfg = MultiAgentPlanningSingleTrialConfig()
    cfg.start_state_pos_l, cfg.goal_state_pos_l, cfg.global_model_ids, cfg.agent_skeleton_l = problem
    cfg.num_agents = num_agents
    cfg.instance_name = instance_name
    cfg.multi_agent_planner_class = 'PP'
    cfg.single_agent_planner_class = 'MPDEnsemble'
    cfg.stagger_start_time_dt = 0
    cfg.runtime_limit = runtime_limit
    cfg.time_str = time_str
    cfg.trial_number = trial_number
    cfg.render_animation = False
    cfg.seed = seed
    cfg.use_failure_guidance = use_failure_guidance
    cfg.failure_guidance_kwargs = failure_guidance_kwargs
    cfg.pp_max_replans = pp_max_replans
    cfg.pp_use_constraints = pp_use_constraints
    cfg.constraint_weight_scale = constraint_weight_scale
    cfg.pp_continue_on_failure = continue_on_failure
    cfg.failure_data_dir = failure_data_dir
    return cfg


def model_ids_for_instance(instance_name: str, num_agents: int = 3):
    _, _, global_model_ids, _ = get_planning_problem(instance_name, num_agents)
    return sorted({mid for row in global_model_ids for mid in row})


def check_models_available(instance_names, need_failure_model: bool = False, failure_suffix: str = None):
    """Fail fast (instead of one traceback per trial) if a tile's model or dataset is missing."""
    from mmd.models.diffusion_models.failure_guidance import FAILURE_MODEL_SUFFIX, FAILURE_ARGS_NAME
    FAILURE_MODEL_SUFFIX = failure_suffix or FAILURE_MODEL_SUFFIX
    missing = []
    for inst in instance_names:
        for mid in model_ids_for_instance(inst):
            if not os.path.exists(os.path.join(REPO_DIR, 'data_trained_models', mid, 'args.yaml')):
                missing.append(f'success model  data_trained_models/{mid}')
            if not os.path.isdir(os.path.join(REPO_DIR, 'data_trajectories', mid)):
                missing.append(f'dataset        data_trajectories/{mid}  (needed for normalization)')
            if need_failure_model and not os.path.exists(
                    os.path.join(REPO_DIR, 'data_trained_models', mid + FAILURE_MODEL_SUFFIX, FAILURE_ARGS_NAME)):
                missing.append(f'failure model  data_trained_models/{mid}{FAILURE_MODEL_SUFFIX}')
    if missing:
        raise FileNotFoundError('Missing for ' + ', '.join(instance_names) + ':\n  ' +
                                '\n  '.join(sorted(set(missing))) +
                                '\nDownload the full data_trained_models.tar.xz (see README), not the _small one.')
