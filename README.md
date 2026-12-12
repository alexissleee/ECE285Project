# Failure-Informed MMD-PP

An ECE 285 (Fall 2026) course project built on top of
[MMD: Multi-Robot Motion Planning with Diffusion Models](https://github.com/yoraish/mmd) (Shaoul et al., ICLR 2025).
**All of MMD's code, models and data are the work of the original authors**; this fork adds a failure diffusion
model and a modified re-planning step for MMD-PP. The original README is kept in full below.

## What this project adds

- **The success model is left untouched.** MMD's pretrained diffusion model is used as is.
- **A separate failure diffusion model.** It is trained on candidate trajectories that MMD-PP generated and that
  collide with higher-priority robots, and it is conditioned on those robots' trajectories (relative-position
  encoder). It is warm-started from the success model with zero-initialized context layers.
- **Failure-informed guidance.** At each denoising step the success prediction is pushed away from what the
  higher-priority robots add to the failure prediction (contrastive negative guidance), with an adaptive
  strength λ = α(1 − cos(ε_s, ε_f)) as in AFIL (Zheng et al., 2026).
- **Failure-guided refinement of re-plans.** Published MMD-PP fails a problem as soon as a robot has no valid
  candidate. Here, the robot re-plans up to 3 times instead: re-plans 1 and 3 refine its best near-miss (noise it
  to diffusion step 10 of 25 and denoise again, steered by the failure model), and re-plan 2 samples a fresh batch.
  A robot's first attempt is identical to MMD-PP.

## Results (Highways map, 200 new problems, same problems for every method)

| Method | 15 robots | 18 robots | All |
|---|---|---|---|
| MMD-PP as published (no re-plans) | 50.0% | 30.0% | 40.0% |
| MMD-PP + fresh re-plans (same extra budget) | 69.0% | 55.0% | 62.0% |
| **Failure-guided refinement (ours)** | **79.0%** | **62.0%** | **70.5%** |

Against the same-budget fresh re-plans: 25 problems won, 8 lost (exact sign test, p = 0.005). Re-plan candidates
that are valid: 1.0% → 2.2%.

**Strict obstacle check.** MMD checks obstacles on the raw diffusion samples but returns the trajectories after
smoothing, and smoothing can push a robot into a wall. All results above use `--strict_obstacles`
(`MMDParams.check_obstacles_after_smoothing`), which re-checks obstacles and joint limits after smoothing and
drops violating candidates, for every method. It is off by default, so plain MMD behaves as in the original code.

Example (Highways, 18 robots, same problem and sampling seed): the same-budget fresh re-plans end with robots
colliding, while failure-guided refinement repairs the stuck robot's near-miss and solves the problem.

|  ![Fresh re-plans](media/failure/highways18_fresh_replans_collision.gif)  |  ![Ours](media/failure/highways18_ours_success.gif)  |
|:---------------------------------------:|:---------------------------------------------:|
|        MMD-PP + fresh re-plans: collision        |        Failure-guided refinement (ours): success        |

The collision is brief: at time step 14 of 64, two robots overlap near the top middle of the map (red circle).
Only the two colliding robots are colored (all others gray). With failure-guided refinement, robot 15 takes a path further up and the two never touch.

<p align="center">
  <img src="media/failure/highways18_collision_frame.png" width="90%" alt="Frame at time step 14: two robots overlap with fresh re-plans, no overlap with ours">
</p>

<p align="center">
  <img src="media/failure/fig_v2_success.png" width="49%" alt="Success rate by method and number of robots">
  <img src="media/failure/fig_v2_paired.png" width="49%" alt="Problems won and lost against each baseline">
</p>

### What did not work (version 1)

Applying failure guidance to every first-pass sample did not change success at any robot count (left), and did not
consistently reduce collisions with higher-priority robots (right). MMD-PP already discards candidates that collide
with higher-priority robots, and the failure model barely used its context: the validation loss with and without
the higher-priority trajectories differs by at most 0.81% (bottom).

<p align="center">
  <img src="media/failure/fig_scaling.png" width="90%" alt="Version 1: success and colliding candidates vs number of robots">
</p>
<p align="center">
  <img src="media/failure/fig_training_gap.png" width="60%" alt="Version 1: how much the failure model uses the higher-priority trajectories">
</p>

## Running the failure-informed pipeline

Set up the environment and download MMD's data and models as described below, then:

```bash
cd scripts/failure
# 1. Collect failure data with baseline MMD-PP (writes data_failures/).
python collect_failure_data.py --num_trials 400
# 2. Train the failure model (writes data_trained_models/EnvHighways2D-RobotPlanarDisk-FailureRel/).
python train_failure_model.py --model_id EnvHighways2D-RobotPlanarDisk --encoder rel --ctx_dropout 0.2 --suffix=-FailureRel --steps 12000
# 3. Evaluate: published MMD-PP, MMD-PP + fresh re-plans, and ours, on the same problems.
python evaluate_failure_guidance.py --instance EnvHighways2DRobotPlanarDiskRandom --num_agents 15 18 \
    --num_trials 100 --seed 3100 --strict_obstacles --max_replans 0 --scales --alphas
python evaluate_failure_guidance.py --instance EnvHighways2DRobotPlanarDiskRandom --num_agents 15 18 \
    --num_trials 100 --seed 3100 --strict_obstacles --max_replans 3 --replan_mode fresh --scales --alphas
python evaluate_failure_guidance.py --instance EnvHighways2DRobotPlanarDiskRandom --num_agents 15 18 \
    --num_trials 100 --seed 3100 --strict_obstacles --max_replans 3 --replan_mode alternate --refine_t 10 --guide_replans_only \
    --contrastive --failure_suffix=-FailureRel --scales --alphas 8 --no_baseline
# 4. Tables and figures (set the run folders in RUNS / CONFIRM at the top of the script).
python make_v2_report.py
```

Results are written to `results_failure/`. Failure data, trained failure models and results are not committed.

Main files added or changed:
- `mmd/models/diffusion_models/failure_guidance.py`: interaction encoders, failure U-Net, guided sampling.
- `mmd/planners/multi_agent/prioritized_planning.py`: re-plan loop, near-miss refinement (`replan_mode`).
- `mmd/common/failure_data.py` and `scripts/failure/`: data collection, training, evaluation, figures.
- An additional experiment with a "blocking" failure model (`build_blocking_dataset.py`, `score_blocking.py`,
  `train_failure_model.py --data blocking`) did not work and is kept for reference.

---

# Original MMD README

# [Multi-Robot Motion Planning with Diffusion Models](https://multi-robot-diffusion.github.io)

Welcome to our repository implementing MMD, as presented in:

<table style="border: none;">
<tr>
<td style="vertical-align: middle; border: none;">
  <a href="https://arxiv.org/abs/2410.03072">
    <img src="https://img.shields.io/badge/arxiv-%23B31B1B.svg?&style=for-the-badge&logo=arxiv&logoColor=white" alt="arxiv link">
  </a>
</td>
<td style="vertical-align: middle; border: none;">
  <i>Shaoul*, Y., Mishani*, I., Vats*, S., Li, J. and Likhachev, M., 2025. <strong>Multi-Robot Motion Planning with Diffusion Models</strong>. In proceedings of the Thirteenth International Conference on Learning Representations (ICLR), also at AAAI 2025 Workshop on Multi-Agent Path Finding.</i>
</td>
</tr>
</table>

[![MMD video.](media/mmd_youtube.png)](https://www.youtube.com/watch?v=GDXzmoE-1D4&ab_channel=yoraish)

---
This repository includes code for `MMD`, a method for multi-robot motion planning using diffusion models.

**Updates**
- [2024-11-07] We have cleaned up the code and released it on GitHub. The release includes stylistic and efficiency modifications to the code which may lead to slightly different results than those reported in the paper.


---
## Installation
We have tested run our code on Ubuntu 20.04. The code _should_ work on other platforms, but we have not tested it.

### Requirements
- [miniconda](https://docs.conda.io/projects/miniconda/en/latest/index.html)

### Installation Steps
1. Clone this repository and change directory into it:
    ```bash
    cd ~
    git clone https://github.com/yoraish/mmd.git
    cd mmd
    ```
2. Create a conda environment and activate it:
    ```bash
    conda env create -f environment.yml
    conda activate mmd
    ```
3. Install PyTorch. This may be different depending on your system. We used the following command:
    ```bash
   conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.8 -c pytorch -c nvidia
    ```
4. Install the local packages. Those are mostly the work of [An Thai Le](https://github.com/anindex) and [João Carvalho](https://github.com/jacarvalho). Thank you for sharing your code!
    ```bash
   cd deps/torch_robotics
   pip install -e .
   cd ../experiment_launcher
   pip install -e .
   cd ../motion_planning_baselines
   pip install -e .
   cd ../..
   ```
5. Install the `mmd` package:
    ```bash
    pip install -e .
    ```
6. Run the bash setup script to install `gdown`.  
    ```
    bash setup.sh
    ```

---
## Planning with MMD
`mmd` produces data-driven multi-robot trajectories in a single map or in a collection of "tiled" local maps. Let's take a look at how to use it.
### Obtaining Sample Datasets and Models
To make it easy to run `mmd`, we provide sample datasets and a few pre-trained models. We also provide scripts for generating data (slightly modified scripts from [MPD](https://github.com/jacarvalho/mpd-public)). You can download the sample datasets and models with the following commands:

Note: The `data_trained_models` may be prohibitively large for some, so we also provide a smaller version named `data_trained_models_small`.

```bash
conda activate mmd
```

```bash
gdown --id 1Onw0s1pDsMLDfJVOAqmNme4eVVoAkkjz
tar -xJvf data_trajectories.tar.xz

gdown --id 1WO3tpvg-HU0m9RyDvGyfDamo7roBYMud
tar -xJvf data_trained_models.tar.xz
```

Smaller file:
```bash
gdown --id 1idBod6n8u38skqMwe4PEeAUFR1TiMC8h
tar -xJvf data_trained_models_small.tar.xz
# Rename.
mv data_trained_models_small data_trained_models
```

### Running Inference
Let's look at a few ways to run inference with `mmd`.  

#### Inference Script
The simplest way to run `mmd` is via the `inference_multi_agent.py` script, as show below:

```bash
cd scripts/inference
python3 inference_multi_agent.py
```

This script would plan for a team of robots and save a GIF of the result. Modify the `global_model_ids` variable in the script to choose a different model/map. Some results will look like this:

|   ![Empty](media/mmd_six_circle.gif)    |    ![Conveyor](media/mmd_six_conveyor.gif)    |
|:---------------------------------------:|:---------------------------------------------:|
|                Empty Map                |                 Conveyor Map                  |
| ![Highways](media/mmd_ten_highways.gif) | ![Drop-region](media/mmd_five_dropregion.gif) |
|              Highways Map               |                Drop-Region Map                |



Switching the `example_type` variable from `"single_tile"` to `"multi_tile"` will run a multi-tile example, where the tiled map is a 1x2 grid where each cell is an empty map.

[//]: # (<img src="media/mmd_four_1x2.gif" alt="Inference GIF" style="max-width: 300px;">)


The results will be saved under the `mmd/results/` directory.

**A Note on Inference**
In this work, we primarily use the single-robot planner class named `MPDEnsemble`. This class allows composing multiple single-robot diffusion models and planning long-horizon trajectories through a sequence of local maps/skills. We also provide a single-robot planner named `MPD` which is unable to compose models, but could be simpler to understand (it is a "constrainable" version of [MPD](https://github.com/jacarvalho/mpd-public)). We do not guarantee identical behaviors between the two files, but encourage users trying to understand the code to look at `MPD` first. You can use `MPD` as the single-robot planner by changing the `single_agent_planner_class` variable in the inference script. 


---

## Generating a Dataset
### General Datasets
To generate a dataset of trajectories, do the following:
```bash 
conda activate mmd
cd scripts/generate_data
python3 launch_generate_trajectories.py
```
You can choose different maps by modifying the script in `launch_generate_trajectories.py`. In each map, a "skill" motion is specified. The data generation script connects a start position to the beginning of the skill, and its end to the goal position.
The generated data will be saved in the `logs/` directory. In order to use the generated data, please move it to the `~/mmd/data_trajectories/` directory.

### Linear Motion Datasets
Sometimes we are also interested in generating simpler linear motions from start to goal. To do that, please modify the `launch_generate_trajectories.py` script to only produce one trajectory per start/goal pair (`num_trajectories_per_context = 1`), and modify the 
`generate_trajectories.py` script by commenting out the block around line 770 calling `generate_collision_free_trajectories` and uncomment the one below it calling `generate_linear_trajectories`. This is a bit hacky. Sorry :).

## Training Single-Robot Diffusion Models
```bash
cd scripts/train_diffusion
python3 launch_train_01.py
```

## Running Experiment Sets
We provide code for creating experiment sets combining different models, robot numbers, and  multi-robot planning algorithms. To run an example experiment set, do the following:
```bash
conda activate mmd
cd scripts/inference
python3 launch_multi_agent_experiment.py
```

---
## Citation

If you use our work or code in your research, please cite our paper:
```latex
@inproceedings{
shaoul2025multirobot,
title={Multi-Robot Motion Planning with Diffusion Models},
author={Yorai Shaoul and Itamar Mishani and Shivam Vats and Jiaoyang Li and Maxim Likhachev},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=AUCYptvAf3}
}
```

---
## Credits

Parts of this work and software were taken and/or inspired from:
- Major sections (including Torch Robotics, Experiment Launcher, and Motion Planning Baselines) were taken from [https://github.com/jacarvalho/mpd-public](https://github.com/jacarvalho/mpd-public). We appreciate the authors for sharing their code and for making it easy to use! The original license is included in the repository `LICENSE` file.
- [https://github.com/jannerm/diffuser](https://github.com/jannerm/diffuser)

---
## A Few Notes 
* Parts of the code assume a 2D Disk robot with a state vector [x, y, vx, vy]: positions ([x,y]) stacked on velocities ([vx, vy]). This means that using this code for general robots, with different state vectors, may require some modifications. In particular the files `diffusion_ensemble.py` and `mpd_ensemble.py` may need to be modified.
