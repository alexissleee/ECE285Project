"""
Snapshot the current state of the failure-informed MMD-PP experiments into one archive.

    cd scripts/failure
    python save_benchmark.py --name highways_v1            # -> benchmarks/benchmark_<date>_highways_v1.tar.gz
    python save_benchmark.py --name highways_v1 --no_data  # skip data_failures/ (287 MB)

Contents:
    README.md        what is in here, git commit, how each result was produced (commands), headline numbers
    code/            changes.patch (tracked files vs. HEAD) + full copies of every added/changed source file
    results/         results_failure/ (every eval folder: args.txt, trials.csv, summary.csv; report/ figures + summary.md)
    gifs/            rendered animations, renamed <eval>_<variant>_<map>_n<robots>_trial<k>.gif
    models/          data_trained_models/*-Failure* (failure models + training histories)
    data_failures/   the collected candidate batches (unless --no_data)
    env/             conda / pip package lists
Per-trial .pkl files in scripts/failure/results are not copied (large; nothing in the report needs them).
"""
import argparse
import ast
import glob
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime

from _common import REPO_DIR

CHANGED_SOURCES = [  # Added or modified source files (besides scripts/failure/*.py).
    'mmd/models/diffusion_models/failure_guidance.py',
    'mmd/common/failure_data.py',
    'mmd/common/experiments/experiments.py',
    'mmd/config/mmd_experiment_configs.py',
    'mmd/config/mmd_params.py',
    'mmd/planners/multi_agent/prioritized_planning.py',
    'mmd/planners/single_agent/common.py',
    'mmd/planners/single_agent/mpd_ensemble.py',
    'scripts/inference/inference_multi_agent.py',
    'environment.yml',
    'requirements.txt',
]


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, cwd=REPO_DIR, capture_output=True, text=True).stdout
    except Exception as e:  # noqa: BLE001
        return f'<failed: {e}>'


def eval_command(args: dict) -> str:
    """Reconstruct the evaluate_failure_guidance.py command from an args.txt dict."""
    parts = ['python evaluate_failure_guidance.py', f"--instance {args['instance']}",
             '--num_agents ' + ' '.join(map(str, args['num_agents'])), f"--num_trials {args['num_trials']}",
             f"--seed {args['seed']}"]
    parts.append('--scales ' + ' '.join(f'{s:g}' for s in args.get('scales', [])))
    parts.append('--alphas ' + ' '.join(f'{a:g}' for a in args.get('alphas', [])))
    if args.get('contrastive'):
        parts.append('--contrastive')
    if args.get('failure_suffix', '-Failure') != '-Failure':
        parts.append(f"--failure_suffix={args['failure_suffix']}")
    if args.get('max_replans'):
        parts.append(f"--max_replans {args['max_replans']}")
    if args.get('guide_replans_only'):
        parts.append('--guide_replans_only')
    if args.get('form', 'cfg') != 'cfg':
        parts.append(f"--form {args['form']}")
    if args.get('t_min'):
        parts.append(f"--t_min {args['t_min']}")
    for flag in ('no_constraints', 'stop_on_failure', 'no_baseline', 'render_animation'):
        if args.get(flag):
            parts.append('--' + flag)
    return ' '.join(parts)


def copy_gifs(dst):
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(REPO_DIR, 'scripts', 'failure', 'results', '*', '**', '*.gif'), recursive=True):
        rel = os.path.relpath(f, os.path.join(REPO_DIR, 'scripts', 'failure', 'results')).split(os.sep)
        run = rel[0]  # eval_<time>_<variant>
        inst = next((p.split('___')[1] for p in rel if p.startswith('instance_name___')), 'map')
        inst = inst.replace('Env', '').replace('2DRobotPlanarDiskRandom', '')
        nag = next((p.split('___')[1] for p in rel if p.startswith('num_agents___')), '?')
        trial = rel[-2]
        shutil.copy(f, os.path.join(dst, f'{run}_{inst}_n{nag}_trial{trial}.gif'))
        n += 1
    return n


def readme(name, out, n_gifs, with_data):
    commit = sh('git rev-parse HEAD').strip()
    L = [f'# Benchmark snapshot: {name}', '',
         f'Created {datetime.now():%Y-%m-%d %H:%M}. Base repo commit (yoraish/mmd): `{commit}`; this project\'s '
         'changes are in `code/` (uncommitted at snapshot time).', '',
         '## Layout', '',
         '- `code/changes.patch`: diff of tracked files vs. that commit (`git apply code/changes.patch`).',
         '- `code/<path>`: full copies of every added or modified source file (new files are not in the patch).',
         '- `results/`: copy of `results_failure/`. One folder per evaluation run (`args.txt`, `trials.csv`, '
         '`summary.csv`), and `report/` with the figures and `summary.md` (all report numbers).',
         f'- `gifs/`: {n_gifs} animations, named `<eval run>_<variant>_<map>_n<robots>_trial<k>.gif`.',
         '- `models/`: failure models. `-Failure` = global encoder; `-FailureCtr` = global + context dropout; '
         '`-FailureRel` = relative encoder + context dropout. `failure_args.yaml` holds the training history.',
         '- `data_failures/`: collected candidate batches used for training.' if with_data else
         '- `data_failures/`: not included (snapshot made with --no_data).',
         '- `env/`: package lists (`conda_list.txt`, `pip_freeze.txt`).', '',
         '## How each evaluation run was produced', '',
         'Run from `scripts/failure/`. Each run includes its own baseline on identical problems and seeds, so runs '
         'are reproducible exactly (same seed gives the same problems and samples).', '',
         '| Folder | Command |', '|---|---|']
    for d in sorted(glob.glob(os.path.join(REPO_DIR, 'results_failure', 'eval_*'))):
        f = os.path.join(d, 'args.txt')
        if not os.path.exists(f):
            continue
        try:
            cmd = eval_command(ast.literal_eval(open(f).read()))
        except Exception:  # noqa: BLE001
            cmd = open(f).read().strip()
        L.append(f'| `{os.path.basename(d)}` | `{cmd}` |')
    L += ['', '## Failure models (training commands)', '',
          '```bash',
          'python train_failure_model.py --model_id EnvConveyor2D-RobotPlanarDisk   # -> -Failure (stopped early)',
          'python train_failure_model.py --model_id EnvHighways2D-RobotPlanarDisk   # -> -Failure (stopped early)',
          'python train_failure_model.py --model_id EnvHighways2D-RobotPlanarDisk --suffix=-FailureCtr '
          '--ctx_dropout 0.2 --steps 12000',
          'python train_failure_model.py --model_id EnvHighways2D-RobotPlanarDisk --suffix=-FailureRel '
          '--encoder rel --ctx_dropout 0.2 --steps 12000',
          '```', '',
          'Data: `python collect_failure_data.py --instances EnvConveyor2DRobotPlanarDiskRandom '
          'EnvHighways2DRobotPlanarDiskRandom` (400 trials, seed 100000).', '',
          'Figures: `python make_report_figures.py` (edit `RUNS` there if folders change).', '']
    summary = os.path.join(REPO_DIR, 'results_failure', 'report', 'summary.md')
    if os.path.exists(summary):
        L += ['---', '', open(summary).read().replace('# Failure-informed', '## Results: failure-informed', 1)]
    with open(os.path.join(out, 'README.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='snapshot')
    p.add_argument('--no_data', action='store_true', help='Skip data_failures/ (287 MB).')
    p.add_argument('--keep_folder', action='store_true', help='Keep the unpacked folder next to the archive.')
    args = p.parse_args()

    stamp = datetime.now().strftime('%Y-%m-%d')
    root = os.path.join(REPO_DIR, 'benchmarks')
    out = os.path.join(root, f'benchmark_{stamp}_{args.name}')
    if os.path.exists(out) or os.path.exists(out + '.tar.gz'):
        raise SystemExit(f'{out} already exists; pick another --name.')
    os.makedirs(out)

    # Code.
    code = os.path.join(out, 'code')
    os.makedirs(code)
    with open(os.path.join(code, 'changes.patch'), 'w') as f:
        f.write(sh('git diff HEAD'))
    for rel in CHANGED_SOURCES + [os.path.relpath(f, REPO_DIR) for f in
                                  glob.glob(os.path.join(REPO_DIR, 'scripts', 'failure', '*.py'))]:
        src = os.path.join(REPO_DIR, rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(os.path.join(code, rel)), exist_ok=True)
            shutil.copy(src, os.path.join(code, rel))

    # Results, gifs, models, data, env.
    shutil.copytree(os.path.join(REPO_DIR, 'results_failure'), os.path.join(out, 'results'))
    n_gifs = copy_gifs(os.path.join(out, 'gifs'))
    for d in glob.glob(os.path.join(REPO_DIR, 'data_trained_models', '*-Failure*')):
        shutil.copytree(d, os.path.join(out, 'models', os.path.basename(d)))
    if not args.no_data:
        shutil.copytree(os.path.join(REPO_DIR, 'data_failures'), os.path.join(out, 'data_failures'))
    os.makedirs(os.path.join(out, 'env'))
    conda = os.path.join(os.path.dirname(os.path.dirname(sys.prefix)), 'bin', 'conda')  # <base>/envs/<env>
    with open(os.path.join(out, 'env', 'conda_list.txt'), 'w') as f:
        f.write(sh(f'{conda if os.path.exists(conda) else "conda"} list -p {sys.prefix} --export 2>/dev/null'))
    with open(os.path.join(out, 'env', 'pip_freeze.txt'), 'w') as f:
        f.write(sh(f'{sys.executable} -m pip freeze 2>/dev/null'))
    readme(args.name, out, n_gifs, not args.no_data)

    archive = out + '.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(out, arcname=os.path.basename(out))
    if not args.keep_folder:
        shutil.rmtree(out)
    print(f'Saved {archive} ({os.path.getsize(archive) / 1e6:.0f} MB, {n_gifs} gifs)')


if __name__ == '__main__':
    main()
