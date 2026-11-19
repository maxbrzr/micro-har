# Training on the HAICORE cluster

Hydra + submitit, after HARena's setup (`harena-benchmarking/hydra`). One Slurm array task per dataset trains every
listed model for every listed seed (all folds) through the same `run_experiment` as `nano-har-train`. Per seed the
dataset is loaded once, and each fold once for all models. Runs land in the same folder layout
(`<model>_<dataset>_seed<seed>_window3s`) with the same results as local runs, so they can be copied into `runs/` and
read by the paper scripts unchanged.

- `cluster/train.py` – all models and seeds of one dataset; `--multirun dataset=...` gives one task per dataset.
- `cluster/prepare.py` – download datasets on the login node (compute nodes have no internet access).
- `cluster/config/train.yaml`, `prepare.yaml` – paths and training defaults (identical to `nano-har-train`).
- `cluster/config/hydra/launcher/` – `gpu_full` (recommended: one A100, 38 CPUs, 120 GB, 72 h), `gpu_mig` (one
  1g.5gb slice), `cpu` (no GPU request; see below).

HAICORE limits that shape the setup ([batch docs](https://www.nhr.kit.edu/userdocs/haicore/batch/)): partition
`normal`, at most 72 h per job, at most 3 jobs per user at once, 5,000 GPU hours per user and year. Per GPU the
partition assigns 38 CPUs and 125,400 MB by default, and every job gets a full GPU unless it asks for another one. So
the launchers run 3 tasks at a time (`array_parallelism: 3`), and each task takes a full GPU with its CPUs and memory.

Each task first copies its dataset to the node-local SSD (`$TMPDIR`), as HARena's launchers do, and works from
there: it extracts, parses and windows the download on its own CPUs, builds the fold caches of its seeds, and
trains. Each dataset has one task, so this preprocessing runs once per dataset, and nothing heavy runs on the shared
login node. If the dataset was preprocessed before (`prepare.py mode=full`, or copied from elsewhere), the task copies
that too, but never the fold caches (`samples/`, all seeds, up to 25 GB). `stage.mode=false` reads from the workspace instead,
`stage.fold_caches=true` also copies the caches (only useful after `cluster/prepare.py mode=full folds=true`). The copy keeps file names
and modification times, because whar-datasets fingerprints the extracted files by them.

A finished run is skipped at once and an interrupted one resumes at its next fold, so resubmitting the same sweep
after the time limit continues where it stopped. A model that fails is reported, the others go on, and the task
fails at the end. Should two tasks share a dataset (e.g. a second sweep with other models), preprocessing and
fold-cache building hold file locks (`cluster/common.py`), so they do not corrupt each other's caches.

Everything also runs locally (Hydra's basic launcher, one task after another): leave out `hydra/launcher=...`.

## 1. Set up (once, on the login node)

```bash
git clone <nano-har repository> ~/nano-har && cd ~/nano-har
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --group cluster
```

Datasets, runs and Hydra logs go under `NANO_HAR_ROOT`, by default the repository folder (`~/nano-har/datasets`,
`runs`, `hydra`). It must be on the shared file system, which the compute nodes see (home is; a login node's local
disk is not), with about 100-200 GB free (`df -h ~`). A workspace works as well and does not count against the home
quota, but expires: `ws_allocate nano-har 60` and `export NANO_HAR_ROOT=$(ws_find nano-har)`.

Submit from `~/nano-har` with `uv run --group cluster ...`: the Slurm tasks reuse the virtual environment of the
submitting Python, so the compute nodes need no setup.

## 2. Datasets (login node)

The login node has internet access, the compute nodes do not. So download every dataset there, one after another;
only the download runs here, the preprocessing happens in the training tasks. Datasets already downloaded are only
checked.

```bash
uv run --group cluster python cluster/prepare.py --multirun \
    dataset=uma_fall,pamap2,w_har,sad,dsads,mhealth,usc_had,up_fall,motion_sense,wear,uci_har,hhar,hapt,utd_mhad,unimib_shar,wisdm
```

Each downloaded dataset gets a marker file (`<dataset>/.downloaded`). Training tasks in Slurm wait for it (at most
`prepare_wait_hours`, 12 h) before they copy their dataset, so step 3 can be started right after this one, in a
second `tmux` window: with both in the same order (largest first), each task starts as soon as its dataset is
downloaded. A waiting task already holds its GPU and counts GPU hours; downloads take minutes, so this is short.

Options:

- `mode=full` also preprocesses on the login node (marker `.prepared`). Useful for datasets copied from the local
  SSD instead of downloaded, which are already preprocessed: it checks them (rsync may round modification times,
  which makes whar-datasets preprocess again) and marks them.

  ```bash
  rsync -a --exclude 'samples' "/Volumes/Samsung SSD/nano-har/datasets/" <user>@<haicore login node>:<root>/datasets/
  ```
- `mode=full folds=true seed=<n>` also builds the fold caches of a seed; training then needs
  `stage.fold_caches=true` to copy them, up to 25 GB per dataset (PAMAP2) into every task. Rarely worth it.

## 3. Train

The baselines of the paper without results yet (the default `models`: CNN-HAR, TinierHAR, LITEWAY, TinyHAR,
MLP-HAR, random forest) on its 16 datasets, 3 seeds: 16 tasks, one per dataset, 3 running at a time. The largest
datasets come first, so they do not hold up the end of the sweep.

```bash
uv run --group cluster python cluster/train.py --multirun hydra/launcher=gpu_full \
    dataset=uma_fall,pamap2,w_har,sad,dsads,mhealth,usc_had,up_fall,motion_sense,wear,uci_har,hhar,hapt,utd_mhad,unimib_shar,wisdm
```

- Other models or seeds: `"models=[micro-har,liteway-light]"`, `"seeds=[0]"`. Quote list overrides (zsh reads
  `[...]` as a pattern). Variants need Hydra quotes inside: `"models=[micro-har,'micro-har+map_mixing=true,dropout=0.15']"`.
- `gpu_full` gives each task 38 CPUs, which the random forest and data loading use. `gpu_mig` takes the same job
  slot for a 5 GB slice of unknown CPU and memory share; use it only if full GPUs are all busy (`gpu_avail`).
- A task that hits the 72 h limit is stopped by Slurm: the fold in training is lost, finished folds are kept. Submit
  the same command again and it continues (finished datasets end at once).
- Every hour of a task counts against the 5,000 GPU hours per year, also while the random forest runs on the CPUs.
- Launcher settings are overrides too: `hydra.launcher.account=<account>`, `hydra.launcher.timeout_min=600`,
  `hydra.launcher.partition=advanced` (needs extra access).
- Single folds: `splits='0,1'`. Fresh start: `override=true`.
- `squeue -u $USER` shows the tasks; logs are in `$NANO_HAR_ROOT/hydra/train-sweeps/<time>/<n>_<dataset>/`.
- Do not train the same run on the cluster and locally at the same time: both would write the same folder.

## 4. Copy the runs back

```bash
rsync -a <user>@<haicore login node>:<workspace>/runs/ runs/
uv run --group plots python scripts/paper_results.py --paper-dir ../NanoHAR
```
