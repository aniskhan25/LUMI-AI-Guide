# 5. Experiment Tracking

Track metrics across runs so you can compare experiments and catch regressions. All three tools below follow the same pattern: **only rank 0 logs**, everything else trains normally.

## TensorBoard

Built into PyTorch, no account needed. Logs are written locally and visualised via the LUMI web interface.

```python
from torch.utils.tensorboard import SummaryWriter

if rank == 0:
    writer = SummaryWriter("runs")

# in training loop (rank 0 only):
writer.add_scalar("training loss", loss, epoch)
writer.add_scalar("validation accuracy", accuracy, epoch)
```

```bash
sbatch run_tensorboard.sh
```

Logs are written to `runs/`. To visualise, open the [LUMI web interface](https://www.lumi.csc.fi), go to **Apps → TensorBoard**, and point it at your `runs/` directory.

## MLflow

Open source, no account needed. Runs are stored locally (directory or SQLite) and visualised via the LUMI web interface.

```python
import mlflow

if rank == 0:
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(os.environ["PWD"] + "/mlruns")
    mlflow.start_run(run_name=os.getenv("SLURM_JOB_ID"))

# in training loop (rank 0 only):
mlflow.log_metric("loss", loss, step=epoch)
mlflow.log_metric("accuracy", accuracy, step=epoch)
```

```bash
sbatch run_mlflow.sh
```

To visualise, go to **Apps → MLflow** in the LUMI web interface and point it at the `mlruns/` directory created in the lesson folder, for example:

```
/scratch/project_462000131/<username>/LUMI-AI-Guide/5-experiment-tracking/mlruns
```

File-based tracking avoids the MLflow schema version mismatch between the container (MLflow 3.18.0) and the LUMI dashboard (MLflow 3.11.1). File-based tracking is also preferred over SQLite on Lustre filesystems, where many small random writes perform poorly.

From MLflow 3.18 the file store is in maintenance mode and MLflow raises an error when you use it unless `MLFLOW_ALLOW_FILE_STORE=true` is set, which is why the script sets it before choosing the tracking URI.

Check what your container ships before assuming the versions above still hold:

```bash
singularity run "$CONTAINER" pip list | grep -i mlflow
```

If you specifically need a SQLite database compatible with the LUMI dashboard, downgrade MLflow to 3.11.1 inside a virtual environment layered on the container, then activate it before running:

```bash
# on a compute node (e.g. sbatch or salloc on small)
singularity exec "$CONTAINER" python -m venv --system-site-packages mlflow-env
singularity exec "$CONTAINER" mlflow-env/bin/pip install mlflow==3.11.1
```

Then in `run_mlflow.sh`, replace the `singularity run` call with:

```bash
srun singularity run "$CONTAINER" bash -c '
  source mlflow-env/bin/activate
  python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 visiontransformer_ddp_mlflow.py
'
```

And switch the tracking URI back to SQLite in `visiontransformer_ddp_mlflow.py`:

```python
mlflow.set_tracking_uri("sqlite:///" + os.environ["PWD"] + "/mlruns.db")
```

## Weights & Biases

Cloud-hosted dashboard with automatic system metrics (GPU utilisation, power, memory). Requires a free account and API key.

```bash
export WANDB_API_KEY=<your_api_key>
```

```python
import wandb

if rank == 0:
    wandb.init(project="my-project", config={"lr": 0.001, "epochs": 10})

# in training loop (rank 0 only):
wandb.log({"loss": loss, "acc": accuracy})
```

```bash
sbatch run_wandb.sh
```

Results appear at [wandb.ai](https://wandb.ai). W&B also automatically captures `rocm-smi` system metrics during the run.

## Choosing a tool

| | TensorBoard | MLflow | W&B |
|---|---|---|---|
| Account required | No | No | Yes (free) |
| Stored locally | Yes | Yes | No (cloud) |
| System metrics | No | No | Yes (automatic) |
| LUMI web UI | Yes | Yes | No |

## Next

[6. Foundation Model Adaptation](../6-foundation-model-adaptation/README.md)
