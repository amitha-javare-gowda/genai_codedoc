"""
Unified MLOps tracking wrapper supporting both W&B and MLflow.
All fine-tuning runs log here; evaluation pipeline calls log_metrics().
"""

import os
from contextlib import contextmanager
from typing import Any

import yaml
from loguru import logger

_config = yaml.safe_load(open("configs/config.yaml"))["mlops"]


class Tracker:
    def __init__(self, run_name: str, tags: dict[str, str] | None = None):
        self.run_name = run_name
        self.tags = tags or {}
        self._wandb_run = None
        self._mlflow_run = None
        self._use_wandb = bool(os.environ.get("WANDB_API_KEY"))
        self._use_mlflow = True

    def start(self):
        if self._use_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=_config["project_name"],
                    entity=_config.get("wandb_entity"),
                    name=self.run_name,
                    tags=list(self.tags.values()),
                    reinit=True,
                )
                logger.info(f"W&B run started: {self._wandb_run.url}")
            except Exception as e:
                logger.warning(f"W&B init failed: {e}")

        if self._use_mlflow:
            try:
                import mlflow
                mlflow.set_tracking_uri(_config["mlflow_tracking_uri"])
                mlflow.set_experiment(_config["project_name"])
                self._mlflow_run = mlflow.start_run(run_name=self.run_name, tags=self.tags)
                logger.info(f"MLflow run started: {self._mlflow_run.info.run_id}")
            except Exception as e:
                logger.warning(f"MLflow init failed: {e}")

    def log_params(self, params: dict[str, Any]):
        if self._wandb_run:
            self._wandb_run.config.update(params)
        if self._mlflow_run:
            import mlflow
            # MLflow param values must be strings ≤ 500 chars
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None):
        if self._wandb_run:
            self._wandb_run.log(metrics, step=step)
        if self._mlflow_run:
            import mlflow
            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str, artifact_path: str | None = None):
        if self._wandb_run:
            import wandb
            self._wandb_run.log_artifact(path)
        if self._mlflow_run:
            import mlflow
            mlflow.log_artifact(path, artifact_path)

    def finish(self):
        if self._wandb_run:
            self._wandb_run.finish()
        if self._mlflow_run:
            import mlflow
            mlflow.end_run()


@contextmanager
def run(run_name: str, params: dict | None = None, tags: dict | None = None):
    tracker = Tracker(run_name, tags)
    tracker.start()
    if params:
        tracker.log_params(params)
    try:
        yield tracker
    finally:
        tracker.finish()
