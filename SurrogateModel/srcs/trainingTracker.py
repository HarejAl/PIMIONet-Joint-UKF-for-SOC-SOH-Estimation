import os
import json
import csv
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Iterable, List
import torch
import matplotlib.pyplot as plt

def make_run_dir(run_base_dir: str, run_name: str) -> str:
    os.makedirs(run_base_dir, exist_ok=True)
    run_dir = os.path.join(run_base_dir, run_name)

    if not os.path.exists(run_dir):
        os.makedirs(run_dir, exist_ok=True)
        return run_dir

    i = 1
    while True:
        candidate = f"{run_dir}_{i:03d}"
        if not os.path.exists(candidate):
            os.makedirs(candidate, exist_ok=True)
            return candidate
        i += 1


def setup_logger(log_path: str, logger_name: str = "train", also_console: bool = True) -> logging.Logger:
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers (notebooks / repeated runs)
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if also_console:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    logger.propagate = False
    return logger


def write_config_json(config_path: str, config: dict) -> None:
    def _default(o):
        return str(o)  # last-resort for non-JSON types
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, sort_keys=True, default=_default)


class TrainingTracker:
    def __init__(
        self,
        run_base_dir: str,
        run_name: str,
        enable_logger: bool = True,
        enable_config: bool = True,
        enable_metrics: bool = True,
        also_console: bool = True,
        log_every: int = 10,
        monitor: str = "val_loss",
        mode: str = "min",  # "min" for loss, "max" for score/accuracy
        config: Optional[Dict[str, Any]] = None,
        save_last: bool = True,
        save_full_model_object: bool = False,
        enable_plot: bool = True,
        plot_keys: tuple = ("train_loss", "val_loss",),  ### Just for plotting
        ## For .csv it automatically saves the data provided 
        patience: int = 20,
    ) -> None:
        # user params
        self.run_base_dir = run_base_dir
        self.run_name = run_name

        self.enable_logger = enable_logger
        self.enable_config = enable_config
        self.enable_metrics = enable_metrics
        self.also_console = also_console

        if log_every <= 0:
            raise ValueError("log_every must be >= 1")
        self.log_every = log_every

        self.monitor = monitor
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.mode = mode

        self.config = config or {}

        self.save_last = save_last
        self.save_full_model_object = save_full_model_object

        self.enable_plot = enable_plot
        self.plot_keys = plot_keys

        # internal state placeholders
        self.run_dir: Path = None  # type: ignore
        self.ckpt_dir: Path = None  # type: ignore
        self.best_path: Path = None  # type: ignore
        self.last_path: Path = None  # type: ignore
        self.metrics_path: Optional[Path] = None
        self.config_path: Optional[Path] = None
        self.log_path: Optional[Path] = None
        self.logger: Optional[logging.Logger] = None

        self.best_value: float = float("inf") if self.mode == "min" else -float("inf")
        self.best_epoch: int = -1
        self.patience: int = patience

        self._last_improve_epoch: int = -1

        self._csv_header_written: bool = False
        self._csv_header: Optional[Iterable[str]] = None

        # init filesystem + logger/config/metrics
        self._init_run()

    def _init_run(self) -> None:
        # --- dirs
        self.run_dir = Path(make_run_dir(self.run_base_dir, self.run_name))
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.best_path = self.ckpt_dir / "best.pt"
        self.last_path = self.ckpt_dir / "last.pt"

        # --- metrics
        if self.enable_metrics:
            self.metrics_path = self.run_dir / "metrics.csv"
            with open(self.metrics_path, "w", newline="") as f:
                pass

        # --- config
        if self.enable_config:
            self.config_path = self.run_dir / "config.json"
            write_config_json(str(self.config_path), self.config)

        # --- logger
        if self.enable_logger:
            self.log_path = self.run_dir / "training.log"
            self.logger = setup_logger(
                str(self.log_path),
                logger_name=f"train_{self.run_dir.name}",
                also_console=self.also_console,
            )
            self.logger.info("Training started.")
            self.logger.info(f"run_dir: {self.run_dir}")
            self.logger.info(f"log_every: {self.log_every}")

    def _is_improvement(self, value: float) -> bool:
        return (value < self.best_value) if self.mode == "min" else (value > self.best_value)

    def _write_metrics_row(self, row_dict: Dict[str, Any]) -> None:
        if not self.enable_metrics or self.metrics_path is None:
            return

        if not self._csv_header_written:
            self._csv_header = list(row_dict.keys())
            with open(self.metrics_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_header)
                writer.writeheader()
                writer.writerow(row_dict)
            self._csv_header_written = True
            return

        missing = [k for k in self._csv_header if k not in row_dict]
        extra = [k for k in row_dict if k not in self._csv_header]
        if missing or extra:
            raise ValueError(
                f"Metrics keys changed.\nMissing: {missing}\nExtra: {extra}\n"
                f"Expected header: {self._csv_header}"
            )

        with open(self.metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_header)
            writer.writerow(row_dict)

    def _save_checkpoint(
        self,
        path: Path,
        epoch: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        extra = extra or {}
        if self.save_full_model_object:
            payload = {
                "epoch": epoch,
                "model": model,
                "optimizer_state": optimizer.state_dict() if optimizer else None,
                "extra": extra,
                "monitor": self.monitor,
                "mode": self.mode,
                "best_value": self.best_value,
                "best_epoch": self.best_epoch,
            }
        else:
            payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict() if optimizer else None,
                "extra": extra,
                "monitor": self.monitor,
                "mode": self.mode,
                "best_value": self.best_value,
                "best_epoch": self.best_epoch,
            }
        torch.save(payload, str(path))

    def plot_loss(self) -> None:
        if not self.enable_plot or not self.enable_metrics or self.metrics_path is None:
            return

        png_path = str(self.run_dir / "loss_history.png")

        # Ensure plot_keys is iterable and non-empty
        plot_keys = list(self.plot_keys) if self.plot_keys is not None else []
        if not plot_keys:
            return

        epochs: List[int] = []
        series: Dict[str, List[float]] = {k: [] for k in plot_keys}

        with open(self.metrics_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            if "epoch" not in fieldnames:
                return

            # Keep only keys that exist in the CSV
            valid_keys = [k for k in plot_keys if k in fieldnames]
            if not valid_keys:
                return

            # Rebuild series dict to contain only valid keys
            series = {k: [] for k in valid_keys}

            for row in reader:
                # Skip rows with missing epoch
                if not row.get("epoch"):
                    continue

                try:
                    ep = int(row["epoch"])
                except ValueError:
                    continue

                # Parse available values; if any key missing/invalid in this row, store NaN
                epochs.append(ep)
                for k in valid_keys:
                    val = row.get(k, "")
                    try:
                        series[k].append(float(val))
                    except (ValueError, TypeError):
                        series[k].append(float("nan"))

        if not epochs:
            return

        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.set_yscale("log")

        # Labels: nicer defaults for common names, otherwise use the key
        pretty = {
            "train_loss": "Training loss",
            "val_loss": "Validation loss",
            "loss_train": "Training loss",
            "loss_val": "Validation loss",
            "training_loss": "Training loss",
            "validation_loss": "Validation loss",
        }

        for k, y in series.items():
            ax.plot(epochs, y, label=pretty.get(k, k))

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss history")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, format="png")
        plt.close(fig)

    def early_stop_check(self, *, epoch: int) -> bool:
        """
        Returns True if training should stop early.
        """

        # Stop if no improvement for `patience` epochs
        if (epoch - self.best_epoch) >= self.patience:
            if self.logger:
                self.logger.info(
                    f"Early stopping triggered at epoch={epoch}. "
                    f"No improvement in {self.patience} epochs. "
                    f"best_{self.monitor}={self.best_value:.6g} at epoch={self.best_epoch}."
                )
            return True

        return False

    def update(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        **metrics: float,
    ) -> Dict[str, Any]:
        
## provide the metrics in the following way trainer.update(epoch, ..., train_loss = xxx, val_loss = yyy, accuracy_loss = zzz, ...)
## the code creates itself a dictionary metrics = {'train_loss':xxx, 'val_loss':yyy, ... }

        if self.monitor not in metrics:
            raise ValueError(f"monitor='{self.monitor}' not found in metrics keys: {list(metrics.keys())}")

        monitor_value = float(metrics[self.monitor])

        # always store metrics row
        self._write_metrics_row({"epoch": epoch, **metrics})

        if epoch % self.log_every == 0:

            # best checkpoint independent of log_every
            improved = self._is_improvement(monitor_value)
            if improved:
                self.best_value = monitor_value
                self.best_epoch = epoch
                self._save_checkpoint(self.best_path, epoch, model, optimizer, extra={"metrics": metrics})
                if self.logger:
                    self.logger.info(f"New best: {self.monitor}={monitor_value:.2e} at epoch={epoch} -> {self.best_path}")

            if self.logger:
                msg = " | ".join([f"epoch={epoch}"] + [f"{k}={metrics[k]:.2e}" for k in metrics])
                self.logger.info(msg)

            if self.save_last:
                self._save_checkpoint(self.last_path, epoch, model, optimizer, extra={"metrics": metrics})

            self.plot_loss()

        # return {
        #     "improved": improved,
        #     "best_value": self.best_value,
        #     "best_epoch": self.best_epoch,
        #     "run_dir": str(self.run_dir),
        #     "best_path": str(self.best_path),
        #     "last_path": str(self.last_path)
        # }

    def close(self) -> None:
        self.logger.info("Training finished.")
        if not self.logger:
            return
        for h in list(self.logger.handlers):
            h.close()
            self.logger.removeHandler(h)
        self.logger = None
