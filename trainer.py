import os
import copy
import time

from abc import ABC, abstractmethod
from os.path import join
from typing import Any, Dict, Optional, Tuple, Union
import torch
import tqdm
from torch.utils.data import DataLoader

from config import Config
from utils import set_global_seed, to_device, config_to_dict, get_device, dict_to_config_like, deep_update_dict

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# W&B optional: import only if available
try:
    import wandb

    _WANDB_AVAILABLE = True
except Exception:
    _WANDB_AVAILABLE = False


# ------------ Abstract Class Trainer ------------

class AbstractTrainer(ABC):
    """
    Abstract Class for Training Loops.
    Subclass this and implement the abstract methods to create a custom trainer.
    Supports W&B logging and hyperparameter sweeps.
    """

    def __init__(
            self,
            config: Config,
            project: Optional[str] = None,
            run_name: Optional[str] = None,
            use_wandb: bool = True,
            workdir: str = "./runs",
            best_metric_name: str = "val/loss",
            maximize_metric: bool = False,
    ):
        """
        :param config: The config object (instance of Config class)
        :param project: W&B project name
        :param run_name: name of the W&B run
        :param use_wandb: True to use W&B logging (if wandb is installed)
        :param workdir: base directory to save checkpoints and artifacts
        :param best_metric_name: metric to track for best checkpoint (e.g. 'val/loss' or 'val/accuracy')
        :param maximize_metric: true if the best metric should be maximized (e.g. accuracy), false if minimized (e.g. loss)
        """
        self.ConfigClass = config.__class__
        self.base_config = config
        self.project = project
        self.run_name = run_name
        self.use_wandb = use_wandb and _WANDB_AVAILABLE

        # create workdir if not exists
        self.workdir = workdir
        os.makedirs(self.workdir, exist_ok=True)

        self.best_metric_name = best_metric_name
        self.maximize_metric = maximize_metric

        # Device & Seed
        # cfgd = config_to_dict(config)
        # seed = cfgd.get("seed", 42)
        # set_global_seed(seed)
        self.device = get_device(self.base_config.device_nr)

        # Placeholders, will be initialized in prepare()
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        self.train_loader: Optional[DataLoader] = None
        self.valid_loader: Optional[DataLoader] = None

        # Tracking
        self._best_metric = float("-inf") if self.maximize_metric else float("inf")
        self._best_ckpt_path = os.path.join(self.workdir, "best.pt")
        self._best_ckpt_cindex_path = os.path.join(self.workdir, "best_cindex.pt")
        self._best_ckpt_end_path = os.path.join(self.workdir, "final.pt")

    # ---------- Abstract API (Subclasses have to implement this) ----------

    @abstractmethod
    def build_model(self) -> Optional[torch.nn.Module]:
        """
        Erzeuge und gebe das Modell zurück.
        """
        raise NotImplementedError

    @abstractmethod
    def build_dataloaders(self) -> Tuple[DataLoader, Optional[DataLoader]]:
        """
        Erzeuge Train/Valid Dataloaders.
        Return: (train_loader, valid_loader or None)
        """
        raise NotImplementedError

    @abstractmethod
    def build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        """
        Erzeuge den Optimizer.
        """
        raise NotImplementedError

    def build_scheduler(self, optimizer: torch.optim.Optimizer):
        """
        Optional: build scheduler for optimizer.
        :return: scheduler or None
        """
        return None

    def set_traninable_layers(self, net: torch.nn.Module, require_grad: bool = True):
        """
        Set specified layers to be trainable.
        :param require_grad: set to True to make layers trainable, False to freeze them.
        :param model: The model containing the layers to be set.
        :return: None
        """

        for name, param in net.named_parameters():
            print(name)
            param.requires_grad = require_grad

    def set_visual_proj_trainable(self, net, require_grad: bool = True):
        """
        Set the projection head layers to be trainable.
        :param require_grad: set to True to make layers trainable, False to freeze them.
        :return: None
        """
        for name, param in net.named_parameters():
            if "head" in name:
                param.requires_grad = require_grad
                print(f"Layer {name} is trainable.")

    @abstractmethod
    def build_criterion(self):
        """
        Loss-Funktion erzeugen.
        """
        raise NotImplementedError

    @abstractmethod
    def train_step(self, batch) -> Dict[str, Union[float, torch.Tensor]]:
        """
        Ein Trainingsschritt. Muss mind. 'loss' zurückgeben.
        Optional weitere Metriken (z.B. accuracy).
        """
        raise NotImplementedError

    @abstractmethod
    def valid_step(self, batch) -> Dict[str, Union[float, torch.Tensor]]:
        """
        Ein Validierungsschritt. Muss mind. 'loss' zurückgeben.
        """
        raise NotImplementedError

    def predict_step(self, batch) -> Any:
        """
        Optional: Inferenzschritt.
        """
        raise NotImplementedError

    def save_artifacts(self):
        # save dictionary of config
        cfg_path = os.path.join(self.workdir, "config.yaml")
        with open(cfg_path, "w") as f:
            import yaml
            yaml.dump(config_to_dict(self.base_config), f)

    # ---------- Setup ----------

    def prepare(self):
        """
        Modell, Loader, Optimizer, Scheduler, Criterion erstellen.
        """
        self.model_class = self.build_model()
        self.model = self.model_class.model.to(self.device)
        self.train_loader, self.valid_loader = self.build_dataloaders()
        self.optimizer = self.build_optimizer(self.model)
        self.scheduler = self.build_scheduler(self.optimizer)
        self.criterion = self.build_criterion()

    # ---------- Training ----------

    def fit(self) -> Dict[str, Any]:
        """
        Start the training process for one specified configuration.
        """
        cfg = config_to_dict(self.base_config)
        epochs = self.base_config.trainer.epochs
        grad_clip = self.base_config.trainer.grad_clip
        early_stop_patience = self.base_config.trainer.early_stopping_patience

        # W&B Init
        run = None
        created_here = False
        if self.use_wandb:
            if wandb.run is None:
                run = wandb.init(
                    project=self.project,
                    name=self.run_name,
                    config=cfg,
                    reinit=True
                )
                created_here = True
            else:
                run = wandb.run  # already initialized

        self.prepare()

        best_epoch = -1
        epochs_no_improve = 0
        best_c_index = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_metrics = self._run_epoch(self.train_loader, train=True, grad_clip=grad_clip)
            valid_metrics = {}
            if self.valid_loader is not None:
                valid_metrics = self._run_epoch(self.valid_loader, train=False)

            # W&B Logging
            if self.use_wandb:
                log_dict = {}
                for k, v in train_metrics.items():
                    log_dict[f"train/{k}"] = v
                for k, v in valid_metrics.items():
                    log_dict[f"val/{k}"] = v
                log_dict["epoch"] = epoch
                log_dict["time/epoch_s"] = time.time() - t0
                wandb.log(log_dict)

            # Scheduler Step (e.g. ReduceLROnPlateau needs valid metric)
            if self.scheduler is not None:
                try:
                    # Support ReduceLROnPlateau
                    if hasattr(self.scheduler, "step") and "metrics" in self.scheduler.step.__code__.co_varnames:
                        metric_val = valid_metrics.get("loss", train_metrics.get("loss"))
                        self.scheduler.step(metric_val)
                    else:
                        self.scheduler.step()
                except Exception:
                    pass

            # Best-Checkpoint
            metric_now = valid_metrics.get("loss") if self.best_metric_name == "val/loss" else \
                valid_metrics.get(self.best_metric_name.replace("val/", ""), None) or \
                train_metrics.get(self.best_metric_name.replace("train/", ""), None)

            val_c_index = valid_metrics.get("c_index_10y", None)

            if val_c_index > best_c_index:
                best_c_index = val_c_index
                self._save_checkpoint(self._best_ckpt_cindex_path)

            improved = False
            if metric_now is not None:
                if self.maximize_metric:
                    improved = metric_now > self._best_metric
                else:
                    improved = metric_now < self._best_metric

            if improved:
                self._best_metric = float(metric_now)
                best_epoch = epoch
                epochs_no_improve = 0
                self._save_checkpoint(self._best_ckpt_path)
            else:
                epochs_no_improve += 1

            # Early Stopping
            if early_stop_patience is not None and epochs_no_improve >= int(early_stop_patience):
                print(f"[EarlyStopping] Keine Verbesserung nach {epochs_no_improve} Epochen. Stoppe.")
                break

        # Save Artifacts
        self.save_artifacts()
        self._save_checkpoint(self._best_ckpt_end_path)

        if self.use_wandb and run is not None:
            run.summary["best_metric_name"] = self.best_metric_name
            run.summary["best_metric_value"] = self._best_metric
            run.summary["best_epoch"] = best_epoch

            # Best-Checkpoint als Artefakt
            if self.use_wandb and run is not None:
                run.summary["best_metric_name"] = self.best_metric_name
                run.summary["best_metric_value"] = self._best_metric
                run.summary["best_epoch"] = best_epoch
                if self.base_config.wandb.upload_best_model:
                    if os.path.exists(self._best_ckpt_path):
                        wandb.save(self._best_ckpt_path)
                if created_here:  # close only if we created it
                    wandb.finish()

        return {
            "best_metric_name": self.best_metric_name,
            "best_metric_value": self._best_metric,
            "best_epoch": best_epoch,
            "best_ckpt_path": self._best_ckpt_path if os.path.exists(self._best_ckpt_path) else None
        }

    def _run_epoch(self, loader: DataLoader, train: bool, grad_clip: Optional[float] = None) -> Dict[str, float]:
        assert loader is not None, "Dataloader ist None."
        self.model.train(mode=train)
        running: Dict[str, float] = {}
        n = 0

        pbar = tqdm.tqdm(loader, desc="Train" if train else "Valid", leave=False, ncols=150)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                metrics = self.train_step(batch)  # train step needs to return dict with 'loss' key
                loss = metrics["loss"]
                if isinstance(loss, torch.Tensor):
                    loss = loss.mean()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()
            else:
                with torch.no_grad():
                    metrics = self.valid_step(batch)

            # collect metrics
            for k, v in metrics.items():
                val = float(v.detach().cpu().item() if isinstance(v, torch.Tensor) else v)
                running[k] = running.get(k, 0.0) + val
            n += 1

            temp_dict = {k: v / max(n, 1) for k, v in running.items()}

            pbar.set_postfix(temp_dict)

        # Mean Values
        metric_dict = {k: v / max(n, 1) for k, v in running.items()}

        print(f"[Epoch {n}/{len(loader)}]", metric_dict)
        return metric_dict

    # ---------- Checkpointing ----------

    def _save_checkpoint(self, path: str):
        state = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "config": config_to_dict(self.base_config),
            "best_metric": self._best_metric
        }
        torch.save(state, path)

    def load_checkpoint(self, path: str, load_optimizer: bool = False, load_scheduler: bool = False):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        if load_optimizer and self.optimizer and ckpt.get("optimizer_state"):
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if load_scheduler and self.scheduler and ckpt.get("scheduler_state"):
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self._best_metric = ckpt.get("best_metric", self._best_metric)

    # ---------- Configuration & HPO ----------

    @classmethod
    def _merge_configs_for_run(cls, base_config: Config, wandb_config: Optional[Dict[str, Any]] = None,
                               runtime_overrides: Optional[Dict[str, Any]] = None) -> Config:
        """
        Merge: base_config <- wandb_config <- runtime_overrides
        """
        base_dict = config_to_dict(base_config)
        if wandb_config is not None:
            base_dict = deep_update_dict(base_dict, wandb_config)
        if runtime_overrides is not None:
            base_dict = deep_update_dict(base_dict, runtime_overrides)
        return dict_to_config_like(base_config.__class__, base_dict)

    @classmethod
    def train_with_config(cls, config: Config, *trainer_args, **trainer_kwargs) -> Dict[str, Any]:
        """
        Train with a single configuration (no HPO).
        """
        trainer = cls(config, *trainer_args, **trainer_kwargs)
        return trainer.fit()

    # --- W&B Sweep (HPO) ---

    @staticmethod
    def _expand_dot_keys(flat: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert {"trainer.epochs": 10, "optim.lr": 1e-4} in
        {"trainer": {"epochs": 10}, "optim": {"lr": 1e-4}} um.
        """
        nested: Dict[str, Any] = {}
        for k, v in flat.items():
            if "." not in k:
                # flat keys without dot
                # W&B kann auch plain Keys liefern.
                target = nested
                if k in target and isinstance(target[k], dict) and isinstance(v, dict):
                    # deep merge, if necessary
                    target[k] = {**target[k], **v}
                else:
                    target[k] = v
                continue

            parts = k.split(".")
            cur = nested
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = v
        return nested

    @staticmethod
    def _deep_update(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
        """Recursive Update (overlay -> base). Return a new copy."""
        out = copy.deepcopy(base)
        for k, v in overlay.items():
            if (
                    k in out
                    and isinstance(out[k], dict)
                    and isinstance(v, dict)
            ):
                out[k] = AbstractTrainer._deep_update(out[k], v)  # type: ignore
            else:
                out[k] = copy.deepcopy(v)
        return out

    @staticmethod
    def _clean_wandb_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Delete internal W&B keys from config dict.
        """
        return {
            k: v for k, v in cfg.items()
            if not k.startswith("_") and k not in {"wandb_version"}
        }

    # --- helper --------------------------------------------------------------

    @staticmethod
    def _normalize_flat_keys(flat: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ersetzt unsere Konvention 'doppelter Unterstrich' durch Punkt.
        z.B. {'optim__lr': 1e-4, 'trainer__epochs': 50} -> {'optim.lr': 1e-4, 'trainer.epochs': 50}
        """
        return {k.replace("__", "."): v for k, v in flat.items()}

    @staticmethod
    def _rewrite_sweep_parameter_keys_for_api(sweep_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Macht Sweep-Parameter-Keys API-kompatibel:
        - Punkte (.) werden zu Doppel-Unterstrich (__)
        - lässt andere Keys unverändert
        Gibt eine KOPIE von sweep_dict zurück.
        """
        sd = copy.deepcopy(sweep_dict)
        params = (sd.get("parameters") or {})
        rewritten = {}
        for k, v in params.items():
            safe_key = k.replace(".", "__")
            rewritten[safe_key] = v
        sd["parameters"] = rewritten
        return sd

    @staticmethod
    def _validate_no_illegal_sweep_keys(sweep_dict: Dict[str, Any]) -> None:
        """
        Optional: frühe, klare Fehlermeldung, falls jemand noch verbotene Zeichen nutzt.
        """
        import re
        allowed = re.compile(r"^[a-zA-Z0-9_]+$")
        bad = [k for k in (sweep_dict.get("parameters") or {}).keys() if not allowed.match(k.replace(".", "__"))]
        if bad:
            raise ValueError(
                f"Unzulässige Parameternamen in Sweep: {bad}. "
                f"Nutze Unterstriche und die Konvention '__' für Punkte."
            )

    # --- run_sweep ------------------------------------------------------------

    @classmethod
    def run_sweep(
            cls,
            base_config: "Config",
            sweep_config: Union[str, Dict[str, Any]],
            project: str,
            count: Optional[int] = None,
            run_name_prefix: str = "sweep",
            best_metric_name: str = "val/loss",
            maximize_metric: bool = False,
            **trainer_kwargs,
    ) -> str:
        """
        Startet einen W&B-Hyperparameter-Sweep.
        """
        if not _WANDB_AVAILABLE:
            raise RuntimeError("wandb is not installed/available. Install with `pip install wandb`.")

        # Sweep-Konfiguration laden
        if isinstance(sweep_config, str) and os.path.isfile(sweep_config):
            import yaml
            with open(sweep_config, "r") as f:
                sweep_dict = yaml.safe_load(f)
        elif isinstance(sweep_config, dict):
            sweep_dict = copy.deepcopy(sweep_config)
        else:
            raise ValueError("sweep_config hast to be a dict or a valid file path.")

        sweep_dict_api = cls._rewrite_sweep_parameter_keys_for_api(sweep_dict)

        # Sweep erstellen
        sweep_id = wandb.sweep(sweep=sweep_dict_api, project=project)

        def _agent():

            # === START: init W&B first ===
            run = wandb.init(project=project)  # Agent injiziert die Config automatisch
            # Get W&B run name
            name = run.name
            try:
                # Konkrete Werte (keine Suchräume)
                wb_cfg_raw = dict(wandb.config)  # <- jetzt erlaubt
                wb_cfg = cls._clean_wandb_cfg(wb_cfg_raw)
                wb_cfg = cls._normalize_flat_keys(wb_cfg)  # "__" -> "."
                wb_cfg_nested = cls._expand_dot_keys(wb_cfg)

                # In Base-Config mergen
                merged_dict = cls._deep_update(
                    base_config._to_dict() if hasattr(base_config, "_to_dict") else dict(base_config),
                    wb_cfg_nested
                )

                # Config-Objekt erzeugen
                merged_config = (
                    cls.Config.from_dict(merged_dict)
                    if hasattr(cls, "Config") and hasattr(cls.Config, "from_dict")
                    else cls._merge_configs_for_run(base_config, wb_cfg_nested, None)
                )

                run_name = f"{run_name_prefix}-{run.name}"
                trainer = cls(
                    merged_config,
                    project=project,
                    run_name=run_name,

                    best_metric_name=best_metric_name,
                    maximize_metric=maximize_metric,
                    workdir=join(trainer_kwargs.get("workdir", "./runs"), name),
                    use_wandb=trainer_kwargs.get("use_wandb", True),
                    # **trainer_kwargs,
                )
                trainer.fit()
            finally:
                run.finish()

        wandb.agent(
            sweep_id,
            function=_agent,
            project=project,
            count=count  # None
        )
        return sweep_id

    # --- train_best_from_sweep -----------------------------------------------

    @classmethod
    def train_best_from_sweep(
            cls,
            base_config: "Config",
            project: str,
            sweep_id: str,
            metric_name: str = "val/loss",
            maximize: bool = False,
            run_name: str = "best-from-sweep",
            **trainer_kwargs,
    ) -> Dict[str, Any]:
        """
        Trainiert erneut mit der besten Run-Konfiguration eines Sweeps.
        """
        if not _WANDB_AVAILABLE:
            raise RuntimeError("wandb ist nicht installiert/verfügbar. Installiere mit `pip install wandb`.")

        api = wandb.Api()
        sweep = api.sweep(f"{project}/{sweep_id}") if "/" in sweep_id else api.sweep(f"{project}/{sweep_id}")

        runs = sweep.runs
        if len(runs) == 0:
            raise RuntimeError("Keine Runs im Sweep gefunden.")

        def get_metric(run):
            s = run.summary
            return s.get(metric_name, None)

        scored = [(get_metric(r), r) for r in runs if get_metric(r) is not None]
        if not scored:
            raise RuntimeError(f"Keine Runs mit Summary-Metrik '{metric_name}' gefunden.")

        best = max(scored, key=lambda x: x[0]) if maximize else min(scored, key=lambda x: x[0])
        best_run = best[1]

        # Extract Run Config
        best_cfg_raw = {k: v for k, v in dict(best_run.config).items() if not k.startswith("_")}
        best_cfg_nested = cls._expand_dot_keys(cls._clean_wandb_cfg(best_cfg_raw))

        merged_dict = cls._deep_update(base_config.to_dict(), best_cfg_nested) if hasattr(base_config,
                                                                                          "to_dict") else cls._deep_update(
            dict(base_config), best_cfg_nested)
        merged_config = cls.Config.from_dict(merged_dict) if hasattr(cls, "Config") and hasattr(cls.Config,
                                                                                                "from_dict") else cls._merge_configs_for_run(
            base_config, best_cfg_nested, None)

        trainer = cls(
            merged_config,
            project=project,
            run_name=run_name,
            best_metric_name=metric_name,
            maximize_metric=maximize,
            **trainer_kwargs,
        )
        return trainer.fit()
