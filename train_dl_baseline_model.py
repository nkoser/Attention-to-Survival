from config import Config
from trainer_dl_baseline_model import TrainerDLBaselineModel


if __name__ == "__main__":
    trainer = TrainerDLBaselineModel(
        config=Config.from_yaml("config/base_config.yaml"),
        project="hip-fracture-risk",
        run_name="dl-baseline",
        use_wandb=False,
        workdir="runs/dl_baseline",
    )
    trainer.fit()
