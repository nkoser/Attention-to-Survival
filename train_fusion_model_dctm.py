from config import Config
from trainer_fusion_model_dctm import TrainerFusionModelDCTM


if __name__ == "__main__":
    trainer = TrainerFusionModelDCTM(
        config=Config.from_yaml("config/base_config.yaml"),
        project="hip-fracture-risk",
        run_name="atsf",
        use_wandb=False,
        workdir="runs/atsf",
    )
    trainer.fit()
