import os
from os.path import join

from Evaluator_DCTMs import EvaluatorFusionModelDCTM
from config import Config


if __name__ == "__main__":
    evaluator = EvaluatorFusionModelDCTM(base_config=Config.from_yaml("config/evaluation_config.yaml"))
    df = evaluator.run()
    save_path = join("results")
    os.makedirs(save_path, exist_ok=True)
    df.to_csv(join(save_path, "predictions.csv"), index=False)
