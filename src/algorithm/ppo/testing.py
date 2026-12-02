"""PPO evaluation entry point."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import config
from src.algorithm.ppo.ppo import PPO
from src.algorithm.evaluation_runner import main as run_evaluation


def main():
    return run_evaluation(PPO, name='PPO',
                          model_root=config.PPO_MODEL_PATH,
                          log_root=config.PPO_LOG_PATH,
                          sample_actions_supported=True,
                          agent_kwargs={'validate_training_spec': False})


if __name__ == '__main__':
    main()
