"""Train DQN with the shared combat runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import config
from src.algorithm.dqn.dqn import DQN, REWARD_SCALE, MEMORY_BATCH_SIZE
from src.algorithm.training_runner import main as run_training


def main():
    return run_training(DQN, name='DQN',
                        model_root=config.DQN_MODEL_PATH,
                        log_root=config.DQN_LOG_PATH,
                        reward_scale=REWARD_SCALE,
                        default_memory_batch_size=MEMORY_BATCH_SIZE)


if __name__ == '__main__':
    raise SystemExit(main())
