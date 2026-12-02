"""Evaluate DQN with the shared combat inputs and battle loop."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import config
from src.algorithm.dqn.dqn import DQN
from src.algorithm.evaluation_runner import main as run_evaluation


def main():
    return run_evaluation(DQN, name='DQN',
                          model_root=config.DQN_MODEL_PATH,
                          log_root=config.DQN_LOG_PATH)


if __name__ == '__main__':
    main()
