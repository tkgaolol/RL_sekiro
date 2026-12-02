"""PPO training entry point."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import config
from src.algorithm.ppo.ppo import PPO, REWARD_SCALE, BUFFER_SIZE
from src.algorithm.training_runner import main as run_training, scene_lost


def main():
    return run_training(PPO, name='Fusion PPO',
                        model_root=config.PPO_MODEL_PATH,
                        log_root=config.PPO_LOG_PATH,
                        reward_scale=REWARD_SCALE,
                        model_subdir='fusion',
                        default_rollout_steps=BUFFER_SIZE)


if __name__ == '__main__':
    raise SystemExit(main())
