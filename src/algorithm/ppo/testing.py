"""
PPO Sekiro Testing Script
For evaluating trained PPO models in the Sekiro environment
"""

import sys
import os
import argparse

# Add project root to Python path to enable absolute imports from 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env import SekiroEnv
from src.config import *
from src import config
from src.algorithm.ppo.ppo import PPO
from src.env.fusion_observation import FusionObservationManager


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='PPO Sekiro Testing')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the model file to test')
    parser.add_argument('--episodes', type=int, default=5,
                        help='Number of episodes to test (default: 5)')
    parser.add_argument('--encoder', choices=['resnet', 'cnn'], default='resnet')
    parser.add_argument('--render', action='store_true',
                        help='Enable visual rendering during testing')
    return parser.parse_args()


def main():
    """Main testing loop"""
    args = parse_args()
    
    # Set testing mode parameters
    set_testing_mode()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        return
    
    # Initialize PPO agent with specific model (disable training)
    agent = PPO(config.WIDTH, config.HEIGHT, ACTION_SIZE, PPO_MODEL_PATH, PPO_LOG_PATH, args.model, use_latest=False, image_encoder=args.encoder)
    
    # Initialize environment
    observer = FusionObservationManager(device='0' if agent.device.type == 'cuda' else 'cpu')
    observer.warmup()
    env = SekiroEnv(observation_manager=observer)
    
    print(f"[INFO] Testing model: {args.model}")
    print(f"[INFO] Number of test episodes: {args.episodes}")
    print("[INFO] Press 'T' to start testing")
    env.handle_pause()
    
    # Testing metrics
    total_rewards = []
    total_steps = []
    wins = 0
    deaths = 0
    
    try:
        for episode in range(args.episodes):
            print(f"\n[INFO] Starting Test Episode {episode + 1}/{args.episodes}")
            
            # Reset environment and get initial state
            state = env.reset()
            
            episode_reward = 0
            episode_steps = 0
            
            # Episode loop
            while True:
                # Handle pause functionality
                if env.handle_pause():
                    continue
                
                # Choose action using deterministic policy (no exploration)
                action = agent.action(state)
                
                # Take step in environment
                next_state, reward, done, info = env.step(action)
                
                # Update episode metrics
                state = next_state
                episode_reward += reward
                episode_steps += 1
                
                # Handle emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered during testing")
                    env.game_controller.set_paused(True)
                
                # Check if episode is done
                if done:
                    # Determine episode outcome
                    if info["self_blood"] <= MIN_SELF_BLOOD_ALIVE:
                        deaths += 1
                        outcome = "DEATH"
                    elif info["boss_blood"] <= 0:
                        wins += 1
                        outcome = "WIN"
                    else:
                        outcome = "TIMEOUT"
                    
                    break
            
            # Episode finished
            total_rewards.append(episode_reward)
            total_steps.append(episode_steps)
            
            print(f'[INFO] Test Episode {episode + 1} finished ({outcome}):')
            print(f'  Steps: {episode_steps}')
            print(f'  Total Reward: {episode_reward}')
            print(f'  Average Reward: {episode_reward/episode_steps if episode_steps > 0 else 0:.4f}')
            print(f'  Final Self Blood: {info["self_blood"]}')
            print(f'  Final Boss Blood: {info["boss_blood"]}')
    
    except KeyboardInterrupt:
        print("\n[WARNING] Testing interrupted by user")
    
    finally:
        # Print final statistics
        if total_rewards:
            print(f"\n[INFO] Testing completed:")
            print(f"  Episodes: {len(total_rewards)}")
            print(f"  Wins: {wins}")
            print(f"  Deaths: {deaths}")
            print(f"  Win Rate: {wins/len(total_rewards)*100:.1f}%")
            print(f"  Average Reward: {sum(total_rewards)/len(total_rewards):.2f}")
            print(f"  Average Steps: {sum(total_steps)/len(total_steps):.1f}")
            print(f"  Best Episode Reward: {max(total_rewards)}")
            print(f"  Worst Episode Reward: {min(total_rewards)}")
        
        # Clean up
        env.close()
        agent.close_writer()
        print("[INFO] Testing finished")


if __name__ == '__main__':
    main() 