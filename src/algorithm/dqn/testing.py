import sys
import os
import argparse
import time
import numpy as np

# Add project root to Python path to enable absolute imports from 'src'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env import SekiroEnv
from src.config import *
from src import config
from dqn import DQN

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='DQN Sekiro Testing/Evaluation')
    parser.add_argument('--model', type=str, default=None,
                        help='Specific model file to load')
    parser.add_argument('--latest', action='store_true',
                        help='Use the latest available model (overrides --model argument)')
    parser.add_argument('--episodes', type=int, default=10,
                        help='Number of episodes to test (default: 10)')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--model-path', type=str, default=DQN_MODEL_PATH,
                        help=f'Base path for model storage (default: {DQN_MODEL_PATH})')
    parser.add_argument('--no-exploration', action='store_true',
                        help='Set epsilon to 0 for pure exploitation (default: False)')
    parser.add_argument('--render', action='store_true', default=True,
                        help='Render the game during testing (default: True)')
    return parser.parse_args()


def main():
    """Main testing/evaluation loop"""
    args = parse_args()
    
    # Set testing mode parameters
    set_testing_mode()
    
    # Update global variables from args
    episodes = args.episodes
    model_path = args.model_path
    
    # For testing, we MUST have a model to load
    if not args.latest and not args.model:
        print("[ERROR] Testing requires a pre-trained model!")
        print("Please specify either --latest or --model <model_name>")
        return
    
    # Determine model loading behavior
    if args.latest:
        if args.model:
            print("[INFO] --latest flag specified, ignoring --model argument and using latest model")
        print("[INFO] Loading latest available model for testing")
        # Initialize DQN agent with use_latest=True
        agent = DQN(config.WIDTH, config.HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, None, use_latest=True)
    else:
        print(f"[INFO] Loading specific model: {args.model}")
        # Initialize DQN agent with specific model
        agent = DQN(config.WIDTH, config.HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, args.model, use_latest=False)
    
    # List models if requested
    if args.list_models:
        print("\n[INFO] Available models:")
        models = agent.list_available_models()
        if models:
            for i, model in enumerate(models):
                print(f"  {i+1}. Episode {model['episode']:04d} - Session {model['session']}")
                print(f"      Path: {model['path']}")
        else:
            print("  No models found.")
        return
    
    # Set epsilon for testing behavior
    if args.no_exploration:
        print("[INFO] Setting epsilon to 0 for pure exploitation")
        agent.epsilon = 0.0
    else:
        print(f"[INFO] Using current epsilon value: {agent.epsilon}")
    
    # Initialize environment
    env = SekiroEnv()
    
    # Wait for user to start testing
    print(f"[INFO] Starting evaluation with {episodes} episodes")
    print("[INFO] Press 'T' to start testing")
    env.handle_pause()
    
    # Evaluation metrics
    total_rewards = []
    total_steps = []
    wins = 0
    losses = 0
    
    try:
        for episode in range(episodes):
            print(f"\n[INFO] Starting Test Episode {episode + 1}/{episodes}")
            
            # Reset environment and get initial state
            state = env.reset()
            
            episode_reward = 0
            episode_steps = 0
            
            # Episode loop - NO TRAINING, only evaluation
            while True:
                # Handle pause functionality
                if env.handle_pause():
                    continue
                
                # Choose action using DQN agent (no exploration if no_exploration is True)
                action = (agent.action(state) if args.no_exploration else
                          (np.random.randint(agent.action_dim) if np.random.random() < agent.epsilon
                           else agent.action(state)))
                
                # Take step in environment
                next_state, reward, done, info = env.step(action)
                
                # NO TRAINING: Don't store experience or train network
                # Just update state and episode metrics
                state = next_state
                episode_reward += reward
                episode_steps += 1
                
                # Handle emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered - pausing")
                    env.game_controller.set_paused(True)
                
                # Check if episode is done
                if done:
                    break
            
            # Episode finished - collect evaluation metrics
            total_rewards.append(episode_reward)
            total_steps.append(episode_steps)
            
            # Determine win/loss (you may need to adjust this logic based on your reward system)
            if info.get('terminal_reason') == 'boss_defeated':  # Boss defeated
                wins += 1
                result = "WIN"
            else:
                losses += 1
                result = "LOSS"
            
            print(f'[INFO] Test Episode {episode + 1} finished ({result}):')
            print(f'  Steps: {episode_steps}')
            print(f'  Total Reward: {episode_reward:.2f}')
            print(f'  Average Reward: {episode_reward/episode_steps if episode_steps > 0 else 0:.4f}')
            print(f'  Final Self Blood: {info.get("self_blood", "N/A")}')
            print(f'  Final Boss Blood: {info.get("boss_blood", "N/A")}')
        
        # Print evaluation summary
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"Total Episodes: {episodes}")
        print(f"Wins: {wins} ({wins/episodes*100:.1f}%)")
        print(f"Losses: {losses} ({losses/episodes*100:.1f}%)")
        print(f"Average Reward: {sum(total_rewards)/len(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
        print(f"Average Steps: {sum(total_steps)/len(total_steps):.1f} ± {np.std(total_steps):.1f}")
        print(f"Best Episode Reward: {max(total_rewards):.2f}")
        print(f"Worst Episode Reward: {min(total_rewards):.2f}")
        print(f"Agent Epsilon: {agent.epsilon:.4f}")
        print("="*60)
    
    except KeyboardInterrupt:
        print("\n[WARNING] Testing interrupted by user")
        
        # Print partial results if any episodes were completed
        if total_rewards:
            completed_episodes = len(total_rewards)
            print(f"\n[INFO] Partial results ({completed_episodes} episodes completed):")
            print(f"Wins: {wins} ({wins/completed_episodes*100:.1f}%)")
            print(f"Average Reward: {sum(total_rewards)/len(total_rewards):.2f}")
            print(f"Average Steps: {sum(total_steps)/len(total_steps):.1f}")
    
    finally:
        # Clean up
        env.close()
        print("[INFO] Testing finished")


if __name__ == '__main__':
    main() 