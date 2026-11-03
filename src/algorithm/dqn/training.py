"""
Clean DQN Sekiro Training Script
Focuses purely on training logic, uses SekiroEnv for all environment interaction
"""

import sys
import os
import time
import argparse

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
    parser = argparse.ArgumentParser(description='DQN Sekiro Training')
    parser.add_argument('--model', type=str, default=None,
                        help='Specific model file to load')
    parser.add_argument('--latest', action='store_true',
                        help='Use the latest available model (overrides --model argument)')
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help=f'Number of episodes to train (default: {EPISODES})')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--model-path', type=str, default=DQN_MODEL_PATH,
                        help=f'Base path for model storage (default: {DQN_MODEL_PATH})')
    return parser.parse_args()


def main():
    """Main training loop"""
    args = parse_args()
    
    # Set training mode parameters
    set_training_mode()
    
    # Update global variables from args
    episodes = args.episodes
    model_path = args.model_path
    
    # Determine model loading behavior
    if args.latest:
        if args.model:
            print("[INFO] --latest flag specified, ignoring --model argument and using latest model")
        print("[INFO] Will use latest available model")
        # Initialize DQN agent with use_latest=True
        agent = DQN(config.WIDTH, config.HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, None, use_latest=True)
    elif args.model:
        print(f"[INFO] Will use specific model: {args.model}")
        # Initialize DQN agent with specific model
        agent = DQN(config.WIDTH, config.HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, args.model, use_latest=False)
    else:
        print("[INFO] Will start training with a new model")
        # Initialize DQN agent with default behavior (new model)
        agent = DQN(config.WIDTH, config.HEIGHT, ACTION_SIZE, model_path, DQN_LOG_PATH, None, use_latest=False)
    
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
    
    # Initialize environment
    env = SekiroEnv()
    
    # Wait for user to unpause
    print("[INFO] Press 'T' to start training")
    env.handle_pause()
    
    # Training loop
    num_step = 0  # Global step counter for logging
    
    try:
        for episode in range(episodes):
            print(f"\n[INFO] Starting Episode {episode + 1}/{episodes}")
            
            # Reset environment and get initial state
            state = env.reset()
            
            episode_reward = 0
            episode_steps = 0
            
            # Episode loop
            while True:
                # Handle pause functionality
                if env.handle_pause():
                    continue
                
                # Choose action using DQN agent
                action = agent.Choose_Action(state)
                
                # Take step in environment
                next_state, reward, done, info = env.step(action)
                
                # Store experience in replay buffer
                agent.Store_Data(state, action, reward, next_state, done)
                
                # Train the network if we have enough samples
                if len(agent.replay_buffer) > BATCH_SIZE:
                    num_step += 1
                    agent.Train_Network(BATCH_SIZE, num_step, reward)
                
                # Update target network periodically
                if episode_steps % UPDATE_STEP == 0:
                    agent.Update_Target_Network()
                
                # Update state and episode metrics
                state = next_state
                episode_reward += reward
                episode_steps += 1
                
                # Handle emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered - saving model and pausing")
                    agent.save_model(episode)
                    env.game_controller.set_paused(True)
                
                # Check if episode is done
                if done:
                    break
            
            # Episode finished
            print(f'[INFO] Episode {episode + 1} finished:')
            print(f'  Steps: {episode_steps}')
            print(f'  Total Reward: {episode_reward}')
            print(f'  Average Reward: {episode_reward/episode_steps if episode_steps > 0 else 0:.4f}')
            print(f'  Final Self Blood: {info["self_blood"]}')
            print(f'  Final Boss Blood: {info["boss_blood"]}')
            
            # Log episode metrics to TensorBoard
            average_reward = episode_reward / episode_steps if episode_steps > 0 else 0
            agent.log_episode_metrics(episode, episode_reward, episode_steps, average_reward)
            
            # Save model periodically
            if episode % 10 == 0:
                agent.save_model(episode)
                print(f"[INFO] Model saved at episode {episode}")
    
    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user")
        # Save model before exiting
        agent.save_model(episode)
    
    finally:
        # Clean up
        env.close()
        agent.close_writer()
        print("[INFO] Training finished")


if __name__ == '__main__':
    main() 