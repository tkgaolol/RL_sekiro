"""
PPO Sekiro Training Script
Focuses on PPO training logic, uses SekiroEnv for all environment interaction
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
from ppo import PPO, BUFFER_SIZE
import src.env.directkeys as directkeys


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='PPO Sekiro Training')
    parser.add_argument('--model', type=str, default=None,
                        help='Specific model file to load')
    parser.add_argument('--latest', action='store_true',
                        help='Use the latest available model (overrides --model argument)')
    parser.add_argument('--episodes', type=int, default=EPISODES,
                        help=f'Number of episodes to train (default: {EPISODES})')
    parser.add_argument('--list-models', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--model-path', type=str, default=PPO_MODEL_PATH,
                        help=f'Base path for model storage (default: {PPO_MODEL_PATH})')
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
        # Initialize PPO agent with use_latest=True
        agent = PPO(WIDTH, HEIGHT, ACTION_SIZE, model_path, PPO_LOG_PATH, None, use_latest=True)
    elif args.model:
        print(f"[INFO] Will use specific model: {args.model}")
        # Initialize PPO agent with specific model
        agent = PPO(WIDTH, HEIGHT, ACTION_SIZE, model_path, PPO_LOG_PATH, args.model, use_latest=False)
    else:
        print("[INFO] Will start training with a new model")
        # Initialize PPO agent with default behavior (new model)
        agent = PPO(WIDTH, HEIGHT, ACTION_SIZE, model_path, PPO_LOG_PATH, None, use_latest=False)
    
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
    step_count = 0  # Global step counter for buffer management
    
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
                
                # Choose action using PPO agent (stochastic policy)
                action, log_prob, value = agent.choose_action(state)
                
                # Take step in environment
                next_state, reward, done, info = env.step(action)
                
                # Store experience in PPO buffer
                agent.store_experience(state, action, reward, value, log_prob, done)
                
                # Update counters
                step_count += 1
                episode_steps += 1
                episode_reward += reward
                
                # PPO Update: Perform update when buffer is full
                if step_count % BUFFER_SIZE == 0:
                    print(f"[INFO] Updating PPO networks at step {step_count}")

                    directkeys.press_esc()
                    directkeys.pause()
                    
                    # Get final value for advantage computation
                    if not done:
                        _, _, last_value = agent.choose_action(next_state)
                    else:
                        last_value = 0
                    
                    # Finish the trajectory and update
                    agent.finish_episode(last_value)
                    agent.update()


                
                # Update state
                state = next_state
                
                # Handle emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered - saving model and pausing")
                    # Finish current trajectory and update before saving
                    if step_count % BUFFER_SIZE != 0:
                        _, _, last_value = agent.choose_action(next_state)
                        agent.finish_episode(last_value)
                        agent.update()
                    agent.save_model(episode)
                    env.game_controller.set_paused(True)
                
                # Check if episode is done
                if done:
                    # If episode ends but buffer not full, we still need to finish the trajectory
                    if step_count % BUFFER_SIZE != 0:
                        agent.finish_episode(0)  # Episode ended, so value is 0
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
        # Finish current trajectory and save model before exiting
        if step_count % BUFFER_SIZE != 0:
            agent.finish_episode(0)
        agent.save_model(episode)
    
    finally:
        # Clean up
        env.close()
        agent.close_writer()
        print("[INFO] Training finished")


if __name__ == '__main__':
    main() 