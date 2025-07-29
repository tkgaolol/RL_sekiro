"""
Example script demonstrating how to use the new SekiroEnv interface
This shows the clean separation between environment and training logic
"""

import sys
import os
import time

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env import SekiroEnv
from src.config import *
import random
from src.env.game_control import GameController

def test_environment():
    """Test the environment interface with random actions"""
    print("[INFO] Testing SekiroEnv interface")
    
    # Create environment
    env = SekiroEnv()
    
    print(f"[INFO] Action space size: {env.get_action_space_size()}")
    print(f"[INFO] State shape: {env.get_state_shape()}")
    
    # Wait for user to unpause
    print("[INFO] Press 'T' to start environment test")
    env.handle_pause()
    
    try:
        for episode in range(3):  # Run 3 test episodes
            print(f"\n[INFO] Starting test episode {episode + 1}")
            
            # Reset environment
            state = env.reset()
            print(f"[INFO] Initial state shape: {state.shape}")
            
            step_count = 0
            total_reward = 0
            
            # Run episode with random actions
            while step_count < 100:  # Limit steps for testing
                # Handle pause
                if env.handle_pause():
                    continue
                
                # Take random action
                action = random.randint(0, env.get_action_space_size() - 1)
                
                # Step environment
                next_state, reward, done, info = env.step(action)
                
                # Print step information
                if step_count % 10 == 0:
                    print(f"[INFO] Step {step_count}: action={action}, reward={reward:.2f}")
                    print(f"       Self blood: {info['self_blood']}, Boss blood: {info['boss_blood']}")
                
                state = next_state
                total_reward += reward
                step_count += 1
                
                # Check for emergency break
                if info['emergency_break']:
                    print("[WARNING] Emergency break triggered!")
                    env.game_controller.set_paused(True)
                    break
                
                # End episode if done
                if done:
                    print(f"[INFO] Episode ended at step {step_count}")
                    break
                
                # Small delay to make it observable
                time.sleep(0.1)
            
            print(f"[INFO] Episode {episode + 1} finished:")
            print(f"       Total steps: {step_count}")
            print(f"       Total reward: {total_reward:.2f}")
            print(f"       Average reward: {total_reward/step_count if step_count > 0 else 0:.4f}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Test interrupted by user")
    
    finally:
        env.close()
        print("[INFO] Environment test completed")


def test_individual_components():
    """Test individual environment components"""
    print("\n[INFO] Testing individual components")
    
    # Test observation manager
    from src.env.observation import ObservationManager
    obs_manager = ObservationManager()
    
    print(f"[INFO] Testing ObservationManager...")
    try:
        state = obs_manager.get_screen_state()
        self_blood, boss_blood = obs_manager.get_blood_counts()
        self_rigidity, boss_rigidity = obs_manager.get_rigidity_counts()
        print(f"       Screen state shape: {state.shape}")
        print(f"       Self blood: {self_blood}, Boss blood: {boss_blood}")
        print(f"       Self rigidity: {self_rigidity}, Boss rigidity: {boss_rigidity}")
    except Exception as e:
        print(f"       Error: {e}")
    
    # Test action manager
    from src.env.actions import ActionManager
    action_manager = ActionManager()
    
    print(f"[INFO] Testing ActionManager...")
    print(f"       Action space size: {action_manager.get_action_space_size()}")
    print(f"       Action names: {action_manager.get_action_names()}")
    
    # Test reward manager
    from src.env.rewards import RewardManager
    reward_manager = RewardManager()
    
    print(f"[INFO] Testing RewardManager...")
    reward, done, emergency = reward_manager.calculate_reward(100, 95, 50, 45)
    print(f"       Sample reward calculation: reward={reward}, done={done}, emergency={emergency}")

def test_blood_and_rigidity_location():
    """Test blood and rigidity location detection"""
    print("\n[INFO] Testing blood and rigidity location detection")
    
    # Test observation manager
    from src.env.observation import ObservationManager
    obs_manager = ObservationManager()
    
    print("[INFO] Testing blood detection functionality...")
    print("[INFO] Press 'q' to quit the test")
    
    # Import required modules
    import cv2
    import time
    
    # Wait for user to prepare
    wait_time = 5
    print(f"[INFO] Starting in {wait_time} seconds...")
    for i in range(wait_time, 0, -1):
        print(f"[INFO] {i}...")
        time.sleep(1)
    
    print("[INFO] Starting blood detection test...")
    last_time = time.time()
    
    try:
        while True:
            # Get blood window and counts
            blood_window_gray = obs_manager.get_blood_window()
            self_blood, boss_blood = obs_manager.get_blood_counts()
            rigidity_window_gray = obs_manager.get_rigidity_window()
            self_rigidity, boss_rigidity = obs_manager.get_rigidity_counts()
            
            # Display the blood window
            cv2.imshow('Blood Detection Test', blood_window_gray)
            cv2.imshow('Rigidity Detection Test', rigidity_window_gray)
            
            # Print blood counts
            print(f"[INFO] Self blood: {self_blood}, Boss blood: {boss_blood}, Self rigidity: {self_rigidity}, Boss rigidity: {boss_rigidity}")
            print(f"[INFO] Loop took {time.time() - last_time:.3f} seconds")
            last_time = time.time()
            
            # Check for quit command
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n[INFO] Test interrupted by user")
    
    finally:
        cv2.destroyAllWindows()
        print("[INFO] Blood location test completed")

def test_complete_lock_checking(controller):
    """Test the complete lock checking functionality"""
    print("[INFO] Testing complete lock checking functionality...")
    
    # Wait for user to prepare
    print("[INFO] Please position the game window and ensure it's visible")
    print("[INFO] The test will start in 5 seconds...")
    for i in range(5, 0, -1):
        print(f"[INFO] {i}...")
        time.sleep(1)
    
    print("[INFO] Starting lock checking test...")
    print("[INFO] This will attempt to find a white spot and move the screen if needed")
    
    try:
        # Test the lock checking function
        success = controller.move_screen_left_and_lock(max_attempts=50)
        
        if success:
            print("[SUCCESS] Lock checking completed successfully!")
        else:
            print("[WARNING] Lock checking failed - no white spot found")
            
    except Exception as e:
        print(f"[ERROR] Lock checking test failed: {e}")

if __name__ == "__main__":
    print("SekiroEnv Test Script")
    print("====================")
    
    # choice = input("Test (1) Full environment or (2) Individual components or (3) Blood and Rigidity location or (4) Lock checking? Enter 1, 2, 3, or 4: ")
    choice = input("Test (1) Full environment or (2) Individual components or (3) Blood and Rigidity location? Enter 1, 2, or 3: ")
    
    if choice == "1":
        test_environment()
    elif choice == "2":
        test_individual_components()
    elif choice == "3":
        test_blood_and_rigidity_location()
    # elif choice == "4":
    #     controller = GameController()
    #     test_complete_lock_checking(controller)

    else:
        print("Invalid choice. Testing individual components by default.")
        test_individual_components() 