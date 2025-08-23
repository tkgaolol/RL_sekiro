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
    
    # print(f"[INFO] Action space size: {env.get_action_space_size()} (5 directions × 5 actions)")
    print(f"[INFO] Action space size: {env.get_action_space_size()} (1 direction + 5 actions)")
    print(f"[INFO] State shape: {env.get_state_shape()}")
    # print(f"[INFO] Now testing combined direction + action movements!")
    # print(f"[INFO] Actions 0-4: Base actions only")
    # print(f"[INFO] Actions 5-9: Forward + base actions") 
    # print(f"[INFO] Actions 10-14: Back + base actions")
    # print(f"[INFO] Actions 15-19: Left + base actions")
    # print(f"[INFO] Actions 20-24: Right + base actions")
    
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
                    # Get action description for better understanding
                    action_desc = env.action_manager.get_action_description(action)
                    print(f"[INFO] Step {step_count}: action={action} ({action_desc}), reward={reward:.2f}")
                    print(f"       Self blood: {info['self_blood']}, Boss blood: {info['boss_blood']}")
                    print(f"       Self rigidity: {info['self_rigidity']}, Boss rigidity: {info['boss_rigidity']}")
                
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
    # print(f"       Available directions: {action_manager.get_directions()}")
    print(f"       Available base actions: {action_manager.get_base_actions()}")
    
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
            state = obs_manager.grab_screen(WINDOW_SIZE)

            # state_bgr = cv2.cvtColor(state, cv2.COLOR_BGRA2BGR)  # Convert from BGRA to BGR (remove alpha channel)
            # state_resized = cv2.resize(state_bgr, (TRAIN_WIDTH, TRAIN_HEIGHT))
            
            # # Reshape and transpose for PyTorch (C, H, W) format
            # screen_processed = np.array(screen_resized).reshape(-1, self.height, self.width, 3)[0]
            # screen_processed = np.transpose(screen_processed, (2, 0, 1))  # Convert from (H, W, C) to (C, H, W)

            blood_window_gray = obs_manager.get_blood_window()
            self_blood, boss_blood = obs_manager.get_blood_counts()
            rigidity_window_gray = obs_manager.get_rigidity_window()
            # self_rigidity, boss_rigidity = obs_manager.get_rigidity_counts()
            boss_rigidity = obs_manager.get_rigidity_counts()
            
            # Display the blood window
            cv2.imshow('Screen', state)
            # cv2.imshow('Screen BGR', state_bgr)
            # cv2.imshow('Screen Resized', state_resized)
            # cv2.imshow('Blood Detection Test', blood_window_gray)
            # cv2.imshow('Rigidity Detection Test', rigidity_window_gray)
            
            # Print blood counts
            # print(f"[INFO] Self blood: {self_blood}, Boss blood: {boss_blood}, Self rigidity: {self_rigidity}, Boss rigidity: {boss_rigidity}")
            print(f"[INFO] Self blood: {self_blood}, Boss blood: {boss_blood}, Boss rigidity: {boss_rigidity}")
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

def test_combined_actions():
    """Test the new combined action system (direction + action)"""
    print("\n[INFO] Testing Combined Action System")
    print("=====================================")
    
    # Test action manager
    from src.env.actions import ActionManager
    action_manager = ActionManager()
    
    print(f"[INFO] Action space size: {action_manager.get_action_space_size()}")
    print(f"[INFO] Available directions: {action_manager.get_directions()}")
    print(f"[INFO] Available base actions: {action_manager.get_base_actions()}")
    
    print("\n[INFO] All 25 Action Combinations:")
    print("-" * 60)
    
    # Display all possible actions with their indices
    for i in range(action_manager.get_action_space_size()):
        action_name = action_manager.get_action_names()[i]
        description = action_manager.get_action_description(i)
        direction_idx, action_idx = action_manager._decode_action(i)
        direction = action_manager.get_directions()[direction_idx]
        base_action = action_manager.get_base_actions()[action_idx]
        
        print(f"Action {i:2d}: {action_name:15s} | {description:25s} | Dir: {direction:7s}, Act: {base_action}")
    
    print("\n[INFO] Action Decoding Examples:")
    print("-" * 40)
    
    # Test some specific interesting actions
    interesting_actions = [0, 1, 5, 6, 11, 16, 18, 20, 24]
    
    for action in interesting_actions:
        direction_idx, action_idx = action_manager._decode_action(action)
        direction = action_manager.get_directions()[direction_idx]
        base_action = action_manager.get_base_actions()[action_idx]
        description = action_manager.get_action_description(action)
        
        print(f"Action {action:2d}: Direction={direction:8s} + Action={base_action:8s} -> {description}")
    
    print("\n[INFO] Interactive Action Testing")
    print("-" * 35)
    print("Enter action numbers (0-24) to test, or 'q' to quit:")
    print("Examples to try:")
    print("  0  = Do nothing")
    print("  6  = Move forward + attack") 
    print("  11 = Move back + attack")
    print("  18 = Move left + jump")
    print("  24 = Move right + dodge")
    
    while True:
        try:
            user_input = input("\nEnter action number (0-24) or 'q' to quit: ").strip()
            
            if user_input.lower() == 'q':
                break
                
            action = int(user_input)
            
            if not action_manager.is_valid_action(action):
                print(f"[ERROR] Invalid action: {action}. Must be 0-24")
                continue
            
            # Show action details
            description = action_manager.get_action_description(action)
            direction_idx, action_idx = action_manager._decode_action(action)
            direction = action_manager.get_directions()[direction_idx]
            base_action = action_manager.get_base_actions()[action_idx]
            
            print(f"[INFO] Action {action}: {description}")
            print(f"       Breakdown: Direction={direction}, Base Action={base_action}")
            
            # Ask if user wants to execute (for demonstration only)
            execute = input("       Execute this action? (y/n): ").strip().lower()
            
            if execute == 'y':
                print(f"       [DEMO] Executing: {description}")
                print(f"       [DEMO] This would call:")
                if direction != 'nothing':
                    print(f"         - directkeys.go_{direction}()")
                if base_action != 'nothing':
                    print(f"         - directkeys.{base_action}()")
                
                # NOTE: We don't actually execute the action here to avoid 
                # interfering with the game during testing
                print("       [DEMO] Action execution simulated (not actually performed)")
            
        except ValueError:
            print("[ERROR] Please enter a valid number (0-24) or 'q'")
        except KeyboardInterrupt:
            print("\n[INFO] Interactive testing interrupted")
            break
    
    print("\n[INFO] Combined action testing completed!")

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
    # choice = input("Test (1) Full environment or (2) Individual components or (3) Blood and Rigidity location or (4) Combined Actions? Enter 1, 2, 3, or 4: ")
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
    # elif choice == "4":
    #     test_combined_actions()
    else:
        print("Invalid choice. Testing individual components by default.")
        test_individual_components() 