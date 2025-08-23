"""
Core environment class for Sekiro DQN training
Implements a standard RL environment interface similar to OpenAI Gym
"""

import time
from .observation import ObservationManager
from .actions import ActionManager  
from .rewards import RewardManager
from .game_control import GameController
from src.config import *


class SekiroEnv:
    """
    Sekiro Environment for DQN training
    Provides a standard RL interface: reset(), step(), etc.
    """
    
    def __init__(self):
        # Initialize managers
        self.observation_manager = ObservationManager()
        self.action_manager = ActionManager()
        self.reward_manager = RewardManager()
        self.game_controller = GameController()
        
        # Environment state
        self.current_state = None
        self.self_blood = 0
        self.boss_blood = 0
        # self.self_rigidity = 0
        self.boss_rigidity = 0
        self.step_count = 0
        self.total_reward = 0
        
    def reset(self):
        """
        Reset the environment to start a new episode
        Returns: Initial state observation
        """
        print("[INFO] Resetting environment")
        
        # Reset managers
        self.reward_manager.reset()
        self.step_count = 0
        self.total_reward = 0
        
        # Restart game
        self.game_controller.restart_game()
        
        # Wait a moment for game to stabilize
        time.sleep(1)
        
        # Get initial state
        self.current_state = self.observation_manager.get_screen_state()
        self.self_blood, self.boss_blood = self.observation_manager.get_blood_counts()
        # self.self_rigidity, self.boss_rigidity = self.observation_manager.get_rigidity_counts()
        self.boss_rigidity = self.observation_manager.get_rigidity_counts()
        
        return self.current_state
    
    def _get_action_wait_time(self, action):
        """Get expected wait time based on action type"""
        # direction_index, action_index = self.action_manager._decode_action(action)
        
        # base_action = self.action_manager.actions[action_index]

        base_action = self.action_manager.actions[action]
        
        # Different actions have different typical response times
        action_timings = {
            'attack': 0.5,
            'defense': 0.2,
            'dodge': 0.6,
            'jump': 0.4,
            'nothing': 0.1,
            'forward': 0.2
        }
        
        return action_timings.get(base_action, 0.2)
    
    def step(self, action):
        """
        Execute one step in the environment
        
        Args:
            action (int): Action to execute
            
        Returns:
            Tuple of (next_state, reward, done, info)
        """
        # Execute action
        self.action_manager.execute_action(action)

        base_wait = self._get_action_wait_time(action)
        time.sleep(base_wait)

        # Get next state
        next_state = self.observation_manager.get_screen_state()
        next_self_blood, next_boss_blood = self.observation_manager.get_blood_counts()
        # next_self_rigidity, next_boss_rigidity = self.observation_manager.get_rigidity_counts()
        next_boss_rigidity = self.observation_manager.get_rigidity_counts()
        
        # Calculate reward
        reward, done, emergency_break = self.reward_manager.calculate_reward(
            self.boss_blood, next_boss_blood,
            self.self_blood, next_self_blood,
            # self.self_rigidity, next_self_rigidity,
            self.boss_rigidity, next_boss_rigidity
        )

        action_name = self.action_manager.get_action_description(action)
        self_blood_change = next_self_blood - self.self_blood
        boss_blood_change = next_boss_blood - self.boss_blood
        # self_rigidity_change = next_self_rigidity - self.self_rigidity
        boss_rigidity_change = next_boss_rigidity - self.boss_rigidity
        # print(f"[INFO] action: {action_name}, self_blood_change: {self_blood_change}, boss_blood_change: {boss_blood_change}, self_rigidity_change: {self_rigidity_change}, boss_rigidity_change: {boss_rigidity_change}, reward: {reward}")
        print(f"[INFO] action: {action_name}, self_blood_change: {self_blood_change}, boss_blood_change: {boss_blood_change}, boss_rigidity_change: {boss_rigidity_change}, reward: {reward}")

        # Update state
        self.current_state = next_state
        self.self_blood = next_self_blood
        self.boss_blood = next_boss_blood
        # self.self_rigidity = next_self_rigidity
        self.boss_rigidity = next_boss_rigidity
        self.step_count += 1
        self.total_reward += reward
        
        # Create info dict
        info = {
            'self_blood': self.self_blood,
            'boss_blood': self.boss_blood,
            # 'self_rigidity': self.self_rigidity,
            'boss_rigidity': self.boss_rigidity,
            'step_count': self.step_count,
            'total_reward': self.total_reward,
            'emergency_break': emergency_break
        }
        
        return next_state, reward, done, info
    
    def get_action_space_size(self):
        """Get the size of the action space"""
        return self.action_manager.get_action_space_size()
    
    def get_state_shape(self):
        """Get the shape of the state space"""
        return (1, HEIGHT, WIDTH)  # (Channels, Height, Width)
    
    def handle_pause(self):
        """Handle pause functionality"""
        self.game_controller.handle_pause()
        return self.game_controller.is_paused()
    
    def is_emergency_break_triggered(self):
        """Check if emergency break is triggered"""
        return self.reward_manager.is_emergency_break_triggered()
    
    def get_current_state(self):
        """Get current state without taking a step"""
        return self.current_state
    
    def close(self):
        """Clean up environment resources"""
        print("[INFO] Environment closed") 