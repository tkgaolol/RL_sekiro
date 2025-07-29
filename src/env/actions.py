"""
Actions module for Sekiro environment
Defines action space and handles action execution
"""

import src.env.directkeys as directkeys
from src.config import ACTION_SIZE


class ActionManager:
    """Manages action space and execution for the Sekiro environment"""
    
    def __init__(self):
        self.action_size = ACTION_SIZE
        self.action_names = ['nothing', 'attack', 'jump', 'defense', 'dodge']
    
    def execute_action(self, action):
        """
        Execute the given action
        Args:
            action (int): Action index (0-4)
        """
        if action == 0:     # nothing
            pass
        elif action == 1:   # attack
            # print("[INFO] attack")
            directkeys.attack()
        elif action == 2:   # jump
            # print("[INFO] jump")
            directkeys.jump()
        elif action == 3:   # defense
            # print("[INFO] defense")
            directkeys.defense()
        elif action == 4:   # dodge
            # print("[INFO] dodge")
            directkeys.dodge()
        else:
            raise ValueError(f"Invalid action: {action}. Must be 0-{self.action_size-1}")
    
    def get_action_space_size(self):
        """Get the size of the action space"""
        return self.action_size
    
    def get_action_names(self):
        """Get the names of all actions"""
        return self.action_names.copy()
    
    def is_valid_action(self, action):
        """Check if an action is valid"""
        return 0 <= action < self.action_size 