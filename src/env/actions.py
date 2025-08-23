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
        
        # # Define base directions and actions
        # self.directions = ['nothing', 'forward', 'back', 'left', 'right']
        # self.actions = ['nothing', 'attack', 'jump', 'defense', 'dodge']
        
        # # Generate combined action names
        # self.action_names = []
        # for direction in self.directions:
        #     for action in self.actions:
        #         if direction == 'nothing' and action == 'nothing':
        #             self.action_names.append('nothing')
        #         elif direction == 'nothing':
        #             self.action_names.append(action)
        #         elif action == 'nothing':
        #             self.action_names.append(direction)
        #         else:
        #             self.action_names.append(f"{direction}_{action}")

        self.actions = ['nothing', 'attack', 'jump', 'defense', 'dodge', 'forward']
    
    # def _decode_action(self, action_index):
    #     """
    #     Decode combined action index into direction and action components
    #     Args:
    #         action_index (int): Combined action index (0-24)
    #     Returns:
    #         tuple: (direction_index, action_index)
    #     """
    #     direction_index = action_index // 5  # 0-4
    #     action_index = action_index % 5      # 0-4
    #     return direction_index, action_index
    
    # def _execute_direction(self, direction_index):
    #     """Execute directional movement"""
    #     if direction_index == 0:        # nothing
    #         pass
    #     elif direction_index == 1:      # forward
    #         directkeys.go_forward()
    #     elif direction_index == 2:      # back
    #         directkeys.go_back()
    #     elif direction_index == 3:      # left
    #         directkeys.go_left()
    #     elif direction_index == 4:      # right
    #         directkeys.go_right()
    
    def _execute_action(self, action_index):
        """Execute game action"""
        if action_index == 0:          # nothing
            pass
        elif action_index == 1:        # attack
            directkeys.attack()
        elif action_index == 2:        # jump
            directkeys.jump()
        elif action_index == 3:        # defense
            directkeys.defense()
        elif action_index == 4:        # dodge
            directkeys.dodge()
        elif action_index == 5:        # forward
            directkeys.go_forward()
    
    def execute_action(self, action):
        """
        Execute the given combined action (direction + action)
        Args:
            action (int): Combined action index (0-24)
        """
        if not self.is_valid_action(action):
            raise ValueError(f"Invalid action: {action}. Must be 0-{self.action_size-1}")
        
        # # Decode the combined action
        # direction_index, action_index = self._decode_action(action)
        
        # # Execute both direction and action simultaneously
        # self._execute_direction(direction_index)
        # self._execute_action(action_index)
        self._execute_action(action)
        
    
    def get_action_space_size(self):
        """Get the size of the action space"""
        return self.action_size
    
    def get_action_names(self):
        """Get the names of all combined actions"""
        # return self.action_names.copy()
        return self.actions.copy()
    
    # def get_directions(self):
    #     """Get the list of available directions"""
    #     return self.directions.copy()
    
    def get_base_actions(self):
        """Get the list of base actions"""
        return self.actions.copy()
    
    def is_valid_action(self, action):
        """Check if an action is valid"""
        return 0 <= action < self.action_size
    
    def get_action_description(self, action):
        """Get human-readable description of an action"""
        if not self.is_valid_action(action):
            return "Invalid action"
        
        # direction_index, action_index = self._decode_action(action)
        # direction = self.directions[direction_index]
        # base_action = self.actions[action_index]
        
        # if direction == 'nothing' and base_action == 'nothing':
        #     return "Do nothing"
        # elif direction == 'nothing':
        #     return f"Do {base_action}"
        # elif base_action == 'nothing':
        #     return f"Move {direction}"
        # else:
        #     return f"Move {direction} while doing {base_action}" 

        return f"Do {self.actions[action]}"