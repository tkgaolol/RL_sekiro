"""Alpha-sekiro's seven actions, using this project's existing key bindings."""
from numbers import Integral
from src import config
from . import directkeys


class ActionManager:
    def __init__(self):
        self.actions = list(config.ACTION_NAMES)
        self.action_size = len(self.actions)

    def execute_action(self, action):
        if not self.is_valid_action(action):
            raise ValueError(f'Invalid action {action}; expected 0..{self.action_size - 1}')
        getattr(directkeys, self.actions[action])()

    def get_action_space_size(self):
        return self.action_size

    def get_action_names(self):
        return self.actions.copy()

    def get_base_actions(self):
        return self.get_action_names()

    def is_valid_action(self, action):
        return isinstance(action, Integral) and 0 <= action < self.action_size

    def get_action_description(self, action):
        return f'Do {self.actions[action]}' if self.is_valid_action(action) else 'Invalid action'
