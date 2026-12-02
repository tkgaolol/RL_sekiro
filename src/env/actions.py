"""Policy actions and asynchronous key execution."""
from numbers import Integral
import math
from src import config
from .action_executor import TimedKeyExecutor


class ActionManager:
    def __init__(self, hold_seconds=None):
        self.actions = list(config.ACTION_NAMES)
        self.action_size = len(self.actions)
        self.hold_seconds = dict(config.ACTION_HOLD_SECONDS)
        if hold_seconds:
            for name, seconds in hold_seconds.items():
                if name not in self.hold_seconds or not math.isfinite(seconds) or not 0 <= seconds <= 2:
                    raise ValueError(f'Invalid hold duration for {name}: {seconds}')
                self.hold_seconds[name] = float(seconds)
        self.executor = TimedKeyExecutor(self.hold_seconds)

    def dispatch_action(self, action):
        if not self.is_valid_action(action):
            raise ValueError(f'Invalid action {action}')
        return self.executor.dispatch(self.actions[action])

    def neutral(self):
        return self.executor.dispatch('neutral')

    def release_all(self):
        self.executor.release_all()

    def drain_input_events(self):
        return self.executor.drain_events()

    close = release_all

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
