"""Bound real-time policy key pulses during evaluation."""
import math

from src import config


NEUTRAL = config.ACTION_NAMES.index('neutral')


class ActionGuard:
    def __init__(self, min_action_gap_seconds=.25, repeat_gap_seconds=.4):
        if (not math.isfinite(min_action_gap_seconds) or
                not math.isfinite(repeat_gap_seconds) or
                min_action_gap_seconds < 0 or repeat_gap_seconds < min_action_gap_seconds):
            raise ValueError('Invalid action guard intervals')
        self.min_action_gap_seconds = min_action_gap_seconds
        self.repeat_gap_seconds = repeat_gap_seconds
        self.reset()

    def reset(self):
        self.last_action = None
        self.last_action_time = None
        self.neutral_since_action = True
        self.blocked = 0

    def resolve(self, proposed, now):
        if not 0 <= proposed < config.ACTION_SIZE:
            raise ValueError('Invalid proposed action')
        if proposed == NEUTRAL:
            self.neutral_since_action = True
            return NEUTRAL
        if self.last_action_time is not None:
            elapsed = now - self.last_action_time
            if (elapsed < self.min_action_gap_seconds or
                    proposed == self.last_action and
                    (not self.neutral_since_action or elapsed < self.repeat_gap_seconds)):
                self.blocked += 1
                self.neutral_since_action = True
                return NEUTRAL
        self.last_action = proposed
        self.last_action_time = now
        self.neutral_since_action = False
        return proposed
