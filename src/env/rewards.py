"""Four normalized delta rewards, with alpha-sekiro's original three weights."""
import math
from src import config


class RewardManager:
    def __init__(self):
        self.reset()

    def calculate_reward(self, boss_blood, next_boss_blood,
                         self_blood, next_self_blood,
                         self_rigidity, next_self_rigidity,
                         boss_rigidity, next_boss_rigidity):
        """Inputs are ratios in [0,1]; rigidity is accumulated posture.

        HP terms are signed as in alpha (healing also changes reward).
        Only increases of accumulated posture count. No idle or terminal bonus.
        Only player death ends the episode; death overrides all other terms.
        """
        values = (boss_blood, next_boss_blood, self_blood, next_self_blood,
                  self_rigidity, next_self_rigidity, boss_rigidity, next_boss_rigidity)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError('Reward inputs must be finite normalized ratios in [0, 1]')
        self.last_components = {
            'self_hp': config.SELF_HP_WEIGHT * (next_self_blood - self_blood),
            'boss_hp': config.BOSS_HP_WEIGHT * (boss_blood - next_boss_blood),
            'self_posture': -config.SELF_POSTURE_WEIGHT * max(0., next_self_rigidity - self_rigidity),
            'boss_posture': config.BOSS_POSTURE_WEIGHT * max(0., next_boss_rigidity - boss_rigidity),
        }
        done = next_self_blood == 0
        if done:
            for key in ('boss_hp', 'self_posture', 'boss_posture'):
                self.last_components[key] = 0.
        return sum(self.last_components.values()), done, False

    def reset(self):
        self.last_components = dict.fromkeys(('self_hp', 'boss_hp', 'self_posture', 'boss_posture'), 0.)

    def is_emergency_break_triggered(self):
        return False

    def get_emergency_break_count(self):
        return 0
