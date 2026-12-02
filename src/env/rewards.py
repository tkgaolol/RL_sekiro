"""Combat delta rewards and one-shot events from validated Boss animations."""
import math
from src import config

MIKIRI_COUNTER_IDS = frozenset((13800, 13100))
PERFECT_DEFLECT_IDS = frozenset((9600, 8600, 8601, 8604, 8400, 8401,
                                 8503, 8704))
NORMAL_DEFLECT_IDS = frozenset((9700,))
BOSS_STOMP_IDS = frozenset((8050, 8051))
REWARD_COMPONENTS = ('self_hp', 'boss_hp', 'self_posture', 'boss_posture',
                     'player_refill', 'player_death', 'boss_refill',
                     'mikiri_counter', 'perfect_deflect', 'normal_deflect')


def reward_spec():
    return {'version': 10,
            'self_hp_weight': config.SELF_HP_WEIGHT,
            'boss_hp_weight': config.BOSS_HP_WEIGHT,
            'self_posture_weight': config.SELF_POSTURE_WEIGHT,
            'boss_posture_weight': config.BOSS_POSTURE_WEIGHT,
            'player_refill_hp_ratio': config.PLAYER_REFILL_HP_RATIO,
            'boss_refill_hp_ratio': config.BOSS_REFILL_HP_RATIO,
            'player_refill_penalty': config.PLAYER_REFILL_PENALTY,
            'player_death_penalty': config.PLAYER_DEATH_PENALTY,
            'boss_refill_reward': config.BOSS_REFILL_REWARD,
            'mikiri_counter_reward': config.MIKIRI_COUNTER_REWARD,
            'perfect_deflect_reward': config.PERFECT_DEFLECT_REWARD,
            'normal_deflect_reward': config.NORMAL_DEFLECT_REWARD,
            'mikiri_counter_ids': sorted(MIKIRI_COUNTER_IDS),
            'perfect_deflect_ids': sorted(PERFECT_DEFLECT_IDS),
            'normal_deflect_ids': sorted(NORMAL_DEFLECT_IDS),
            'boss_stomp_ids': sorted(BOSS_STOMP_IDS)}


class RewardManager:
    def __init__(self, *, posture_reward_enabled=True):
        self.posture_reward_enabled = posture_reward_enabled
        self.reset()

    def calculate_reward(self, boss_blood, next_boss_blood,
                         self_blood, next_self_blood,
                         self_rigidity, next_self_rigidity,
                         boss_rigidity, next_boss_rigidity, *, boss_animation=None):
        """Inputs are ratios in [0,1]; rigidity is accumulated posture.

        HP terms use observed pre-refill health. Only increases of accumulated
        posture count. Animation events are rewarded once on entry.
        Only player death ends the episode. A death or scripted player refill
        replaces that transition's player HP delta with one fixed penalty.
        """
        values = (boss_blood, next_boss_blood, self_blood, next_self_blood,
                  self_rigidity, next_self_rigidity, boss_rigidity, next_boss_rigidity)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError('Reward inputs must be finite normalized ratios in [0, 1]')
        self.last_components = {
            'self_hp': config.SELF_HP_WEIGHT * (next_self_blood - self_blood),
            'boss_hp': config.BOSS_HP_WEIGHT * (boss_blood - next_boss_blood),
            'self_posture': (-config.SELF_POSTURE_WEIGHT * max(0., next_self_rigidity - self_rigidity)
                             if self.posture_reward_enabled else 0.),
            'boss_posture': (config.BOSS_POSTURE_WEIGHT * max(0., next_boss_rigidity - boss_rigidity)
                             if self.posture_reward_enabled else 0.),
            'player_refill': 0., 'player_death': 0., 'boss_refill': 0.,
            'mikiri_counter': 0., 'perfect_deflect': 0., 'normal_deflect': 0.,
        }
        done = next_self_blood == 0
        animation_event = self.observe_boss_animation(boss_animation)
        self._suppress_reward = (boss_animation is not None and
                                 boss_animation['animation_id'] in BOSS_STOMP_IDS)
        if self._suppress_reward:
            self.last_components = dict.fromkeys(REWARD_COMPONENTS, 0.)
            return 0., done, False
        if not done and animation_event == 'mikiri_counter':
            self.last_components['mikiri_counter'] = config.MIKIRI_COUNTER_REWARD
        elif not done and animation_event == 'perfect_deflect':
            self.last_components['perfect_deflect'] = config.PERFECT_DEFLECT_REWARD
        elif not done and animation_event == 'normal_deflect' and next_self_blood >= self_blood:
            self.last_components['normal_deflect'] = config.NORMAL_DEFLECT_REWARD
        if done:
            for key in ('self_hp', 'boss_hp', 'self_posture', 'boss_posture'):
                self.last_components[key] = 0.
            self.last_components['player_death'] = -config.PLAYER_DEATH_PENALTY
        return sum(self.last_components.values()), done, False

    def prime_boss_animation(self, sample):
        """Record the reset state so an already-playing reaction earns nothing."""
        self._boss_animation = None
        self.observe_boss_animation(sample)

    def observe_boss_animation(self, sample):
        if sample is None:
            return None
        animation_id = sample['animation_id']
        play_time = sample['play_time']
        if not isinstance(animation_id, int) or animation_id < 0 or not math.isfinite(play_time) or play_time < 0:
            raise ValueError('Invalid Boss reward animation sample')
        previous = self._boss_animation
        self._boss_animation = (animation_id, play_time)
        # TimeAct playback time can jump backwards inside one recorded segment.
        # Only a distinct ID transition is reliable enough for a reward edge.
        entered = previous is not None and animation_id != previous[0]
        if not entered:
            return None
        if animation_id in MIKIRI_COUNTER_IDS:
            return 'mikiri_counter'
        if animation_id in PERFECT_DEFLECT_IDS:
            return 'perfect_deflect'
        if animation_id in NORMAL_DEFLECT_IDS:
            return 'normal_deflect'
        return None

    def add_refill_rewards(self, reward, *, player_refilled=False, boss_refilled=False):
        if self._suppress_reward:
            return 0.
        if player_refilled and not self.last_components['player_death']:
            reward -= self.last_components['self_hp']
            self.last_components['self_hp'] = 0.
            self.last_components['player_refill'] = -config.PLAYER_REFILL_PENALTY
        if boss_refilled:
            self.last_components['boss_refill'] = config.BOSS_REFILL_REWARD
        return reward + self.last_components['player_refill'] + self.last_components['boss_refill']

    def reset(self):
        self.last_components = dict.fromkeys(REWARD_COMPONENTS, 0.)
        self._boss_animation = None
        self._suppress_reward = False

    def is_emergency_break_triggered(self):
        return False

    def get_emergency_break_count(self):
        return 0
