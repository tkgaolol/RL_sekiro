"""Screenshot-free observation of both characters' combat state."""
import math

import numpy as np

from src import config
from src.animation_observation import encode_animation


MEMORY_FEATURES = (
    'player_x', 'player_y', 'player_z',
    'player_sin_facing', 'player_cos_facing',
    'player_hp', 'player_posture', 'player_animation_time',
    'boss_x', 'boss_y', 'boss_z',
    'boss_sin_facing', 'boss_cos_facing',
    'boss_hp', 'boss_posture', 'boss_animation_time',
)
MEMORY_DIM = len(MEMORY_FEATURES)
POSITION_SCALES = (50., 10., 50.)
POSITION_CLIP = 2.


def memory_feature_spec():
    return {'features': list(MEMORY_FEATURES),
            'position_origin': list(config.RESET_POSITION),
            'position_scales': list(POSITION_SCALES),
            'position_clip': POSITION_CLIP,
            'facing': 'physics_angle_sin_cos',
            'hp_posture': 'ratios_0_1'}


class MemoryObservationManager:
    def __init__(self, state_provider):
        self.state_provider = state_provider
        self.last_pose_info = {'valid': False, 'reason': 'memory_mode'}
        self.last_memory_info = {}
        self.width = config.WIDTH
        self.height = config.HEIGHT

    def warmup(self):
        pass

    def reset_tracking(self):
        pass

    def get_screen_state(self):
        return self.get_combat_state(self.state_provider.read())

    def get_combat_state(self, state, *, terminal=False):
        if terminal:
            self.last_memory_info = {'terminal': True}
            return {'memory': np.zeros(MEMORY_DIM, dtype=np.float32),
                    'player_animation_id': np.int64(0),
                    'animation_id': np.int64(0)}
        reader = self.state_provider.reader
        values = []
        details = {}
        animation_ids = {}
        for role in ('player', 'boss'):
            actor = state[role]
            pose = reader.read_character_pose(actor)
            position, angle = pose['position'], pose['angle']
            if math.dist(position, config.RESET_POSITION) > config.RESET_MAX_DISTANCE:
                raise RuntimeError(f'{role} is outside the configured memory observation arena')
            animation = reader.read_character_animation(int(actor['character_address'], 16))
            animation_id, animation_time = encode_animation(animation)
            values.extend(max(-POSITION_CLIP, min(POSITION_CLIP, (coordinate - origin) / scale))
                          for coordinate, origin, scale in
                          zip(position, config.RESET_POSITION, POSITION_SCALES))
            values.extend((math.sin(angle), math.cos(angle),
                           actor['hp_ratio'], actor['posture_ratio'], animation_time))
            details[role] = {'position': position, 'angle': angle,
                             'animation': animation}
            animation_ids[role] = animation_id
        result = np.asarray(values, dtype=np.float32)
        if result.shape != (MEMORY_DIM,) or not np.isfinite(result).all():
            raise RuntimeError('Invalid memory observation')
        self.last_memory_info = details
        return {'memory': result,
                'player_animation_id': animation_ids['player'],
                'animation_id': animation_ids['boss']}
