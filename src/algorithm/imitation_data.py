"""Load human demonstrations as memory PPO observations and action labels."""
import json
from pathlib import Path

import numpy as np

from src import config
from src.animation_observation import ANIMATION_BUCKETS
from src.env.memory_observation import MEMORY_DIM, memory_feature_spec
from src.temporal_observation import TemporalMemoryObservation


def load_memory_demonstrations(paths, history_frames=4):
    """Yield (episode, policy_state, action) without crossing round boundaries.

    Each policy_state uses TemporalMemoryObservation, the same history builder
    used by the live PPO runner. Malformed or mismatched recordings fail closed.
    """
    for path in map(Path, paths):
        history = TemporalMemoryObservation(history_frames, config.ACTION_SIZE)
        episode = None
        prior_action = None
        previous_time = None
        with path.open(encoding='utf-8') as stream:
            header = json.loads(next(stream))
            if (header.get('type') != 'metadata' or header.get('version') != 1 or
                    header.get('observation_mode') != 'memory' or
                    header.get('memory_feature_spec') != memory_feature_spec() or
                    header.get('animation_buckets') != ANIMATION_BUCKETS or
                    header.get('action_names') != list(config.ACTION_NAMES)):
                raise ValueError(f'Incompatible demonstration metadata: {path}')
            for line_number, line in enumerate(stream, 2):
                row = json.loads(line)
                if row['type'] == 'episode_start':
                    episode = row['episode']
                    prior_action = previous_time = None
                    history.history.clear()
                elif row['type'] == 'episode_end':
                    episode = None
                    prior_action = previous_time = None
                    history.history.clear()
                elif row['type'] == 'maintenance':
                    continue
                elif row['type'] == 'decision':
                    if episode is None or row['episode'] != episode:
                        raise ValueError(f'Decision outside episode: {path}:{line_number}')
                    action = row['action']
                    if (not isinstance(action, int) or not 0 <= action < config.ACTION_SIZE or
                            row.get('action_name') != config.ACTION_NAMES[action]):
                        raise ValueError(f'Invalid action: {path}:{line_number}')
                    decision_time = row['time']
                    if previous_time is not None and decision_time <= previous_time:
                        raise ValueError(f'Non-increasing decision time: {path}:{line_number}')
                    raw = row['observation']
                    memory = np.asarray(raw['memory'], dtype=np.float32)
                    if memory.shape != (MEMORY_DIM,) or not np.isfinite(memory).all():
                        raise ValueError(f'Invalid memory vector: {path}:{line_number}')
                    observation = {'memory': memory}
                    for name in ('animation_id', 'player_animation_id'):
                        value = raw[name]
                        if not isinstance(value, int) or not 0 <= value < ANIMATION_BUCKETS:
                            raise ValueError(f'Invalid {name}: {path}:{line_number}')
                        observation[name] = np.int64(value)
                    state = (history.reset(observation) if prior_action is None else
                             history.append(observation, prior_action))
                    yield (str(path), episode), state, action
                    prior_action = action
                    previous_time = decision_time
                else:
                    raise ValueError(f'Unknown row type: {path}:{line_number}')
