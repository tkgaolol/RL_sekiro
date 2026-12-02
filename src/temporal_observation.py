"""Episode-local ordered history; no memory telemetry enters policy inputs."""
from collections import deque

import numpy as np
from src.config import ACTION_SIZE


class TemporalObservation:
    def __init__(self, frames=4, actions=ACTION_SIZE):
        if frames < 1:
            raise ValueError('frames must be positive')
        self.frames, self.actions = frames, actions
        self.history = deque(maxlen=frames)

    def reset(self, observation):
        self.history.clear()
        return self.append(observation)

    def append(self, observation, action=None):
        context = np.zeros(self.actions, dtype=np.float32)
        if action is not None:
            if not self.history or not 0 <= action < self.actions:
                raise ValueError('Reset history before appending a valid action')
            context[action] = 1
        self.history.append({
            'image': np.array(observation['image'], copy=True),
            'pose': np.array(observation['pose'], dtype=np.float32, copy=True),
            'context': context})
        if self.frames == 1:
            return {k: v.copy() for k, v in self.history[-1].items() if k != 'context'}
        entries = list(self.history)
        padding = [{k: np.zeros_like(v) for k, v in entries[0].items()}] * (self.frames - len(entries))
        return {k: np.stack([entry[k] for entry in padding + entries]) for k in entries[0]}


class TemporalMemoryObservation:
    """Ordered memory vectors with the same previous-action context convention."""
    def __init__(self, frames=4, actions=ACTION_SIZE):
        if frames < 1:
            raise ValueError('frames must be positive')
        self.frames, self.actions = frames, actions
        self.history = deque(maxlen=frames)

    def reset(self, observation):
        self.history.clear()
        return self.append(observation)

    def append(self, observation, action=None):
        context = np.zeros(self.actions, dtype=np.float32)
        if action is not None:
            if not self.history or not 0 <= action < self.actions:
                raise ValueError('Reset history before appending a valid action')
            context[action] = 1.
        self.history.append({'memory': np.array(observation['memory'], dtype=np.float32, copy=True),
                             'context': context})
        return self._state(observation)

    def refresh(self, observation):
        if not self.history:
            raise RuntimeError('Reset memory history before refreshing')
        self.history[-1]['memory'] = np.array(observation['memory'], dtype=np.float32, copy=True)
        return self._state(observation)

    def _state(self, observation):
        latest = {'animation_id': np.int64(observation['animation_id']),
                  'player_animation_id': np.int64(observation['player_animation_id'])}
        if self.frames == 1:
            return {**latest, 'memory': self.history[-1]['memory'].copy()}
        entries = list(self.history)
        zero = {'memory': np.zeros_like(entries[0]['memory']),
                'context': np.zeros_like(entries[0]['context'])}
        padded = [zero] * (self.frames - len(entries)) + entries
        return {**latest,
                'memory': np.stack([item['memory'] for item in padded]),
                'context': np.stack([item['context'] for item in padded])}
