"""Optional, decision-time Boss animation features for the visual policy."""
import math

import numpy as np


ANIMATION_BUCKETS = 8192  # Index zero is reserved for a missing sample.
MAX_PLAY_SECONDS = 8.0


def encode_animation(sample):
    """Encode a raw animation ID as a category and bounded playback time."""
    if sample is None:
        return np.int64(0), np.float32(0.)
    animation_id = sample['animation_id']
    play_time = sample['play_time']
    if not isinstance(animation_id, int) or animation_id < 0:
        raise ValueError('animation_id must be a nonnegative integer')
    if not math.isfinite(play_time) or play_time < 0:
        raise ValueError('play_time must be finite and nonnegative')
    return (np.int64(1 + animation_id % (ANIMATION_BUCKETS - 1)),
            np.float32(min(play_time, MAX_PLAY_SECONDS) / MAX_PLAY_SECONDS))


def with_boss_animation(state, provider, *, terminal=False):
    """Copy a visual observation and sample Boss animation just before use."""
    sample = None
    error = None
    if not terminal:
        try:
            sample = provider.read_boss_animation()
        except (OSError, RuntimeError, ValueError) as exc:
            error = f'{type(exc).__name__}: {exc}'
    animation_id, animation_time = encode_animation(sample)
    result = {**state, 'animation_id': animation_id,
              'animation_time': animation_time}
    info = {'valid': sample is not None,
            'raw_id': sample['animation_id'] if sample is not None else None,
            'play_time': sample['play_time'] if sample is not None else None,
            'bucket': int(animation_id), 'error': error}
    return result, info
