"""Validated input hold overrides for actions that press keys."""
import math

from src import config


def parse_duration_overrides(values):
    result = {}
    for item in values:
        name, separator, raw = item.partition('=')
        if not separator or name not in config.ACTION_HOLD_SECONDS:
            raise ValueError(f'Expected action=seconds; action must be one of {tuple(config.ACTION_HOLD_SECONDS)}')
        try:
            seconds = float(raw)
        except ValueError as exc:
            raise ValueError(f'Invalid duration: {item}') from exc
        if not math.isfinite(seconds) or not 0 <= seconds <= 2:
            raise ValueError(f'Duration must be finite and between 0 and 2 seconds: {item}')
        result[name] = seconds
    return result
