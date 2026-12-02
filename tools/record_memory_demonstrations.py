"""Record human combat decisions in the exact memory PPO observation space.

F7 starts recording. Low HP is refilled with the same memory provider as
training; death triggers the same protected encounter reset. F8 stops.
"""
import argparse
import ctypes
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import win32gui
import win32process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.animation_observation import ANIMATION_BUCKETS
from src.env.memory_observation import MemoryObservationManager, memory_feature_spec
from src.env.memory_state import LockLostError, MemoryStateProvider


KEYS = {'J': ord('J'), 'M': ord('M'), 'LBUTTON': 0x01, 'RBUTTON': 0x02,
        'SPACE': 0x20,
        'LSHIFT': 0xA0, 'A': ord('A'), 'D': ord('D'),
        'S': ord('S'), 'W': ord('W'), 'F7': 0x76, 'F8': 0x77}
ACTION = {name: config.ACTION_NAMES.index(name) for name in config.ACTION_NAMES}


def action_on_press(key, held):
    if key in ('J', 'LBUTTON'):
        return 'attack'
    if key in ('M', 'RBUTTON'):
        return 'defense'
    if key == 'SPACE':
        return 'jump'
    if key == 'LSHIFT':
        for direction, action in (('A', 'left_dodge'), ('D', 'right_dodge'),
                                  ('S', 'back_dodge')):
            if direction in held:
                return action
        return 'dodge'
    return None


def refill_flags(state):
    """Use the same strict low-HP thresholds as SekiroEnv.step."""
    return (0 < state['player']['hp_ratio'] < config.PLAYER_REFILL_HP_RATIO,
            state['boss']['hp_ratio'] < config.BOSS_REFILL_HP_RATIO)


def main(*, with_video=False):
    parser = argparse.ArgumentParser(description=(
        'Record BC demonstrations and a synchronized MP4.' if with_video else __doc__))
    parser.add_argument('--output', type=Path, default=ROOT / 'logs' / 'demonstrations' /
                        f'{datetime.now():%Y%m%d_%H%M%S}.jsonl')
    parser.add_argument('--sample-ms', type=int, default=30)
    parser.add_argument('--poll-ms', type=int, default=5)
    parser.add_argument('--neutral-ms', type=int, default=250)
    parser.add_argument('--max-state-age-ms', type=int, default=100)
    args = parser.parse_args()
    video = None
    if with_video:
        import numpy as np
        from src.algorithm.battle_video import BattleVideoRecorder
        from src.env.observation import ObservationManager

        if args.output.suffix.lower() != '.jsonl':
            parser.error('Video mode requires a .jsonl output path')
        grab = ObservationManager().get_client_frame
        blank = np.zeros((720, 1280, 3), dtype=np.uint8)

        def video_frame():
            if foreground():
                try:
                    return grab()
                except RuntimeError:
                    if foreground():
                        raise
            return blank

        video = BattleVideoRecorder(args.output.with_suffix('.mp4'), video_frame)
    if not 10 <= args.sample_ms <= 200 or not 1 <= args.poll_ms <= 20:
        parser.error('sample-ms must be 10..200 and poll-ms 1..20')
    if not 50 <= args.neutral_ms <= 2000 or args.max_state_age_ms < args.sample_ms:
        parser.error('neutral-ms must be 50..2000 and max-state-age-ms >= sample-ms')

    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle:
        parser.error('Sekiro window not found')
    _, pid = win32process.GetWindowThreadProcessId(handle)
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short

    def down(key):
        return bool(user32.GetAsyncKeyState(KEYS[key]) & 0x8000)

    def foreground():
        return (win32gui.IsWindow(handle) and not win32gui.IsIconic(handle)
                and win32gui.GetForegroundWindow() == handle)

    provider = MemoryStateProvider(pid)
    observer = MemoryObservationManager(provider)
    lock = threading.Lock()
    stop = threading.Event()
    armed = threading.Event()
    events = queue.Queue()
    shared = {'sample': None, 'error': None, 'generation': 0,
              'maintenance': False, 'fatal': None}

    def sample_loop():
        identity = None
        while not stop.is_set():
            started = time.perf_counter()
            if armed.is_set() and foreground():
                try:
                    state = provider.read()
                    current = tuple(tuple(state[role][field] for field in
                                          ('character_address', 'status_address', 'max_hp', 'max_posture'))
                                    for role in ('player', 'boss'))
                    if identity is not None and current != identity:
                        raise RuntimeError('player or Boss identity changed')
                    identity = current
                    reset_reason = 'player_dead' if state['player']['hp'] <= 0 else None
                    if reset_reason is None:
                        try:
                            provider.ensure_locked(allow_restore=False)
                        except LockLostError:
                            reset_reason = 'lock_lost'
                    if reset_reason is not None:
                        with lock:
                            shared['sample'] = None
                            shared['maintenance'] = True
                            shared['error'] = reset_reason
                            shared['generation'] += 1
                        events.put({'type': 'reset_started', 'reason': reset_reason})
                        # Reuse the training reset: protection, revive, teleport,
                        # refill, camera restoration and target lock.
                        provider.reset_encounter()
                        state = provider.read()
                        provider.ensure_locked(allow_restore=False)
                        identity = tuple(tuple(state[role][field] for field in
                                               ('character_address', 'status_address',
                                                'max_hp', 'max_posture'))
                                         for role in ('player', 'boss'))
                    player_needs_refill, boss_needs_refill = refill_flags(state)
                    if reset_reason is None and (player_needs_refill or boss_needs_refill):
                        with lock:
                            shared['sample'] = None
                            shared['maintenance'] = True
                        player_refilled = (provider.refill_player(state)
                                           if player_needs_refill else False)
                        boss_refilled = boss_needs_refill
                        if boss_refilled:
                            provider.refill_boss(state)
                        state = provider.read()
                        if (state['player']['hp'] <= 0 or state['boss']['hp'] <= 0 or
                                any(tuple(state[role][field] for field in
                                          ('character_address', 'status_address',
                                           'max_hp', 'max_posture')) != identity[index]
                                    for index, role in enumerate(('player', 'boss')))):
                            raise RuntimeError('Actors changed or died during refill')
                        events.put({'type': 'refill', 'player': bool(player_refilled),
                                    'boss': bool(boss_refilled)})
                    observation = observer.get_combat_state(state)
                    sample = {'at': time.perf_counter(),
                              'memory': observation['memory'].tolist(),
                              'animation_id': int(observation['animation_id']),
                              'player_animation_id': int(observation['player_animation_id'])}
                    with lock:
                        shared['sample'], shared['error'] = sample, None
                        shared['maintenance'] = False
                    if reset_reason is not None:
                        events.put({'type': 'reset_complete',
                                    'report': getattr(provider, 'last_reset_report', None)})
                except (OSError, RuntimeError, ValueError) as exc:
                    with lock:
                        shared['sample'] = None
                        shared['error'] = f'{type(exc).__name__}: {exc}'
                        shared['generation'] += 1
                        shared['maintenance'] = False
                        shared['fatal'] = shared['error']
                    identity = None
                    events.put({'type': 'error', 'message': f'{type(exc).__name__}: {exc}'})
                    stop.set()
            stop.wait(max(0, args.sample_ms / 1000 - (time.perf_counter() - started)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'type': 'metadata', 'version': 1, 'observation_mode': 'memory',
                'memory_feature_spec': memory_feature_spec(),
                'animation_buckets': ANIMATION_BUCKETS,
                'action_names': list(config.ACTION_NAMES),
                'sample_ms': args.sample_ms, 'poll_ms': args.poll_ms,
                'neutral_ms': args.neutral_ms,
                'max_state_age_ms': args.max_state_age_ms,
                'auto_refill': {'player_below': config.PLAYER_REFILL_HP_RATIO,
                                'boss_below': config.BOSS_REFILL_HP_RATIO},
                'auto_reset': 'training_encounter_reset_on_player_death_or_lock_lost',
                'input_keys': {'attack': ['J', 'LBUTTON'],
                               'defense': ['M', 'RBUTTON'], 'jump': 'SPACE',
                               'dodge': 'LSHIFT', 'directional_dodge': 'A/D/S + LSHIFT'},
                'started_utc': datetime.now(timezone.utc).isoformat()}
    episode = 0
    count = 0
    skipped = 0
    generation = 0
    active = False
    held = set()
    unsupported_since = None
    last_decision = time.perf_counter()
    f7_previous = f8_previous = False
    previous_sample = None
    worker = threading.Thread(target=sample_loop, daemon=True)
    try:
        with args.output.open('w', encoding='utf-8') as stream:
            def write(row):
                if video is not None and video.start_ns is not None:
                    row['video_seconds'] = round(
                        row.get('time', time.perf_counter()) - video.start_ns / 1e9, 6)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()

            def start_round(reason):
                nonlocal episode, active, held, unsupported_since, last_decision, previous_sample
                episode += 1
                active = True
                held = {key for key in KEYS if key not in ('F7', 'F8') and down(key)}
                unsupported_since = None
                previous_sample = None
                last_decision = time.perf_counter()
                write({'type': 'episode_start', 'episode': episode, 'reason': reason,
                       'at_utc': datetime.now(timezone.utc).isoformat()})
                print(f'Round {episode} started ({reason})', flush=True)

            if video is not None:
                metadata['video_file'] = video.path.name
            write(metadata)
            worker.start()
            print('Focus Sekiro. F7 starts recording; death automatically resets '
                  'and starts a new round. F8 stops. Supported: J/left click, '
                  'M/right click, Space, '
                  'Left Shift, and A/D/S + Left Shift.', flush=True)
            while True:
                if video is not None and video.start_ns is not None:
                    video.check()
                now = time.perf_counter()
                in_game = foreground()
                f8 = down('F8')
                if f8 and not f8_previous:
                    break
                f8_previous = f8
                f7 = in_game and down('F7')
                if f7 and not f7_previous:
                    if video is not None and video.start_ns is None:
                        video.start()
                        now = time.perf_counter()
                    if active:
                        write({'type': 'episode_end', 'episode': episode, 'reason': 'manual_new_round'})
                    armed.set()
                    start_round('manual_F7')
                f7_previous = f7
                with lock:
                    sample = shared['sample']
                    error = shared['error']
                    current_generation = shared['generation']
                    maintenance = shared['maintenance']
                if not in_game or current_generation != generation:
                    if active and not in_game:
                        write({'type': 'episode_end', 'episode': episode, 'reason': 'focus_lost'})
                    elif active and current_generation != generation and generation >= 0:
                        write({'type': 'episode_end', 'episode': episode, 'reason': error or 'invalid_state'})
                    active = False
                    held = set()
                    unsupported_since = None
                    previous_sample = None
                    generation = current_generation
                while True:
                    try:
                        event = events.get_nowait()
                    except queue.Empty:
                        break
                    if event['type'] == 'reset_started':
                        write({'type': 'maintenance', 'event': 'reset_started',
                               'reason': event['reason']})
                    elif event['type'] == 'reset_complete':
                        write({'type': 'maintenance', 'event': 'reset_complete',
                               'report': event['report']})
                        if in_game and armed.is_set() and not stop.is_set():
                            start_round('auto_reset')
                    elif event['type'] == 'refill':
                        write({'type': 'maintenance', 'event': 'refill',
                               'player': event['player'], 'boss': event['boss']})
                    elif event['type'] == 'error':
                        write({'type': 'maintenance', 'event': 'error',
                               'message': event['message']})
                if stop.is_set():
                    break
                if in_game and active and not maintenance:
                    current = {key for key in KEYS if key not in ('F7', 'F8') and down(key)}
                    pressed = current - held
                    # Standalone movement has no matching PPO action. A short
                    # direction-to-Shift chord is allowed for directional dodge.
                    unsupported = 'W' in current or bool(current & {'A', 'D', 'S'} and
                                                          'LSHIFT' not in current)
                    unsupported_since = (now if unsupported_since is None else unsupported_since
                                         ) if unsupported else None
                    if 'W' in current or (unsupported_since is not None and
                                          now - unsupported_since > .05):
                        write({'type': 'episode_end', 'episode': episode,
                               'reason': 'unsupported_movement'})
                        active = False
                    else:
                        input_key = next((key for key in
                                          ('J', 'LBUTTON', 'M', 'RBUTTON', 'SPACE', 'LSHIFT')
                                          if key in pressed), None)
                        action = action_on_press(input_key, current) if input_key else None
                        if action is None and not current and now - last_decision >= args.neutral_ms / 1000:
                            action = 'neutral'
                        if action is not None:
                            # For a new press, use the observation retained from
                            # the preceding keyboard poll, when the key was up.
                            observed = sample if action == 'neutral' else previous_sample
                            age_ms = (now - observed['at']) * 1000 if observed else float('inf')
                            if observed is not None and 0 <= age_ms <= args.max_state_age_ms:
                                write({'type': 'decision', 'episode': episode,
                                       'time': now, 'action': ACTION[action],
                                       'action_name': action, 'input_key': input_key,
                                       'observation':
                                       {k: observed[k] for k in ('memory', 'animation_id',
                                                                 'player_animation_id')},
                                       'observation_age_ms': round(age_ms, 3)})
                                count += 1
                            else:
                                skipped += 1
                            last_decision = now
                    held = current
                previous_sample = sample if in_game and not maintenance else None
                stop.wait(args.poll_ms / 1000)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        try:
            if worker.ident is not None:
                worker.join()
            if video is not None and video.start_ns is not None:
                video.stop()
        finally:
            provider.close()
    print(f'Saved {count} decisions, skipped {skipped} stale decisions: {args.output}', flush=True)
    if shared['fatal']:
        raise RuntimeError(f'Recording stopped after recovery or sampling error: {shared["fatal"]}')


if __name__ == '__main__':
    main()
