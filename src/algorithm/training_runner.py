"""Shared Sekiro combat sampling, recovery, and training lifecycle."""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'diagnostics' / 'ultralytics'))
import numpy as np
from src.temporal_observation import TemporalObservation, TemporalMemoryObservation
from src.animation_observation import with_boss_animation
from src import config
from src.env import SekiroEnv, directkeys
from src.env.actions import ActionManager
from src.env.action_timing import parse_duration_overrides
from src.env.fusion_observation import FusionObservationManager
from src.env.memory_observation import MemoryObservationManager
from src.env.memory_state import MemoryStateProvider
from src.env.memory_state import LockLostError
from src.trainer_hotkeys import reset_protection
from src.camera_memory import CameraRequestStalled
from tools.return_to_boss import (run as return_to_boss, load_route,
                                  wait_for_idol_spawn, encounter_loaded)


RESET_RECOVERY_WAIT_SECONDS = 60.


def camera_request_failed(exc):
    return (isinstance(exc, CameraRequestStalled) or
            str(exc) == 'Native camera request did not produce stable target angles within 2 seconds')


def lock_acquisition_failed(exc):
    return str(exc).startswith(('Reset lock_not_acquired:',
                                'Reset timed out during post-teleport lock acquisition'))


def reset_failed_after_attempts(exc):
    return str(exc).startswith(('Reset field readback did not match the requested value:',
                                'Reset camera_unlock_not_acquired:',
                                'Reset timed out during camera unlock',
                                'Reset failed; no episode started.'))


def waited_recovery_reason(exc):
    if camera_request_failed(exc):
        return 'camera_request_failed'
    if lock_acquisition_failed(exc):
        return 'lock_acquisition_failed'
    if reset_failed_after_attempts(exc):
        return 'reset_failed'
    return None


def boss_profile_changed(exc):
    return str(exc).startswith(('Bound Boss profile changed:',
                                'Boss profile changed during read:'))


def scene_lost(exc):
    message = str(exc)
    return ('Boss profile must match exactly one character; found 0' in message or
            boss_profile_changed(exc) or
            'player identity or limits changed; reset the environment' in message or
            'boss identity or limits changed; reset the environment' in message or
            'Player is outside the configured reset arena' in message)


def parse_args(name, default_rollout_steps, default_memory_batch_size=None):
    p = argparse.ArgumentParser(description=f'{name} training; F8 stops.')
    p.add_argument('--history-frames', type=int, choices=[1, 4],
                   help='Default: 1 for memory, 4 for visual modes')
    p.add_argument('--encoder', choices=['resnet', 'cnn'], default='resnet')
    p.add_argument('--observation-mode', choices=['visual', 'visual-animation', 'memory'],
                   default='visual', help='Add current Boss animation ID and playback time to visual input')
    load = p.add_mutually_exclusive_group()
    load.add_argument('--model', type=Path)
    load.add_argument('--latest', action='store_true')
    p.add_argument('--episodes', type=int, default=config.EPISODES)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--disable-posture-reward', action='store_true',
                   help='Use HP changes only; zero both player posture penalty and Boss posture reward')
    p.add_argument('--rollout-steps', type=int, default=default_rollout_steps,
                   help='Transitions per update; default 256. Updates reset the encounter.')
    p.add_argument('--batch-size', type=int,
                   help='PPO minibatch or DQN replay batch size; default 8 (memory DQN: 32)')
    p.add_argument('--max-seconds', type=float, default=0.,
                   help='Wall time budget from first reset; 0 disables. Finishes current step/update.')
    p.add_argument('--action-hold', action='append', default=[], metavar='ACTION=SECONDS',
                   help='Override key hold for any of the seven input actions; repeat per action')
    p.add_argument('--neutral-wait', type=float, default=config.NEUTRAL_WAIT_SECONDS,
                   help='Idle seconds for neutral/release before the next observation (default .25)')
    p.add_argument('--model-path', type=Path)
    p.add_argument('--log-path', type=Path)
    p.add_argument('--list-models', action='store_true')
    start = p.add_mutually_exclusive_group()
    start.add_argument('--auto-start', action='store_true', help='Automatically focus game and start (default for regular training)')
    start.add_argument('--manual-start', action='store_true', help='Wait for T before starting')
    p.add_argument('--countdown', type=int, default=5)
    p.add_argument('--stop-file', type=Path, default=ROOT / 'logs' / f'STOP_{name.split()[-1]}')
    p.add_argument('--boss-route', type=Path, default=ROOT / 'tools/genichiro_idol_route.json',
                   help='JSON route from the known Sculptor idol (default: Genichiro route)')
    args = p.parse_args()
    if args.history_frames is None:
        args.history_frames = 1 if args.observation_mode == 'memory' else 4
    if args.batch_size is None:
        args.batch_size = (default_memory_batch_size
                           if args.observation_mode == 'memory' and default_memory_batch_size is not None
                           else 8)
    if args.rollout_steps < 2:
        p.error('--rollout-steps must be >= 2')
    if args.batch_size < 2:
        p.error('--batch-size must be >= 2')
    if args.episodes < 1 or args.max_steps < 0 or not 0 <= args.countdown <= 60:
        p.error('Invalid episodes/max-steps/countdown')
    if not math.isfinite(args.neutral_wait) or not 0 < args.neutral_wait <= 2:
        p.error('--neutral-wait must be finite and greater than 0, up to 2 seconds')
    try:
        args.action_holds = parse_duration_overrides(args.action_hold)
    except ValueError as exc:
        p.error(str(exc))
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        p.error('--max-seconds must be finite and non-negative')
    if args.boss_route is not None and not args.boss_route.is_file():
        p.error(f'Boss route file does not exist: {args.boss_route}')
    args.auto_start = args.auto_start or not args.manual_start
    return args


class LiveControl:
    def __init__(self, stop_file):
        import win32gui
        self.handle = win32gui.FindWindow(None, 'Sekiro')
        if not self.handle:
            raise RuntimeError('Sekiro window not found')
        self.stop_file, self.menu_opened = stop_file, False

    def check_stop(self):
        import win32api
        if self.stop_file.exists() or win32api.GetAsyncKeyState(0x77) & 0x8001:
            raise KeyboardInterrupt('F8 or stop file')

    def check(self):
        self.focus_game()

    def focus_game(self):
        import win32gui
        import win32con
        last_error = None
        for attempt in range(20):
            self.check_stop()
            if not win32gui.IsWindow(self.handle):
                raise RuntimeError('Sekiro window closed; training stopped')
            if not win32gui.IsIconic(self.handle) and win32gui.GetForegroundWindow() == self.handle:
                return
            if attempt == 0:
                print('Restoring Sekiro foreground automatically...', flush=True)
            try:
                if win32gui.IsIconic(self.handle):
                    win32gui.ShowWindow(self.handle, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(self.handle)
            except Exception as exc:
                last_error = str(exc)
            time.sleep(.25)
        self.check_stop()
        if (win32gui.IsWindow(self.handle) and not win32gui.IsIconic(self.handle)
                and win32gui.GetForegroundWindow() == self.handle):
            return
        raise RuntimeError(f'Could not restore Sekiro foreground after 5 seconds; '
                           f'no gameplay input sent. Last error: {last_error}')

    @contextmanager
    def pause(self, alive=True):
        self.check()
        if alive:
            directkeys.press_esc()
            self.menu_opened = True
        try:
            yield
        except BaseException:
            # Failed updates must leave our pause menu open.
            raise
        else:
            if self.menu_opened:
                self.wait_to_resume()
                directkeys.press_esc()
                self.menu_opened = False

    def wait_to_resume(self):
        self.focus_game()
        print('Update complete. Resuming automatically.', flush=True)

    def wait(self, auto_start, countdown):
        import win32api
        print('Hide player; load Genichiro; close menus. F8 stops.', flush=True)
        print('Trainer startup required: hotkeys ENABLED, stealth ON, invincibility ON. '
              'First reset adopts both protections, then turns stealth/invincibility OFF '
              'before sampling. Hotkeys stay ENABLED throughout.', flush=True)
        if auto_start:
            self.focus_game()
        if not auto_start:
            print('Switch to Sekiro, then press T to start.', flush=True)
            while not win32api.GetAsyncKeyState(ord('T')) & 0x8001:
                self.check_stop()
                time.sleep(.05)
        for remaining in range(countdown, 0, -1):
            print(f'Starting in {remaining}...', flush=True)
            self.check_stop()
            time.sleep(1)
        self.check()


def main(agent_type, *, name, model_root, log_root, reward_scale,
         model_subdir=None, default_rollout_steps=256, default_memory_batch_size=None):
    args = parse_args(name, default_rollout_steps, default_memory_batch_size)
    config.set_training_mode()
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    base = ROOT / model_root
    if model_subdir:
        base = base / model_subdir
    if args.observation_mode == 'memory':
        base = base / 'memory' / f'history_{args.history_frames}'
    else:
        base = base / args.encoder
        if args.history_frames > 1:
            base = base / f'history_{args.history_frames}'
        if args.observation_mode == 'visual-animation':
            base = base / 'with_animation'
    model_path = args.model_path or base
    log_base = ROOT / log_root
    if model_subdir:
        log_base = log_base / model_subdir
    if args.observation_mode == 'memory':
        log_base = log_base / 'memory' / f'history_{args.history_frames}'
    else:
        log_base = log_base / args.encoder
        if args.history_frames > 1:
            log_base = log_base / f'history_{args.history_frames}'
        if args.observation_mode == 'visual-animation':
            log_base = log_base / 'with_animation'
    log_path = args.log_path or log_base
    if args.list_models:
        for path in sorted(model_path.glob('*/episode_*.pth')):
            print(path)
        return 0
    agent = agent_type(config.WIDTH, config.HEIGHT, config.ACTION_SIZE, str(model_path), str(log_path),
                       str(args.model) if args.model else None, args.latest, image_encoder=args.encoder,
                       history_frames=args.history_frames, rollout_steps=args.rollout_steps,
                       observation_mode=args.observation_mode, batch_size=args.batch_size)
    print(f'{name} hyperparameters: {agent.hyperparameters}', flush=True)
    env = control = state = None
    steps = episodes = resets = updates = pose_valid = pose_total = 0
    animation_missing = 0
    actions = Counter()
    reward_window = 0.
    reward_window_steps = 0
    last_step_info = None

    def print_step_reward(info):
        nonlocal reward_window, reward_window_steps
        if not reward_window_steps:
            return
        print(f'STEP {steps} player={info["self_blood"]} boss={info["boss_blood"]} '
              f'reward={reward_window:+.4f} pose={pose_valid}/{pose_total}', flush=True)
        reward_window = 0.
        reward_window_steps = 0
    recent_actions = deque(maxlen=512)
    output = Path(agent.current_log_dir)
    status, error, done = 'failed', None, False
    history = (TemporalMemoryObservation(args.history_frames, config.ACTION_SIZE)
               if args.observation_mode == 'memory' else
               TemporalObservation(args.history_frames, config.ACTION_SIZE))
    run_started = None
    reset_seconds = update_seconds = 0.
    latency = {key: [] for key in ('policy_ms', 'env_step_ms', 'decision_cycle_ms',
                                   'frame_to_input_ms', 'frame_to_next_frame_ms',
                                   'capture_to_observation_ms', 'cycle_start_gap_ms',
                                   'defense_hold_ms', 'defense_release_to_next_press_ms',
                                   'neutral_wait_ms')}
    action_holds = getattr(args, 'action_holds', {})
    hold_profile = {**config.ACTION_HOLD_SECONDS, **action_holds}
    try:
        control = LiveControl(args.stop_file)
        state_provider = MemoryStateProvider() if args.observation_mode == 'memory' else None
        observer = (MemoryObservationManager(state_provider)
                    if args.observation_mode == 'memory' else
                    FusionObservationManager(device='0' if torch.cuda.is_available() else 'cpu'))
        observer.warmup()
        env = SekiroEnv(state_provider=state_provider, observation_manager=observer,
                        action_manager=ActionManager(hold_seconds=action_holds),
                        neutral_wait_seconds=getattr(args, 'neutral_wait', config.NEUTRAL_WAIT_SECONDS),
                        posture_reward_enabled=not args.disable_posture_reward)
        print(f'Posture reward enabled: {not args.disable_posture_reward}', flush=True)
        print(f'Action holds: {hold_profile}; neutral wait: '
              f'{getattr(args, "neutral_wait", config.NEUTRAL_WAIT_SECONDS):.3f}s', flush=True)
        control.wait(args.auto_start, args.countdown)

        def recover_boss(reason):
            if args.boss_route is None:
                raise RuntimeError('Boss is absent at the idol; pass --boss-route to enable recovery')
            control.check_stop()
            print(f'Boss recovery ({reason}); checking the idol route...', flush=True)
            with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                               'route': str(args.boss_route),
                                               'event': 'started'}) + '\n')
            try:
                return_to_boss(args.boss_route, execute=True)
                env.state_provider.clear_boss_binding()
                env.state_provider.read()
            except BaseException as exc:
                with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                    recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                                   'event': 'failed', 'error': str(exc)}) + '\n')
                raise
            with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                               'event': 'boss_loaded'}) + '\n')
            control.check_stop()

        def wait_for_death_reload(reason):
            print(f'{reason}: waiting 60 seconds for death/reload before '
                  'returning to the Boss...', flush=True)
            with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                               'event': 'wait_started',
                                               'seconds': RESET_RECOVERY_WAIT_SECONDS}) + '\n')
            wait_started = time.monotonic()
            deadline = wait_started + RESET_RECOVERY_WAIT_SECONDS
            while time.monotonic() < deadline:
                control.check_stop()
                time.sleep(max(0., min(.5, deadline - time.monotonic())))
            control.check_stop()
            with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                               'event': 'wait_completed',
                                               'elapsed_seconds': time.monotonic() - wait_started}) + '\n')

        def recover_after_wait(reason):
            wait_for_death_reload(reason)
            recover_boss(reason)

        def recover_failed_reset_retry(exc):
            """After one recovery, inspect the scene before one final route/reset."""
            control.check_stop()
            boss_in_scene = encounter_loaded(env.state_provider.reader)
            reason = 'reset_retry_failed'
            with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                               'event': 'scene_checked',
                                               'boss_in_scene': boss_in_scene,
                                               'reset_error': f'{type(exc).__name__}: {exc}'}) + '\n')
            if boss_in_scene:
                wait_for_death_reload(reason)
            recover_boss(reason)

        def recover_changed_boss(reason):
            """Wait for natural death, protect the return route and reset, then resume unprotected."""
            if args.boss_route is None:
                raise RuntimeError('Boss profile changed but no idol route is configured')
            wait_for_death_reload(reason)
            control.check_stop()
            route = load_route(args.boss_route)
            # Do not enable invincibility until the player has reached the idol.
            wait_for_idol_spawn(env.state_provider.reader, route)
            control.check()

            def record_protection(event, **details):
                with (output / 'recoveries.jsonl').open('a', encoding='utf-8') as recovery_log:
                    recovery_log.write(json.dumps({'step': steps, 'reason': reason,
                                                   'event': event, **details}) + '\n')

            failed_reset = None
            with reset_protection(record_protection):
                recover_boss(reason)
                try:
                    reset(externally_protected=True, allow_recovery=False)
                except RuntimeError as exc:
                    failed_reset = exc
            if failed_reset is not None:
                recover_failed_reset_retry(failed_reset)
                return env.reset()
            # Take the training observation after both trainer toggles are OFF.
            return env.reset(restart_game=False)

        def reset(*, startup_protected=False, externally_protected=False,
                  allow_recovery=True, after_recovery=False):
            nonlocal resets, reset_seconds
            reset_started = time.perf_counter()
            control.check()
            def retry_reset():
                return env.reset(externally_protected=True) if externally_protected else env.reset()
            try:
                try:
                    result = (env.reset(externally_protected=True) if externally_protected else
                              env.reset(startup_protected=True) if startup_protected else env.reset())
                except RuntimeError as exc:
                    if args.boss_route is None or not allow_recovery:
                        raise
                    if after_recovery:
                        recover_failed_reset_retry(exc)
                        result = retry_reset()
                    else:
                        reason = waited_recovery_reason(exc)
                        if boss_profile_changed(exc):
                            result = recover_changed_boss('reset_boss_profile_changed')
                        elif reason is not None or scene_lost(exc):
                            if reason is not None:
                                recover_after_wait(reason)
                            else:
                                recover_boss('reset_boss_missing')
                            try:
                                result = retry_reset()
                            except RuntimeError as retry_exc:
                                recover_failed_reset_retry(retry_exc)
                                result = retry_reset()
                        else:
                            raise
            finally:
                report = getattr(env.state_provider, 'last_reset_report', None)
                if isinstance(report, dict):
                    reset_report = {'reset_attempt': resets + 1, **report}
                    reset_report['last_check'] = next(
                        (event for event in reversed(report.get('events', []))
                         if not event.get('reason', '').startswith('trainer_')), None)
                    with (output / 'resets.jsonl').open('a', encoding='utf-8') as reset_log:
                        reset_log.write(json.dumps(reset_report) + '\n')
                    (output / 'last_reset.json').write_text(
                        json.dumps(reset_report, indent=2), encoding='utf-8')
            reset_seconds += time.perf_counter() - reset_started
            resets += 1
            print(f'RESET {resets}: player={env.self_blood} boss={env.boss_blood}', flush=True)
            return history.reset(result)

        run_started = time.perf_counter()
        state = reset(startup_protected=True)
        with (output / 'transitions.jsonl').open('w', encoding='utf-8') as log:
            episode_reward = episode_steps = 0
            previous_cycle_end = None
            previous_defense_release = None
            while episodes < args.episodes and (not args.max_steps or steps < args.max_steps):
                cycle_started = time.perf_counter()
                previous_capture_end = observer.last_pose_info.get('capture_end')
                control.check()
                animation_info = None
                if args.observation_mode == 'memory':
                    state = history.refresh(observer.get_screen_state())
                    memory_info = observer.last_memory_info.copy()
                if args.observation_mode == 'visual-animation':
                    animation_started = time.perf_counter()
                    state, animation_info = with_boss_animation(state, env.state_provider)
                    animation_sample_ms = (time.perf_counter() - animation_started) * 1000
                    if not animation_info['valid']:
                        animation_missing += 1
                        if animation_missing == 1 or animation_missing % 100 == 0:
                            print(f'Boss animation unavailable at step {steps + 1}: '
                                  f'{animation_info["error"]}', flush=True)
                policy_started = time.perf_counter()
                action, log_prob, value = agent.choose_action(state)
                policy_finished = time.perf_counter()
                try:
                    next_state, reward, done, info = env.step(action)
                except LockLostError:
                    # The failed action has no trustworthy next observation or
                    # reward. End the preceding trajectory at its last valid state.
                    agent.buffer.truncate_path(value)
                    with (output / 'truncations.jsonl').open('a', encoding='utf-8') as truncation_log:
                        truncation_log.write(json.dumps({
                            'step': steps, 'reason': 'lock_lost_reset',
                            'discarded_action': config.ACTION_NAMES[action],
                            'episode_reward': episode_reward, 'episode_steps': episode_steps,
                            'elapsed_seconds': time.perf_counter() - run_started}) + '\n')
                    print('Lock lost: enabling protection and resetting encounter.', flush=True)
                    # reset_encounter owns stealth/invincibility ON -> full reset
                    # -> OFF. reset() also clears all temporal observation history.
                    state = reset()
                    previous_defense_release = None
                    episode_reward = episode_steps = 0
                    done = False
                    if args.max_seconds and time.perf_counter() - run_started >= args.max_seconds:
                        break
                    continue
                except RuntimeError as exc:
                    if not scene_lost(exc) or args.boss_route is None:
                        raise
                    agent.buffer.truncate_path(value)
                    with (output / 'truncations.jsonl').open('a', encoding='utf-8') as truncation_log:
                        truncation_log.write(json.dumps({
                            'step': steps, 'reason': 'boss_scene_recovery',
                            'discarded_action': config.ACTION_NAMES[action],
                            'episode_reward': episode_reward, 'episode_steps': episode_steps}) + '\n')
                    if boss_profile_changed(exc):
                        state = history.reset(recover_changed_boss('step_boss_profile_changed'))
                    else:
                        recover_boss('step_scene_lost')
                        state = reset(after_recovery=True)
                    previous_defense_release = None
                    episode_reward = episode_steps = 0
                    done = False
                    continue
                env_finished = time.perf_counter()
                next_state = history.append(next_state, action)
                if args.observation_mode == 'memory':
                    info['memory_observation'] = memory_info
                    info['next_memory_observation'] = observer.last_memory_info.copy()
                if args.observation_mode == 'visual-animation':
                    next_state, next_animation_info = with_boss_animation(
                        next_state, env.state_provider, terminal=done)
                    info['animation_observation'] = animation_info
                    info['next_animation_observation'] = next_animation_info
                    info['timing']['animation_sample_ms'] = animation_sample_ms
                durations = {'policy_ms': (policy_finished - policy_started) * 1000,
                             'env_step_ms': (env_finished - policy_finished) * 1000,
                             'decision_cycle_ms': (time.perf_counter() - cycle_started) * 1000}
                current_capture_end = observer.last_pose_info.get('capture_end')
                current_observation_end = observer.last_pose_info.get('observation_end')
                if previous_capture_end is not None:
                    durations['frame_to_input_ms'] = (info['timing']['action_start'] - previous_capture_end) * 1000
                    if current_capture_end is not None:
                        durations['frame_to_next_frame_ms'] = (current_capture_end - previous_capture_end) * 1000
                if current_capture_end is not None and current_observation_end is not None:
                    durations['capture_to_observation_ms'] = (current_observation_end - current_capture_end) * 1000
                if previous_cycle_end is not None:
                    durations['cycle_start_gap_ms'] = (cycle_started - previous_cycle_end) * 1000
                if 'neutral_wait_actual_seconds' in info['timing']:
                    durations['neutral_wait_ms'] = info['timing']['neutral_wait_actual_seconds'] * 1000
                defense_events = [event for event in info['timing'].get('input_events', [])
                                  if event['key'] == 'M']
                press = next((event['time'] for event in defense_events
                              if event['event'] == 'down'), None)
                release = next((event['time'] for event in defense_events
                                if event['event'] == 'up' and (press is None or event['time'] >= press)), None)
                if action == config.ACTION_NAMES.index('defense') and press is not None:
                    if release is not None:
                        durations['defense_hold_ms'] = (release - press) * 1000
                    if previous_defense_release is not None:
                        durations['defense_release_to_next_press_ms'] = (
                            press - previous_defense_release) * 1000
                    previous_defense_release = release
                else:
                    previous_defense_release = None
                info['timing'].update(durations)
                for key, value_ms in durations.items():
                    latency[key].append(value_ms)
                agent.store_experience(state, action, reward, value, log_prob, done, next_state)
                steps += 1
                episode_steps += 1
                episode_reward += reward
                reward_window += reward
                reward_window_steps += 1
                last_step_info = info
                actions[config.ACTION_NAMES[action]] += 1
                recent_actions.append(config.ACTION_NAMES[action])
                pose_valid += int(observer.last_pose_info['valid'])
                pose_total += 1
                log.write(json.dumps({'step': steps, 'action': config.ACTION_NAMES[action],
                                     'reward': reward, 'learning_reward': reward * reward_scale,
                                     'done': done, 'value': value, 'log_prob': log_prob,
                                     'elapsed_seconds': time.perf_counter() - run_started,
                                     'pose': observer.last_pose_info, 'info': info}) + '\n')
                log.flush()
                state = next_state
                previous_cycle_end = time.perf_counter()
                limit = bool((args.max_steps and steps >= args.max_steps) or
                             (args.max_seconds and time.perf_counter() - run_started >= args.max_seconds))
                final_episode = done and episodes + 1 >= args.episodes
                reset_after_update = False
                recover_after_update = None
                if agent.buffer.full or limit or final_episode:
                    # Finish this rollout at its pre-protection state. A living
                    # forced reset is a truncation, so retain the value bootstrap.
                    agent.finish_episode(0. if done else agent.value(state))
                    control.check()
                    def record_update_protection(reason, **details):
                        with (output / 'update_protection.jsonl').open('a', encoding='utf-8') as protection_log:
                            protection_log.write(json.dumps({'step': steps, 't': time.perf_counter(),
                                                             'reason': reason, **details}) + '\n')
                    with reset_protection(record_update_protection):
                        # Keep the game running under trainer protection. Esc is
                        # a toggle with no verified menu state; it can leave the
                        # camera update loop paused during the following reset.
                        record_update_protection('update_started_without_menu')
                        update_started = time.perf_counter()
                        agent.update()
                        update_seconds += time.perf_counter() - update_started
                        updates += 1
                        recent_neutral_ratio = (recent_actions.count('neutral') / len(recent_actions)
                                                if recent_actions else 0.)
                        print(f'UPDATE {updates}: {agent.last_update_metrics}; '
                              f'neutral_recent_{len(recent_actions)}={recent_neutral_ratio:.1%}',
                              flush=True)
                        agent.save_model(episodes)
                        control.check()
                        record_update_protection('update_finished_without_menu')
                        if not limit and not final_episode:
                            # The outer scope owns both trainer toggles throughout
                            # update and reset; the reset must not toggle them again.
                            print('Update complete. Resetting encounter under protection.', flush=True)
                            try:
                                state = reset(externally_protected=True, allow_recovery=False)
                                reset_after_update = True
                            except RuntimeError as exc:
                                if args.boss_route is None:
                                    raise
                                reason = waited_recovery_reason(exc)
                                if boss_profile_changed(exc):
                                    recover_after_update = 'boss_profile_changed'
                                elif reason is not None:
                                    recover_after_update = reason
                                elif scene_lost(exc):
                                    recover_after_update = 'update_boss_missing'
                                else:
                                    raise
                    if recover_after_update is not None:
                        # Menu navigation needs ordinary gameplay after the
                        # trainer protection scope has restored its baseline.
                        if recover_after_update == 'boss_profile_changed':
                            state = history.reset(recover_changed_boss('update_boss_profile_changed'))
                        elif recover_after_update in ('camera_request_failed', 'lock_acquisition_failed',
                                                     'reset_failed'):
                            recover_after_wait(recover_after_update)
                            state = reset(after_recovery=True)
                        else:
                            recover_boss(recover_after_update)
                            state = reset(after_recovery=True)
                        reset_after_update = True
                    elif reset_after_update:
                        # Establish observation/reward baseline AFTER protection
                        # is removed, without another teleport or trainer toggle.
                        state = history.reset(env.reset(restart_game=False))
                if steps % 8 == 0 or done:
                    print_step_reward(info)
                if done:
                    agent.log_episode_metrics(episodes, episode_reward, episode_steps,
                                              episode_reward / max(episode_steps, 1))
                    episodes += 1
                    episode_reward = episode_steps = 0
                    if not reset_after_update and not limit and episodes < args.episodes:
                        state, done = reset(), False
                if reset_after_update:
                    # Never carry episode totals or terminal state over a forced
                    # update reset; the updated buffer is already empty.
                    if not done:
                        with (output / 'truncations.jsonl').open('a', encoding='utf-8') as truncation_log:
                            truncation_log.write(json.dumps({'step': steps, 'reason': 'update_reset',
                                                             'episode_reward': episode_reward,
                                                             'episode_steps': episode_steps}) + '\n')
                    episode_reward = episode_steps = 0
                    done = False
                if info['emergency_break']:
                    raise RuntimeError('Environment emergency break')
                if limit:
                    break
        status = 'completed'
    except KeyboardInterrupt as exc:
        status, error = 'stopped', str(exc)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        import traceback
        (output / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    finally:
        if last_step_info is not None:
            print_step_reward(last_step_info)
        for key in ('J', 'M', 'LSHIFT', 'SPACE', 'A', 'D', 'S', 'ESC'):
            try:
                directkeys.ReleaseKey(directkeys.dk[key])
            except OSError as exc:
                print(f'Could not release {key} during cleanup: {exc}', flush=True)
        if env is not None:
            if steps and status != 'failed':
                agent.save_model(episodes)
            env.close()
        agent.close_writer()
        elapsed = time.perf_counter() - run_started if run_started is not None else 0.
        timing_summary = {key: {'count': len(values), 'mean': float(np.mean(values)),
                                'std': float(np.std(values)),
                                'p50': float(np.percentile(values, 50)),
                                'p95': float(np.percentile(values, 95)),
                                'max': max(values)}
                          for key, values in latency.items() if values}
        summary = {'history_frames': args.history_frames, 'algorithm': name.lower().split()[-1],
                   'observation_mode': args.observation_mode,
                   'animation_missing_decisions': animation_missing,
                   'hyperparameters': agent.hyperparameters,
                   'posture_reward_enabled': not args.disable_posture_reward,
                   'max_seconds': args.max_seconds, 'startup_stealth': 'on',
                   'elapsed_seconds': elapsed, 'effective_steps_per_second': steps / elapsed if elapsed else 0.,
                   'reset_seconds': reset_seconds, 'update_seconds': update_seconds,
                   'latency_ms': timing_summary, 'status': status, 'error': error, 'encoder': args.encoder,
                   'action_hold_seconds': hold_profile,
                   'neutral_wait_seconds': getattr(args, 'neutral_wait', config.NEUTRAL_WAIT_SECONDS),
                   'steps': steps, 'completed_episodes': episodes, 'resets': resets, 'updates': updates,
                   'actions': dict(actions),
                   'neutral_action_ratio': actions['neutral'] / steps if steps else 0.,
                   'neutral_recent_512_ratio': (recent_actions.count('neutral') / len(recent_actions)
                                                if recent_actions else 0.),
                   'pose_valid': pose_valid, 'pose_total': pose_total,
                   'model_directory': agent.current_session_dir,
                   'menu_left_open': control.menu_opened if control else False,
                   'last_update': getattr(agent, 'last_update_metrics', None)}
        report = getattr(env.state_provider, 'last_reset_report', None) if env is not None else None
        if isinstance(report, dict):
            summary['last_reset'] = report
        (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'END status={status} steps={steps} episodes={episodes} '
              f'resets={resets} updates={updates}', flush=True)
        if error:
            brief_error = error.split(' Last check:', 1)[0].replace('\n', ' ')
            print(f'REASON: {brief_error[:240]}', flush=True)
        print(f'Report: {output / "summary.json"}', flush=True)
        if (output / 'last_reset.json').exists():
            print(f'Last reset/check: {output / "last_reset.json"}', flush=True)
        if (output / 'error.txt').exists():
            print(f'Traceback: {output / "error.txt"}', flush=True)
    return 0 if status in ('passed', 'completed') else 1
