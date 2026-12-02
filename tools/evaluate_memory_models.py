"""Interleaved first-life evaluation of five frozen four-frame memory models.

Run from the project root. F8 or logs/STOP_EVAL stops after the current input.
The first reset adopts trainer stealth and invincibility already ON;
subsequent resets expect both OFF. Results are saved after every attempt.
"""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.algorithm.action_guard import ActionGuard
from src.algorithm.battle_video import BattleVideoRecorder
from src.algorithm.combat_evaluation import BattleMetrics, summarize
from src.algorithm.dqn.dqn import DQN
from src.algorithm.ppo.ppo import PPO
from src.env.actions import ActionManager
from src.env.env_core import SekiroEnv
from src.env.memory_observation import MemoryObservationManager
from src.env.memory_state import MemoryStateProvider
from src.env.observation import ObservationManager
from src.temporal_observation import TemporalMemoryObservation


DEFAULT_MODELS = {
    'ppo': ('ppo', 'evaluation_20261202/ppo.pth'),
    'dqn': ('dqn', 'evaluation_20261202/dqn.pth'),
    'bc': ('ppo', 'evaluation_20261202/bc.pth'),
    'bc_ppo': ('ppo', 'evaluation_20261202/bc_ppo.pth'),
    'bc_dqn': ('dqn', 'evaluation_20261202/bc_dqn.pth'),
}


def rotated_order(models, round_number):
    shift = (round_number - 1) % len(models)
    return models[shift:] + models[:shift]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=10)
    parser.add_argument('--combat-seconds', type=float, default=60.0)
    parser.add_argument('--no-time-limit', action='store_true',
                        help='Keep each battle running until an event endpoint')
    parser.add_argument('--record-video', action='store_true',
                        help='Record a separate H.264 MP4 for every combat attempt')
    parser.add_argument('--video-fps', type=int, default=30)
    parser.add_argument('--video-width', type=int, default=1280)
    parser.add_argument('--models', nargs='+', choices=tuple(DEFAULT_MODELS),
                        default=list(DEFAULT_MODELS), help='Subset, in initial play order')
    parser.add_argument('--max-technical-interruptions', type=int, default=15)
    parser.add_argument('--auto-start', action='store_true',
                        help='Focus Sekiro and start after a countdown; otherwise wait for T')
    parser.add_argument('--countdown', type=int, default=5)
    parser.add_argument('--output-dir', type=Path)
    for name in DEFAULT_MODELS:
        parser.add_argument('--' + name.replace('_', '-'), type=Path,
                            help=f'Frozen {name} checkpoint override')
    args = parser.parse_args(argv)
    if args.rounds < 1 or (not args.no_time_limit and
                           (not math.isfinite(args.combat_seconds) or args.combat_seconds <= 0)):
        parser.error('--rounds must be positive and --combat-seconds must be finite and positive')
    if args.no_time_limit:
        args.combat_seconds = None
    if not 1 <= args.video_fps <= 60 or args.video_width < 320 or args.video_width % 2:
        parser.error('--video-fps must be 1..60 and --video-width even and >= 320')
    if args.record_video:
        import shutil
        if shutil.which('ffmpeg') is None:
            parser.error('ffmpeg is required for --record-video')
    if args.max_technical_interruptions < 0 or not 0 <= args.countdown <= 60:
        parser.error('Invalid technical interruption limit or countdown')
    if len(set(args.models)) != len(args.models):
        parser.error('--models may not contain duplicates')
    args.checkpoints = {}
    for name in args.models:
        override = getattr(args, name)
        path = (override if override is not None else ROOT / DEFAULT_MODELS[name][1]).resolve()
        if not path.is_file():
            parser.error(f'Missing {name} checkpoint: {path}')
        args.checkpoints[name] = path
    return args


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def write_csv_files(output, battles, models, summary):
    fields = ('model', 'round', 'attempt', 'end_reason', 'duration_seconds', 'steps',
              'first_player_damage_seconds', 'first_boss_damage_seconds',
              'first_damage_side', 'boss_hp_at_first_life_end_pct',
              'boss_hp_at_time_limit_pct', 'boss_hp_at_end_pct', 'boss_min_hp_pct',
              'boss_peak_posture_pct', 'boss_cumulative_damage_pct',
              'player_cumulative_damage_pct', 'player_peak_posture_pct',
              'perfect_deflects', 'boss_refill_count', 'action_rewrites',
              'action_rewrite_pct', 'video_path')
    with (output / 'battles.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for battle in battles:
            writer.writerow({field: battle.get(field) for field in fields})
    aggregate_fields = ('model', 'completed_battles', 'technical_interruptions',
                        'first_player_damage_events', 'first_player_damage_battle_pct',
                        'first_player_damage_median_seconds',
                        'first_boss_damage_events', 'first_boss_damage_battle_pct',
                        'first_boss_damage_median_seconds',
                        'median_boss_hp_at_first_life_end_pct',
                        'median_boss_hp_at_time_limit_pct', 'median_boss_peak_posture_pct',
                        'median_boss_cumulative_damage_pct', 'median_boss_min_hp_pct',
                        'median_player_cumulative_damage_pct',
                        'median_player_peak_posture_pct', 'median_duration_seconds',
                        'perfect_deflect_total', 'perfect_deflect_battles',
                        'perfect_deflect_battle_pct', 'boss_refill_battles',
                        'boss_refill_battle_pct', 'boss_damage_pct_per_second',
                        'action_rewrite_pct', 'end_reasons', 'first_damage_side',
                        'executed_action_pct')
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=aggregate_fields)
        writer.writeheader()
        for model in models:
            row = summary[model]
            flattened = {'model': model, **row,
                         'first_player_damage_events': row['first_player_damage']['events'],
                         'first_player_damage_battle_pct': row['first_player_damage']['battle_pct'],
                         'first_player_damage_median_seconds': row['first_player_damage']['median_seconds'],
                         'first_boss_damage_events': row['first_boss_damage']['events'],
                         'first_boss_damage_battle_pct': row['first_boss_damage']['battle_pct'],
                         'first_boss_damage_median_seconds': row['first_boss_damage']['median_seconds'],
                         'end_reasons': json.dumps(row['end_reasons']),
                         'first_damage_side': json.dumps(row['first_damage_side']),
                         'executed_action_pct': json.dumps(row['executed_action_pct'])}
            writer.writerow({field: flattened.get(field) for field in aggregate_fields})


def check_stop():
    import win32api
    if win32api.GetAsyncKeyState(0x77) & 0x8001 or (ROOT / 'logs' / 'STOP_EVAL').exists():
        raise KeyboardInterrupt('F8 or logs/STOP_EVAL')


def require_ready_state(provider, state):
    from src.memory_reset import EncounterReset
    import win32gui
    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle or win32gui.GetForegroundWindow() != handle:
        raise RuntimeError('Sekiro lost foreground before the first decision')
    fresh = provider.read()
    if EncounterReset.identity(fresh) != EncounterReset.identity(state):
        raise RuntimeError('Actor identity changed after reset')
    provider.ensure_locked(allow_restore=False)
    for role in ('player', 'boss'):
        actor = fresh[role]
        if actor['hp'] != actor['max_hp']:
            raise RuntimeError(f'{role} is not at full HP at battle start')
    return fresh


def run_battle(env, observer, provider, agent, name, round_number, attempt,
               *, startup_protected, combat_seconds, step_stream,
               video_path=None, video_fps=30, video_width=1280):
    import win32gui
    env.game_controller.focus_game()
    env.game_controller.set_paused(False)
    env.reset(startup_protected=startup_protected)
    initial = require_ready_state(provider, env.combat_state)
    history = TemporalMemoryObservation(4, config.ACTION_SIZE)
    state = history.reset(observer.get_combat_state(initial))
    guard = ActionGuard()
    metrics = BattleMetrics(initial, model=name, round_number=round_number,
                            attempt=attempt, time_limit=combat_seconds)
    handle = win32gui.FindWindow(None, 'Sekiro')
    recorder = (BattleVideoRecorder(video_path, frame_source=ObservationManager().get_client_frame,
                                    fps=video_fps, width=video_width).start()
                if video_path is not None else None)
    recording = None
    try:
        result = _play_battle(env, observer, agent, name, round_number, attempt,
                              history, state, guard, metrics, handle, step_stream, recorder)
    finally:
        if recorder is not None:
            recording = recorder.stop()
    if recording is not None:
        result['video'] = recording
        result['video_path'] = recording['path']
    return result


def _play_battle(env, observer, agent, name, round_number, attempt,
                 history, state, guard, metrics, handle, step_stream, recorder):
    import win32gui
    while True:
        check_stop()
        if recorder is not None:
            recorder.check()
        env.handle_pause()  # Any user pause is excluded from measured combat time.
        if win32gui.GetForegroundWindow() != handle:
            raise RuntimeError('Sekiro lost foreground during combat')
        cycle_start = time.perf_counter()
        state = history.refresh(observer.get_screen_state())
        proposed = agent.action(state)  # PPO/BC argmax; DQN greedy Q, no exploration.
        action = guard.resolve(proposed, time.perf_counter())
        next_state, reward, done, info = env.step(action)
        if recorder is not None:
            recorder.check()
        if win32gui.GetForegroundWindow() != handle:
            raise RuntimeError('Sekiro lost foreground during action settlement')
        duration = time.perf_counter() - cycle_start
        reason = metrics.observe(info, proposed_action=config.ACTION_NAMES[proposed],
                                 executed_action=config.ACTION_NAMES[action],
                                 duration_seconds=duration)
        observed = info['combat_state']
        step_stream.write(json.dumps({
            'model': name, 'round': round_number, 'attempt': attempt,
            'step': metrics.steps, 'effective_seconds': metrics.elapsed_seconds,
            'proposed_action': config.ACTION_NAMES[proposed],
            'executed_action': config.ACTION_NAMES[action],
            'player_hp_pre_refill': observed['player']['hp'],
            'boss_hp_pre_refill': observed['boss']['hp'],
            'player_posture': observed['player']['posture'],
            'boss_posture': observed['boss']['posture'],
            'player_refilled': info['player_refilled'],
            'boss_refilled': info['boss_refilled'],
            'perfect_deflect_entered': info['reward_components']['perfect_deflect'] > 0,
            'boss_animation': info['reward_animation'],
            'reward': reward, 'terminal_reason': reason,
        }, ensure_ascii=False) + '\n')
        step_stream.flush()
        if reason:
            return metrics.result()
        state = history.append(next_state, action)


def main(argv=None):
    args = parse_args(argv)
    config.set_testing_mode()
    default_group = 'memory_4_video' if args.record_video else 'memory_4'
    output = (args.output_dir or ROOT / 'logs' / 'evaluations' / default_group /
              datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = {'models': {name: {'algorithm': DEFAULT_MODELS[name][0],
                             'checkpoint': str(args.checkpoints[name]),
                             'sha256': checkpoint_sha256(args.checkpoints[name])}
                       for name in args.models},
            'rounds': args.rounds, 'combat_seconds': args.combat_seconds,
            'video': ({'fps': args.video_fps, 'width': args.video_width,
                       'codec': 'libx264', 'profile': 'baseline',
                       'pixel_format': 'yuv420p', 'faststart': True}
                      if args.record_video else None),
            'startup_stealth': 'on',
            'action_guard': {'minimum_key_gap_seconds': 0.25,
                             'repeat_gap_seconds': 0.4},
            'phase_completion_detection': ('Only an explicit phase_complete event or a '
                                           'non-refilled Boss HP of zero is accepted; current '
                                           'memory environment has no phase transition flag.'),
            'time_measurement': ('Sum of decision cycles, including policy and action settlement; '
                                 'reset, countdown, and user pause are excluded.'),
            'technical_retries': args.max_technical_interruptions,
            'created_at': datetime.now().isoformat()}
    write_json(output / 'config.json', spec)
    agents = {}
    env = None
    battles, attempts = [], []
    status = 'incomplete'
    fatal_error = None
    first_reset = True
    try:
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        for name in args.models:
            algorithm = DEFAULT_MODELS[name][0]
            cls = PPO if algorithm == 'ppo' else DQN
            kwargs = {'validate_training_spec': False} if algorithm == 'ppo' else {}
            agents[name] = cls(config.WIDTH, config.HEIGHT, config.ACTION_SIZE,
                               str(output / 'agent_models' / name),
                               str(output / 'agent_logs' / name),
                               specific_model=str(args.checkpoints[name]),
                               history_frames=4, observation_mode='memory', **kwargs)
        provider = MemoryStateProvider()
        observer = MemoryObservationManager(provider)
        observer.warmup()
        env = SekiroEnv(state_provider=provider, observation_manager=observer,
                        action_manager=ActionManager())
        print('Trainer startup required: hotkeys enabled, stealth ON, '
              'invincibility ON. The first reset turns both OFF.', flush=True)
        if args.auto_start:
            env.game_controller.focus_game()
            for remaining in range(args.countdown, 0, -1):
                print(f'Starting evaluation in {remaining}...', flush=True)
                time.sleep(1)
            env.game_controller.set_paused(False)
        else:
            print('Focus Sekiro and press T to begin evaluation.', flush=True)
            env.handle_pause()

        with (output / 'attempts.jsonl').open('a', encoding='utf-8') as attempt_stream, \
             (output / 'battles.jsonl').open('a', encoding='utf-8') as battle_stream, \
             (output / 'step_events.jsonl').open('a', encoding='utf-8') as step_stream:
            attempt_number = 0
            for round_number in range(1, args.rounds + 1):
                order = rotated_order(args.models, round_number)
                print(f'Round {round_number}/{args.rounds}: {", ".join(order)}', flush=True)
                for name in order:
                    while True:
                        check_stop()
                        attempt_number += 1
                        started = time.perf_counter()
                        was_first = first_reset
                        video_path = (output / 'videos' /
                                      f'round_{round_number:02d}_{name}_attempt_{attempt_number:04d}.mp4'
                                      if args.record_video else None)
                        try:
                            # Once the first reset is entered, protection state is
                            # expected to be OFF. If it fails, stop instead of
                            # guessing whether the hotkeys toggled successfully.
                            first_reset = False
                            result = run_battle(env, observer, provider, agents[name], name,
                                                round_number, attempt_number,
                                                startup_protected=was_first,
                                                combat_seconds=args.combat_seconds,
                                                step_stream=step_stream,
                                                video_path=video_path,
                                                video_fps=args.video_fps,
                                                video_width=args.video_width)
                        except KeyboardInterrupt:
                            raise
                        except (OSError, RuntimeError, ValueError) as exc:
                            detail = {'model': name, 'round': round_number,
                                      'attempt': attempt_number,
                                      'status': 'technical_interruption',
                                      'error': f'{type(exc).__name__}: {exc}',
                                      'wall_seconds': time.perf_counter() - started}
                            if video_path is not None and video_path.is_file():
                                detail['video'] = str(video_path)
                            attempts.append(detail)
                            attempt_stream.write(json.dumps(detail, ensure_ascii=False) + '\n')
                            attempt_stream.flush()
                            print(f'Technical interruption: {name}: {detail["error"]}', flush=True)
                            write_json(output / 'summary.json',
                                       {'status': 'incomplete', 'models': summarize(
                                           battles, attempts, args.models)})
                            if ((was_first and env.combat_state is None) or
                                    'Trainer cleanup failed' in str(exc) or
                                    sum(row['status'] == 'technical_interruption'
                                        for row in attempts) > args.max_technical_interruptions):
                                raise RuntimeError('Evaluation stopped after unsafe or repeated '
                                                   'technical interruption') from exc
                            continue
                        battles.append(result)
                        battle_stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                        battle_stream.flush()
                        attempts.append({'model': name, 'round': round_number,
                                         'attempt': attempt_number, 'status': 'completed',
                                         'end_reason': result['end_reason']})
                        attempt_stream.write(json.dumps(attempts[-1]) + '\n')
                        attempt_stream.flush()
                        print(f'{name} round {round_number}: {result["end_reason"]}, '
                              f'{result["duration_seconds"]:.1f}s, Boss damage '
                              f'{result["boss_cumulative_damage_pct"]:.1f}%', flush=True)
                        summary = summarize(battles, attempts, args.models)
                        write_json(output / 'summary.json',
                                   {'status': 'running', 'models': summary})
                        write_csv_files(output, battles, args.models, summary)
                        break
        status = 'completed'
    except KeyboardInterrupt as exc:
        status = 'stopped'
        print(f'Evaluation stopped: {exc}', flush=True)
    except BaseException as exc:
        status = 'failed'
        fatal_error = f'{type(exc).__name__}: {exc}'
        print(f'Evaluation failed: {type(exc).__name__}: {exc}', flush=True)
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except (OSError, RuntimeError) as exc:
                status = 'failed'
                fatal_error = f'Cleanup: {type(exc).__name__}: {exc}'
        for agent in agents.values():
            try:
                agent.close_writer()
            except (OSError, RuntimeError) as exc:
                status = 'failed'
                fatal_error = f'Cleanup: {type(exc).__name__}: {exc}'
        summary = summarize(battles, attempts, args.models)
        write_json(output / 'summary.json',
                   {'status': status, 'models': summary,
                    'error': fatal_error,
                    'completed_battles': len(battles),
                    'technical_interruptions': sum(row['status'] == 'technical_interruption'
                                                   for row in attempts),
                    'config': str(output / 'config.json')})
        write_csv_files(output, battles, args.models, summary)
        print(f'Report: {output / "summary.json"}', flush=True)
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
