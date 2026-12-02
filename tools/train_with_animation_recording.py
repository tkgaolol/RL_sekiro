"""Run PPO training or evaluation while recording Boss animation IDs and video.

Only the PPO trainer controls inputs, resets, HP, and posture. This recorder opens
the game with read-only memory access and captures the Sekiro client window.
Training arguments after the recorder options are forwarded to PPO unchanged.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import win32gui
import win32process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.env.observation import ObservationManager
from src.memory_reader import SekiroMemoryReader



ANIMATION_FIELDS = ('elapsed_ms', 'timestamp_utc', 'status', 'animation_id',
                    'play_time', 'player_animation_id', 'player_play_time',
                    'binding_epoch', 'message')
FRAME_FIELDS = ('frame', 'video_ms', 'capture_ms', 'status', 'animation_id',
                'animation_age_ms', 'player_animation_id')


def elapsed_ms(now_ns, start_ns):
    return round((now_ns - start_ns) / 1e6, 3)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def make_segments(animation_path, output_path, id_field='animation_id'):
    """Summarize consecutive identical IDs for quick video lookup."""
    counts = Counter()
    segments = 0
    current = None
    with animation_path.open(newline='', encoding='utf-8') as source, \
            output_path.open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=('animation_id', 'start_ms',
                          'end_ms', 'samples', 'start_video_seconds'))
        writer.writeheader()
        for row in csv.DictReader(source):
            if row['status'] != 'ok':
                if current is not None:
                    writer.writerow(current)
                    segments += 1
                    current = None
                continue
            if not row.get(id_field):
                if current is not None:
                    writer.writerow(current)
                    segments += 1
                    current = None
                continue
            animation_id = int(row[id_field])
            counts[animation_id] += 1
            if current is not None and current['animation_id'] != animation_id:
                writer.writerow(current)
                segments += 1
                current = None
            if current is None:
                current = {'animation_id': animation_id,
                           'start_ms': row['elapsed_ms'],
                           'end_ms': row['elapsed_ms'], 'samples': 0,
                           'start_video_seconds': round(float(row['elapsed_ms']) / 1000, 3)}
            current['end_ms'] = row['elapsed_ms']
            current['samples'] += 1
        if current is not None:
            writer.writerow(current)
            segments += 1
    return counts, segments


def make_id_index(animation_path, frame_path, output_path):
    first_sample = {}
    counts = Counter()
    first_frame = {}
    with animation_path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['status'] == 'ok':
                animation_id = int(row['animation_id'])
                counts[animation_id] += 1
                first_sample.setdefault(animation_id, row['elapsed_ms'])
    with frame_path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['status'] == 'ok' and row['animation_id']:
                first_frame.setdefault(int(row['animation_id']), row['video_ms'])
    with output_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('animation_id', 'samples',
                                'first_sample_ms', 'first_video_seconds'))
        writer.writeheader()
        for animation_id in sorted(counts, key=lambda value: float(first_sample[value])):
            video_ms = first_frame.get(animation_id)
            writer.writerow({'animation_id': animation_id, 'samples': counts[animation_id],
                             'first_sample_ms': first_sample[animation_id],
                             'first_video_seconds': (round(float(video_ms) / 1000, 3)
                                                     if video_ms is not None else '')})
    return counts, sum(animation_id not in first_frame for animation_id in counts)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-output', type=Path,
                        help='Recording directory; default logs/training_recordings/<timestamp>')
    parser.add_argument('--record-sample-ms', type=int, default=20,
                        help='Animation sampling interval (default: 20 ms)')
    parser.add_argument('--record-fps', type=int, default=30,
                        help='Video frames per second (default: 30)')
    parser.add_argument('--record-width', type=int, default=1280,
                        help='Video width; height preserves client aspect ratio (default: 1280)')
    parser.add_argument('--evaluate', action='store_true',
                        help='Run PPO testing and write synchronized step events')
    args, training_args = parser.parse_known_args()
    if training_args[:1] == ['--']:
        training_args = training_args[1:]
    if not 5 <= args.record_sample_ms <= 1000:
        parser.error('--record-sample-ms must be 5..1000')
    if not 1 <= args.record_fps <= 60:
        parser.error('--record-fps must be 1..60')
    if args.record_width < 320 or args.record_width % 2:
        parser.error('--record-width must be even and at least 320')
    return args, training_args


def training_stop_file(training_args, output):
    for index, arg in enumerate(training_args):
        if arg == '--stop-file' and index + 1 < len(training_args):
            return Path(training_args[index + 1])
        if arg.startswith('--stop-file='):
            return Path(arg.split('=', 1)[1])
    stop_file = output / 'STOP_TRAINING'
    training_args.extend(('--stop-file', str(stop_file)))
    return stop_file


def main():
    args, training_args = parse_args()
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('ffmpeg is required on PATH')
    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle or win32gui.IsIconic(handle):
        raise RuntimeError('Sekiro must be open and unminimized before recording')
    _, _, client_w, client_h = win32gui.GetClientRect(handle)
    if client_w < 320 or client_h < 240:
        raise RuntimeError('Sekiro client area is not ready')
    width = args.record_width
    height = max(2, round(client_h * width / client_w / 2) * 2)
    output = (args.record_output or ROOT / 'logs' /
              ('evaluation_recordings' if args.evaluate else 'training_recordings') /
              f'{datetime.now():%Y%m%d_%H%M%S}').resolve()
    output.mkdir(parents=True, exist_ok=False)
    stop_file = None if args.evaluate else training_stop_file(training_args, output)
    if args.evaluate:
        training_args.extend(('--event-log', str(output / 'events.jsonl'),
                              '--auto-start'))
    start_ns = time.perf_counter_ns()
    stop = threading.Event()
    errors = []
    status_counts = Counter()
    frame_counts = Counter()
    latest_lock = threading.Lock()
    latest = {'animation_id': None, 'player_animation_id': None,
              'sample_ns': None}

    def signal_error(message):
        errors.append(message)
        stop.set()
        if stop_file is not None:
            # Let PPO finish its current step and save normally through LiveControl.
            try:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.write_text('Recording failed: ' + message, encoding='utf-8')
            except OSError as exc:
                errors.append(f'Could not signal PPO stop: {exc}')

    def active():
        return (win32gui.IsWindow(handle) and not win32gui.IsIconic(handle)
                and win32gui.GetForegroundWindow() == handle)

    def sample_loop():
        reader = None
        boss_address = player_address = None
        binding_epoch = 0
        next_bind = 0.
        next_sample = time.perf_counter()
        try:
            with (output / 'animations.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=ANIMATION_FIELDS)
                writer.writeheader()
                while not stop.is_set():
                    at_ns = time.perf_counter_ns()
                    row = {'elapsed_ms': elapsed_ms(at_ns, start_ns),
                           'timestamp_utc': utc_now(), 'status': 'focus_off',
                           'binding_epoch': binding_epoch}
                    if active():
                        row['status'] = 'unbound'
                        try:
                            if reader is None:
                                _, pid = win32process.GetWindowThreadProcessId(handle)
                                reader = SekiroMemoryReader(pid)
                                next_bind = 0.
                            if time.perf_counter() >= next_bind:
                                try:
                                    combat = reader.read_combat(
                                        config.MEMORY_BOSS_MAX_HP,
                                        config.MEMORY_BOSS_MAX_POSTURE)
                                    new_boss = int(combat['boss']['character_address'], 16)
                                    new_player = int(combat['player']['character_address'], 16)
                                    if (new_boss, new_player) != (boss_address, player_address):
                                        binding_epoch += 1
                                    boss_address, player_address = new_boss, new_player
                                    next_bind = time.perf_counter() + .5
                                except (OSError, RuntimeError, ValueError) as exc:
                                    boss_address = player_address = None
                                    reader._bound_boss_character = None
                                    next_bind = time.perf_counter() + .25
                                    row['message'] = f'{type(exc).__name__}: {exc}'
                            if boss_address is not None:
                                boss = reader.read_character_animation(boss_address)
                                try:
                                    player = reader.read_character_animation(player_address)
                                except (OSError, RuntimeError, ValueError) as exc:
                                    player = None
                                    row['message'] = f'Player animation: {type(exc).__name__}: {exc}'
                                at_ns = time.perf_counter_ns()
                                row.update(elapsed_ms=elapsed_ms(at_ns, start_ns),
                                           timestamp_utc=utc_now(), status='ok',
                                           binding_epoch=binding_epoch,
                                           animation_id=boss['animation_id'],
                                           play_time=round(boss['play_time'], 6),
                                           player_animation_id=(player['animation_id']
                                                                if player else ''),
                                           player_play_time=(round(player['play_time'], 6)
                                                             if player else ''))
                                with latest_lock:
                                    latest.update(animation_id=boss['animation_id'],
                                                  player_animation_id=(player['animation_id']
                                                                       if player else None),
                                                  sample_ns=at_ns)
                        except (OSError, RuntimeError, ValueError) as exc:
                            row.update(status='read_error',
                                       message=f'{type(exc).__name__}: {exc}')
                            boss_address = player_address = None
                            next_bind = time.perf_counter() + .1
                    if row['status'] != 'ok':
                        with latest_lock:
                            latest.update(animation_id=None, player_animation_id=None,
                                          sample_ns=None)
                    writer.writerow(row)
                    status_counts[row['status']] += 1
                    if sum(status_counts.values()) % 50 == 0:
                        stream.flush()
                    next_sample += args.record_sample_ms / 1000
                    stop.wait(max(0, next_sample - time.perf_counter()))
                    if next_sample < time.perf_counter() - args.record_sample_ms / 1000:
                        next_sample = time.perf_counter()
                stream.flush()
        except Exception as exc:
            signal_error(f'Animation sampler: {type(exc).__name__}: {exc}')
        finally:
            if reader is not None:
                reader.close()

    def draw_label(frame, frame_index, animation_id, player_id, age_ms):
        width_px = min(430, frame.shape[1] - 8)
        x = max(4, frame.shape[1] - width_px - 8)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, 6), (x + width_px, 59), (0, 0, 0), -1)
        cv2.addWeighted(overlay, .65, frame, .35, 0, frame)
        label = f'Boss animation ID: {animation_id if animation_id is not None else "--"}'
        if age_ms is not None:
            label += f' ({age_ms:.0f} ms old)'
        cv2.putText(frame, label, (x + 8, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    .57, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f'Video: {frame_index / args.record_fps:.2f} s',
                    (x + 8, 50), cv2.FONT_HERSHEY_SIMPLEX, .57,
                    (255, 255, 255), 1, cv2.LINE_AA)
        player_label = (f'Player animation ID: '
                        f'{player_id if player_id is not None else "--"}')
        player_width = min(390, frame.shape[1] - 8)
        player_overlay = frame.copy()
        cv2.rectangle(player_overlay, (8, 6), (8 + player_width, 36),
                      (0, 0, 0), -1)
        cv2.addWeighted(player_overlay, .65, frame, .35, 0, frame)
        cv2.putText(frame, player_label, (16, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    .57, (255, 255, 255), 1, cv2.LINE_AA)

    def video_loop():
        command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s:v', f'{width}x{height}',
                   '-r', str(args.record_fps), '-i', 'pipe:0', '-an',
                   '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                   '-profile:v', 'baseline', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(output / 'video.mp4')]
        observer = ObservationManager()
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        process = None
        frame_index = 0
        try:
            with (output / 'ffmpeg.log').open('wb') as ffmpeg_log, \
                    (output / 'frames.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=FRAME_FIELDS)
                writer.writeheader()
                process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                           stdout=subprocess.DEVNULL, stderr=ffmpeg_log,
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                while not stop.is_set():
                    target_ns = start_ns + round(frame_index * 1e9 / args.record_fps)
                    delay = (target_ns - time.perf_counter_ns()) / 1e9
                    if delay > 0 and stop.wait(delay):
                        break
                    at_ns = time.perf_counter_ns()
                    status = 'ok'
                    if at_ns - target_ns > 1e9 / args.record_fps:
                        image = blank.copy()
                        status = 'dropped'
                    elif not active():
                        image = blank.copy()
                        status = 'focus_off'
                    else:
                        try:
                            image = observer.get_client_frame()
                            image = cv2.resize(image, (width, height),
                                               interpolation=cv2.INTER_AREA)
                            at_ns = time.perf_counter_ns()
                        except (OSError, RuntimeError) as exc:
                            image = blank.copy()
                            status = 'capture_error'
                    with latest_lock:
                        sample_ns = latest['sample_ns']
                        fresh = (status == 'ok' and sample_ns is not None
                                 and 0 <= at_ns - sample_ns <= 200_000_000)
                        animation_id = latest['animation_id'] if fresh else None
                        player_id = latest['player_animation_id'] if fresh else None
                    age_ms = elapsed_ms(at_ns, sample_ns) if fresh else None
                    if status == 'ok':
                        draw_label(image, frame_index, animation_id, player_id,
                                   age_ms)
                    process.stdin.write(image.tobytes())
                    writer.writerow({'frame': frame_index,
                                     'video_ms': round(frame_index * 1000 / args.record_fps, 3),
                                     'capture_ms': elapsed_ms(at_ns, start_ns),
                                     'status': status, 'animation_id': animation_id,
                                     'animation_age_ms': age_ms,
                                     'player_animation_id': player_id})
                    frame_counts[status] += 1
                    frame_index += 1
                    if frame_index % args.record_fps == 0:
                        stream.flush()
                process.stdin.close()
                if process.wait(timeout=30):
                    raise RuntimeError('ffmpeg failed; see ffmpeg.log')
                stream.flush()
        except Exception as exc:
            signal_error(f'Video recorder: {type(exc).__name__}: {exc}')
            if process is not None:
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    sampler = threading.Thread(target=sample_loop, name='training-animation', daemon=True)
    video = threading.Thread(target=video_loop, name='training-video', daemon=True)
    sampler.start()
    video.start()
    print(f'Animation recording: {output}', flush=True)
    print(f'Boss ID sampling every {args.record_sample_ms} ms; video {args.record_fps} fps.',
          flush=True)
    training_result = None
    training_error = None
    try:
        original_argv = sys.argv
        try:
            if args.evaluate:
                sys.argv = [str(ROOT / 'src' / 'algorithm' / 'ppo' / 'testing.py'),
                            *training_args]
                from src.algorithm.ppo.testing import main as run_ppo_evaluation
                run_ppo_evaluation()
                training_result = 0
            else:
                sys.argv = [str(ROOT / 'src' / 'algorithm' / 'ppo' / 'training.py'),
                            *training_args]
                from src.algorithm.ppo.training import main as run_ppo_training
                training_result = run_ppo_training()
        finally:
            sys.argv = original_argv
    except BaseException as exc:
        training_error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        stop.set()
        sampler.join()
        video.join()
        counts, segments = make_segments(output / 'animations.csv',
                                         output / 'animation_segments.csv')
        index_counts, not_on_video = make_id_index(
            output / 'animations.csv', output / 'frames.csv', output / 'id_index.csv')
        summary = {'duration_seconds': round((time.perf_counter_ns() - start_ns) / 1e9, 3),
                   'mode': 'evaluation' if args.evaluate else 'training',
                   'recording_start_perf_counter_ns': start_ns,
                   'training_args': training_args, 'training_return_code': training_result,
                   'training_error': training_error,
                   'sample_ms': args.record_sample_ms, 'fps': args.record_fps,
                   'video_size': [width, height],
                   'animation_samples_by_status': dict(status_counts),
                   'video_frames_by_status': dict(frame_counts),
                   'unique_boss_animation_ids': len(index_counts),
                   'boss_animation_segments': segments,
                   'ids_not_shown_in_video': not_on_video,
                   'boss_id_sample_counts': dict(sorted(counts.items())),
                   'recorder_errors': errors}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2),
                                             encoding='utf-8')
        print(f'Recording saved: {output}', flush=True)
        print(f'Observed {len(index_counts)} Boss IDs; {not_on_video} missed by video frames.',
              flush=True)
        if errors:
            print(f'Recorder error: {errors[0]}', flush=True)
    return training_result if training_result is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
