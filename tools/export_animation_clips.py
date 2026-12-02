"""Export each observed Boss or player animation run as a half-speed H.264 video.

Reads frames.csv from an animation recording, so clip boundaries follow the
IDs actually shown on the video rather than asynchronous memory sample times.
"""
import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2


def read_runs(frame_path, id_field='animation_id'):
    runs = []
    current = None
    with frame_path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            animation_id = (int(row[id_field]) if row['status'] == 'ok'
                            and row.get(id_field) else None)
            frame = int(row['frame'])
            if (current is not None and
                    (animation_id != current['animation_id'] or
                     frame != current['last_frame'] + 1)):
                runs.append(current)
                current = None
            if animation_id is not None:
                if current is None:
                    current = {'animation_id': animation_id,
                               'first_frame': frame, 'last_frame': frame}
                else:
                    current['last_frame'] = frame
    if current is not None:
        runs.append(current)
    return runs


def select_runs(runs, max_per_id):
    """Keep the first run and spread the remaining choices over the recording."""
    if max_per_id == 0:
        return runs
    by_id = {}
    for run in runs:
        by_id.setdefault(run['animation_id'], []).append(run)
    selected = []
    for candidates in by_id.values():
        if len(candidates) <= max_per_id:
            selected.extend(candidates)
        elif max_per_id == 1:
            selected.append(candidates[0])
        else:
            indices = {round(i * (len(candidates) - 1) / (max_per_id - 1))
                       for i in range(max_per_id)}
            selected.extend(candidates[index] for index in sorted(indices))
    return sorted(selected, key=lambda run: run['first_frame'])


def export_clip(ffmpeg, source, path, first_frame, last_frame, fps, context):
    start = max(0, first_frame / fps - context)
    end = (last_frame + 1) / fps + context
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
               '-ss', f'{start:.6f}', '-t', f'{end - start:.6f}',
               '-i', str(source), '-an', '-vf', f'setpts=2*(PTS-STARTPTS),fps={fps}',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22',
               '-profile:v', 'baseline', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', '-y', str(path)]
    result = subprocess.run(command, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(f'{path.name}: {result.stderr.strip()}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--role', choices=('boss', 'player'), default='boss',
                        help='Whose animation IDs to export (default: boss)')
    parser.add_argument('--video', type=Path,
                        help='Video file to cut; relative paths use the recording directory')
    parser.add_argument('--output', type=Path,
                        help='Default: <recording>/<role>_id_clips_0.5x')
    parser.add_argument('--context', type=float, default=.5,
                        help='Seconds before and after each ID run (default: 0.5)')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--exclude-ids-from', type=Path,
                        help='CSV with animation_id column; export only IDs absent from it')
    parser.add_argument('--include-ids', type=int, nargs='+',
                        help='Export only these animation IDs')
    parser.add_argument('--max-per-id', type=int, default=0,
                        help='Maximum clips per ID, spread across the recording; 0 exports all')
    args = parser.parse_args()
    if (not 0 <= args.context <= 5 or not 1 <= args.workers <= 8
            or args.max_per_id < 0):
        parser.error('--context must be 0..5, --workers 1..8, and --max-per-id >= 0')
    recording = args.recording.resolve()
    source = (recording / args.video if args.video and not args.video.is_absolute()
              else args.video or recording / 'video.mp4').resolve()
    if not source.is_file() or not (recording / 'frames.csv').is_file():
        parser.error('recording must contain video.mp4 and frames.csv')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        parser.error('ffmpeg is required on PATH')
    fps = int(json.loads((recording / 'summary.json').read_text(encoding='utf-8'))['fps'])
    id_field = 'player_animation_id' if args.role == 'player' else 'animation_id'
    with (recording / 'frames.csv').open(newline='', encoding='utf-8') as stream:
        fields = csv.DictReader(stream).fieldnames or []
    if id_field not in fields:
        parser.error(f'frames.csv has no {id_field} column; use a newer recording')
    runs = read_runs(recording / 'frames.csv', id_field=id_field)
    if args.include_ids is not None:
        included = set(args.include_ids)
        runs = [run for run in runs if run['animation_id'] in included]
    if args.exclude_ids_from is not None:
        with args.exclude_ids_from.open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            if 'animation_id' not in (reader.fieldnames or []):
                parser.error('--exclude-ids-from CSV needs an animation_id column')
            excluded = {int(row['animation_id']) for row in reader}
        runs = [run for run in runs if run['animation_id'] not in excluded]
    runs = select_runs(runs, args.max_per_id)
    if not runs:
        parser.error('No matching animation IDs appear in recorded video frames')
    default_name = ('player_id_clips_0.5x' if args.role == 'player'
                    else 'id_clips_0.5x')
    output = (args.output or recording / default_name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter(run['animation_id'] for run in runs)
    for animation_id in counts:
        (output / str(animation_id)).mkdir(exist_ok=True)

    jobs = []
    index_by_id = Counter()
    for run in runs:
        animation_id = run['animation_id']
        index_by_id[animation_id] += 1
        index = index_by_id[animation_id]
        filename = f'{index:03d}_{run["first_frame"] / fps:08.3f}s.mp4'
        path = output / str(animation_id) / filename
        jobs.append((run, path, index))

    # One still per ID makes brief one-frame IDs easier to find and inspect.
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f'Could not read {source}')
    try:
        first_by_id = {}
        for run in runs:
            first_by_id.setdefault(run['animation_id'], run['first_frame'])
        for animation_id, frame in first_by_id.items():
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = capture.read()
            if not ok or not cv2.imwrite(str(output / str(animation_id) / 'first_frame.png'), image):
                raise RuntimeError(f'Could not save first frame for ID {animation_id}')
    finally:
        capture.release()

    print(f'Exporting {len(jobs)} clips for {len(counts)} IDs to {output}', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(export_clip, ffmpeg, source, path,
                               run['first_frame'], run['last_frame'], fps,
                               args.context): (run, path, index)
                   for run, path, index in jobs}
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 25 == 0 or completed == len(jobs):
                print(f'Exported {completed}/{len(jobs)} clips', flush=True)

    with (output / 'index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('animation_id', 'clip',
                                'first_video_seconds', 'last_video_seconds',
                                'id_frames', 'context_seconds', 'speed'))
        writer.writeheader()
        for run, path, _ in jobs:
            writer.writerow({'animation_id': run['animation_id'],
                             'clip': str(path.relative_to(output)),
                             'first_video_seconds': round(run['first_frame'] / fps, 3),
                             'last_video_seconds': round(run['last_frame'] / fps, 3),
                             'id_frames': run['last_frame'] - run['first_frame'] + 1,
                             'context_seconds': args.context, 'speed': .5})
    print(f'Saved {len(jobs)} clips and index.csv', flush=True)


if __name__ == '__main__':
    main()
