"""Burn synchronized player animation IDs into an existing Sekiro recording."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path


def ass_time(seconds: float) -> str:
    # ASS has centisecond precision. Floor frame boundaries so the first
    # frame of a new ID does not retain the preceding subtitle.
    centiseconds = math.floor(seconds * 100 + 1e-7)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole, fraction = divmod(remainder, 100)
    return f'{hours}:{minutes:02d}:{whole:02d}.{fraction:02d}'


def player_samples(recording: Path) -> tuple[list[float], list[int]]:
    times, ids = [], []
    with (recording / 'ppo_memory_observations.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('status') != 'ok':
                continue
            animation_id = (row.get('raw_animation_ids') or {}).get('player')
            if animation_id is not None:
                times.append(float(row['elapsed_ms']))
                ids.append(int(animation_id))
    return times, ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--prepare-only', action='store_true',
                        help='Write subtitle track but do not encode video')
    args = parser.parse_args()
    recording = args.recording.resolve()
    frame_path = recording / 'frames.csv'
    summary = json.loads((recording / 'summary.json').read_text(encoding='utf-8'))
    fps = int(summary['fps'])
    with frame_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        has_frame_ids = 'player_animation_id' in (rows.fieldnames or [])
        frames = list(rows)
    if not has_frame_ids and not (recording / 'ppo_memory_observations.jsonl').is_file():
        parser.error('No player IDs in frames.csv or PPO memory observations')
    times, ids = ([], []) if has_frame_ids else player_samples(recording)
    if not has_frame_ids and not times:
        parser.error('No player animation samples found')

    runs = []
    current_id = None
    first_frame = None
    last_frame = None
    for row in frames:
        frame = int(row['frame'])
        animation_id = None
        if row['status'] == 'ok':
            if has_frame_ids and row['player_animation_id']:
                animation_id = int(row['player_animation_id'])
            elif not has_frame_ids:
                capture_ms = float(row['capture_ms'])
                position = bisect.bisect_right(times, capture_ms) - 1
                if position >= 0 and capture_ms - times[position] <= 250:
                    animation_id = ids[position]
        if current_id is not None and (
                animation_id != current_id or frame != last_frame + 1):
            runs.append((current_id, first_frame, last_frame))
            current_id = None
        if animation_id is not None:
            if current_id is None:
                current_id, first_frame = animation_id, frame
            last_frame = frame
    if current_id is not None:
        runs.append((current_id, first_frame, last_frame))
    if not runs:
        parser.error('No player animation IDs align with valid video frames')

    header = (
        '[Script Info]\n'
        'Title: Player animation IDs\n'
        'ScriptType: v4.00+\n'
        f'PlayResX: {summary["video_size"][0]}\n'
        f'PlayResY: {summary["video_size"][1]}\n'
        'ScaledBorderAndShadow: yes\n\n'
        '[V4+ Styles]\n'
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, '
        'OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, '
        'ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, '
        'MarginL, MarginR, MarginV, Encoding\n'
        'Style: Player,Arial,22,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,'
        '0,0,0,0,100,100,0,0,3,1,0,7,16,16,12,1\n\n'
        '[Events]\n'
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
    )
    events = [
        f'Dialogue: 0,{ass_time(first / fps)},{ass_time((last + 1) / fps)},'
        f'Player,,0,0,0,,Player animation ID: {animation_id}\n'
        for animation_id, first, last in runs
    ]
    subtitle = recording / 'player_animation_overlay.ass'
    subtitle.write_text(header + ''.join(events), encoding='utf-8')
    print(f'Prepared {len(runs)} player ID spans from '
          f'{"frame IDs" if has_frame_ids else "manual memory samples"}.', flush=True)
    if args.prepare_only:
        print(subtitle)
        return
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        parser.error('ffmpeg is required on PATH')
    command = [
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
        '-i', 'video.mp4', '-vf', f'ass={subtitle.name}', '-an',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
        '-profile:v', 'baseline', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', 'video_with_player_id.mp4',
    ]
    result = subprocess.run(command, cwd=recording)
    if result.returncode:
        raise RuntimeError(f'ffmpeg exited {result.returncode} for {recording}')
    print(recording / 'video_with_player_id.mp4')


if __name__ == '__main__':
    main()
