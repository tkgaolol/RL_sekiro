"""Build a player animation ID index and blank labeling catalog from a recording."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def video_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f'{minutes:02d}:{seconds - minutes * 60:06.3f}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--catalog-output', type=Path,
                        help='Default: <recording>/player_animation_labels.json')
    args = parser.parse_args()
    recording = args.recording.resolve()
    animation_path = recording / 'animations.csv'
    frame_path = recording / 'frames.csv'
    samples = Counter()
    first_sample: dict[int, float] = {}
    with animation_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        if 'player_animation_id' not in (rows.fieldnames or []):
            parser.error('animations.csv has no player_animation_id column')
        for row in rows:
            if row['status'] != 'ok' or not row['player_animation_id']:
                continue
            animation_id = int(row['player_animation_id'])
            samples[animation_id] += 1
            first_sample.setdefault(animation_id, float(row['elapsed_ms']))

    first_frame: dict[int, int] = {}
    first_video: dict[int, float] = {}
    frame_counts = Counter()
    run_counts = Counter()
    previous_id = None
    previous_frame = -2
    with frame_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        if 'player_animation_id' not in (rows.fieldnames or []):
            parser.error('frames.csv has no player_animation_id column')
        for row in rows:
            animation_id = (int(row['player_animation_id']) if row['status'] == 'ok'
                            and row['player_animation_id'] else None)
            frame = int(row['frame'])
            if animation_id is not None:
                frame_counts[animation_id] += 1
                first_frame.setdefault(animation_id, frame)
                first_video.setdefault(animation_id, float(row['video_ms']) / 1000)
                if animation_id != previous_id or frame != previous_frame + 1:
                    run_counts[animation_id] += 1
            previous_id, previous_frame = animation_id, frame

    ids = sorted(set(samples) | set(first_video), key=lambda value: (
        first_video.get(value, float('inf')), value))
    index_path = recording / 'player_id_index.csv'
    with index_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            'animation_id', 'samples', 'video_frames', 'video_runs',
            'first_sample_ms', 'first_video_seconds', 'first_video_time'))
        writer.writeheader()
        for animation_id in ids:
            seconds = first_video.get(animation_id)
            writer.writerow({
                'animation_id': animation_id,
                'samples': samples[animation_id],
                'video_frames': frame_counts[animation_id],
                'video_runs': run_counts[animation_id],
                'first_sample_ms': first_sample.get(animation_id),
                'first_video_seconds': round(seconds, 3) if seconds is not None else None,
                'first_video_time': video_time(seconds) if seconds is not None else '',
            })

    catalog = {
        'recording': recording.name,
        'video': str(recording / 'video.mp4'),
        'labels': [{
            'animation_id': str(animation_id),
            'description': '',
            'status': '待标定',
            'first_video_time': (video_time(first_video[animation_id])
                                 if animation_id in first_video else None),
            'first_video_seconds': first_video.get(animation_id),
            'samples': samples[animation_id],
            'video_runs': run_counts[animation_id],
        } for animation_id in ids],
    }
    catalog_path = (args.catalog_output or recording / 'player_animation_labels.json').resolve()
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    if catalog_path.exists():
        parser.error(f'Catalog already exists: {catalog_path}; preserve existing labels')
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n',
                            encoding='utf-8')
    print(f'Indexed {len(ids)} player IDs; {len(first_video)} appear in video frames.')
    print(index_path)
    print(catalog_path)


if __name__ == '__main__':
    main()
