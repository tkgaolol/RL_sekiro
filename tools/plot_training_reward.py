"""Plot raw environment rewards from a PPO JSONL log; does not change training."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log_directory', type=Path)
    parser.add_argument('--window', type=int, default=200)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.window < 1:
        parser.error('window must be positive')
    records = []
    lines = (args.log_directory / 'transitions.jsonl').read_text(encoding='utf-8').splitlines()
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:
                raise
    if not records:
        parser.error('No complete transitions')
    output = args.output or Path('diagnostics/reward_plots') / args.log_directory.name
    output.mkdir(parents=True, exist_ok=True)
    steps = np.array([r['step'] for r in records])
    reward = np.array([r['reward'] for r in records])
    names = ['self_hp', 'boss_hp', 'self_posture', 'boss_posture']
    components = {name: np.array([r['info']['reward_components'][name] for r in records]) for name in names}
    window = min(args.window, len(records))
    smooth = lambda a: np.convolve(a, np.ones(window)/window, mode='valid')
    x = steps[window-1:]
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True, constrained_layout=True)
    fig.suptitle(f'PPO ResNet reward | {args.log_directory.name}\n'
                 f'{len(records):,} steps | raw environment units (before PPO x0.01 scaling)', fontsize=15)
    axes[0].plot(steps, reward, color='#a6b6cd', lw=.6, alpha=.6, label='Per-step reward')
    axes[0].plot(x, smooth(reward), color='#1554b0', lw=2, label=f'{window}-step trailing mean')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Per-step reward and smoothed trend', loc='left')
    axes[0].legend(loc='lower left')
    axes[1].plot(x, smooth(reward), color='#1554b0', lw=2)
    axes[1].set_ylabel('Mean reward / step')
    axes[1].set_title(f'Trend detail: {window}-step trailing mean (no padding)', loc='left')
    colors = ['#c73e3a', '#29925b', '#d89021', '#7c4fa3']
    labels = ['Player HP', 'Boss HP', 'Player posture', 'Boss posture']
    for name, color, label in zip(names, colors, labels):
        axes[2].plot(x, smooth(components[name]), color=color, lw=1.7, label=label)
    axes[2].set_title(f'Reward components: {window}-step trailing means', loc='left')
    axes[2].set_ylabel('Mean component / step')
    axes[2].set_xlabel('Training step (this run only)')
    axes[2].legend(ncol=4, loc='lower left')
    for ax in axes:
        ax.grid(alpha=.2)
        ax.axhline(0, color='#555555', lw=.7, alpha=.7)
    fig.savefig(output / 'reward_curve.png', dpi=180)
    fig.savefig(output / 'reward_curve.svg')
    plt.close(fig)
    with (output / 'reward_data.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'reward', *names, 'done', 'pose_valid'])
        for i, r in enumerate(records):
            writer.writerow([r['step'], r['reward'], *[components[k][i] for k in names], r['done'], r['pose']['valid']])
    count = min(500, len(records))
    def stats(a, sl):
        return float(np.mean(a[sl]))
    report = {'source': str(args.log_directory.resolve()), 'steps': len(records),
              'smoothing_window': window, 'comparison_window': count,
              'reward_mean': float(reward.mean()),
              'first_window': {'reward': stats(reward, slice(0,count)), **{k:stats(v,slice(0,count)) for k,v in components.items()}},
              'last_window': {'reward': stats(reward, slice(-count,None)), **{k:stats(v,slice(-count,None)) for k,v in components.items()}},
              'note': 'Training trajectory, not fixed-policy evaluation. Updates force resets; '
                      'episode reward totals are not directly comparable across variable-length segments.'}
    (output / 'plot_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(output.resolve())


if __name__ == '__main__':
    main()
