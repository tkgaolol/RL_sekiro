"""Behavior-clone the memory PPO actor from human demonstration JSONL files.

Player HP drops remove that decision and the four preceding decisions. A player
refill marks the same window because recording resumes after the refill write.
Standalone WASD rows are excluded; directional dodges remain valid actions.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.algorithm.imitation_data import load_memory_demonstrations
from src.algorithm.action_guard import ActionGuard
from src.algorithm.ppo.fusion import MemoryActorNetwork, MemoryCriticNetwork, model_spec
from src.algorithm.ppo.ppo import training_spec
from src.observation_input import observation_spec


def jitter_indices(decisions):
    """Reject key pulses the evaluation guard would replace with neutral."""
    guard = ActionGuard()
    rejected = set()
    for i, row in enumerate(decisions):
        action = row['action']
        if guard.resolve(action, row['time']) != action:
            rejected.add(i)
    return rejected


def load_filtered_examples(paths, history_frames, clean_inputs=False):
    episodes = []
    raw = []
    for path in map(Path, paths):
        current = None
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['type'] == 'episode_start':
                    current = {'key': (str(path), row['episode']),
                               'decisions': [], 'refill_positions': [],
                               'death_positions': []}
                    episodes.append(current)
                elif row['type'] == 'decision':
                    if current is None:
                        raise ValueError(f'Decision outside an episode in {path}')
                    current['decisions'].append(row)
                    raw.append((current['key'], row))
                elif row['type'] == 'maintenance' and row.get('event') == 'refill':
                    if current is not None and row.get('player'):
                        current['refill_positions'].append(len(current['decisions']))
                elif row['type'] == 'episode_end':
                    if current is not None and row.get('reason') == 'player_dead':
                        current['death_positions'].append(len(current['decisions']))
                    current = None

    policy = list(load_memory_demonstrations(paths, history_frames=history_frames))
    if len(policy) != len(raw):
        raise RuntimeError('Raw decision count does not match validated policy inputs')
    states = {}
    for (key, state, action), (raw_key, row) in zip(policy, raw):
        if key != raw_key or action != row['action']:
            raise RuntimeError('Raw decisions do not match validated policy inputs')
        states.setdefault(key, []).append((state, action))

    examples = []
    report = Counter()
    episode_report = []
    for episode in episodes:
        key = episode['key']
        decisions = episode['decisions']
        n = len(decisions)
        if not n:
            continue
        damage = set()
        hp_before = None
        for i, row in enumerate(decisions):
            hp = row['observation']['memory'][5]
            if hp_before is not None and hp < hp_before - 1e-5:
                damage.update(range(max(0, i - 4), i + 1))
                report['observed_hp_drops'] += 1
            hp_before = hp
        for position in episode['refill_positions']:
            damage.update(range(max(0, position - 4), min(n, position + 1)))
            report['player_refills'] += 1
        for position in episode['death_positions']:
            damage.update(range(max(0, position - 5), n))
            report['player_deaths'] += 1

        standalone_movement = {i for i, row in enumerate(decisions)
                               if row.get('input_key') in ('W', 'A', 'S', 'D') and
                               row['action_name'] not in
                               ('left_dodge', 'right_dodge', 'back_dodge')}
        jitter = jitter_indices(decisions) if clean_inputs else set()
        excluded = damage | standalone_movement | jitter
        kept = 0
        for i, (state, action) in enumerate(states[key]):
            report['total_decisions'] += 1
            if i in damage:
                report['damage_window_excluded'] += 1
            if i in standalone_movement:
                report['standalone_movement_excluded'] += 1
            if i in jitter:
                report['repeat_or_jitter_excluded'] += 1
            if any(j in excluded for j in range(max(0, i - history_frames + 1), i + 1)):
                report['excluded_total'] += 1
                continue
            examples.append((key, state, action))
            report['kept_total'] += 1
            report[f'action_{config.ACTION_NAMES[action]}'] += 1
            kept += 1
        episode_report.append({'file': key[0], 'episode': key[1],
                               'total': n, 'kept': kept,
                               'damage_window_excluded': len(damage),
                               'standalone_movement_excluded': len(standalone_movement),
                               'repeat_or_jitter_excluded': len(jitter)})
    return examples, dict(report), episode_report


def tensors(examples, history_frames):
    memory = torch.from_numpy(np.stack([entry[1]['memory'] for entry in examples]))
    boss = torch.tensor([int(entry[1]['animation_id']) for entry in examples], dtype=torch.long)
    player = torch.tensor([int(entry[1]['player_animation_id']) for entry in examples], dtype=torch.long)
    actions = torch.tensor([entry[2] for entry in examples], dtype=torch.long)
    columns = [memory, boss, player]
    if history_frames > 1:
        columns.append(torch.from_numpy(np.stack([entry[1]['context'] for entry in examples])))
    columns.append(actions)
    return TensorDataset(*columns)


def unpack(batch, history_frames):
    memory, boss, player = batch[:3]
    state = {'memory': memory, 'animation_id': boss,
             'player_animation_id': player}
    if history_frames > 1:
        state['context'] = batch[3]
    return state, batch[-1]


def evaluate(actor, dataset, history_frames, weights):
    actor.eval()
    total = correct = 0
    loss_sum = 0.
    class_total = Counter()
    class_correct = Counter()
    predicted = Counter()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=256):
            state, labels = unpack(batch, history_frames)
            logits = actor(state)
            loss_sum += nn.functional.cross_entropy(logits, labels, weight=weights,
                                                    reduction='sum').item()
            predictions = logits.argmax(-1)
            total += labels.numel()
            correct += (predictions == labels).sum().item()
            for label, prediction in zip(labels.tolist(), predictions.tolist()):
                class_total[label] += 1
                class_correct[label] += int(label == prediction)
                predicted[prediction] += 1
    return {'weighted_loss': loss_sum / max(total, 1),
            'accuracy': correct / max(total, 1),
            'predicted_actions': {config.ACTION_NAMES[i]: count
                                  for i, count in predicted.items()},
            'per_action_accuracy': {config.ACTION_NAMES[i]: class_correct[i] / count
                                    for i, count in class_total.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--history-frames', type=int, choices=(1, 4), default=1)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fit-all', action='store_true',
                        help='Train on every round for all epochs; report in-sample fit only')
    parser.add_argument('--class-weighting', choices=('sqrt', 'none'), default='sqrt')
    parser.add_argument('--clean-inputs', action='store_true',
                        help='Exclude fast key pulses and repeats, plus affected history')
    parser.add_argument('--tag', default='standard',
                        help='Short label appended to the output directory')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0 or args.patience < 1:
        parser.error('Invalid training hyperparameters')
    if not re.fullmatch(r'[a-z0-9_]+', args.tag):
        parser.error('--tag must contain only lowercase letters, digits and underscores')
    for path in args.files:
        if not path.is_file():
            parser.error(f'Missing demonstration: {path}')

    examples, filter_report, episode_report = load_filtered_examples(
        args.files, args.history_frames, clean_inputs=args.clean_inputs)
    if len(episode_report) < 2 and not args.fit_all:
        parser.error('Need at least two nonempty rounds for episode-level validation')
    validation_key = ((episode_report[-1]['file'], episode_report[-1]['episode'])
                      if not args.fit_all else None)
    train = (examples if args.fit_all else
             [entry for entry in examples if entry[0] != validation_key])
    validation = ([] if args.fit_all else
                  [entry for entry in examples if entry[0] == validation_key])
    if not train or (not args.fit_all and not validation):
        parser.error('Filtering left no training or validation decisions')
    train_counts = Counter(config.ACTION_NAMES[entry[2]] for entry in train)
    validation_counts = Counter(config.ACTION_NAMES[entry[2]] for entry in validation)
    print(json.dumps({'filter': filter_report, 'episodes': episode_report,
                      'training_actions': dict(train_counts),
                      'validation_actions': dict(validation_counts),
                      'validation_episode': validation_key}, indent=2), flush=True)
    if args.dry_run:
        return 0

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    actor = MemoryActorNetwork(config.ACTION_SIZE, args.history_frames, config.ACTION_SIZE)
    critic = MemoryCriticNetwork(args.history_frames, config.ACTION_SIZE)
    nn.init.zeros_(critic.head[-1].weight)
    nn.init.zeros_(critic.head[-1].bias)
    train_data = tensors(train, args.history_frames)
    validation_data = tensors(validation, args.history_frames) if validation else None
    counts = torch.bincount(train_data.tensors[-1], minlength=config.ACTION_SIZE).float()
    present = (counts > 0).sum().item()
    if args.class_weighting == 'sqrt':
        weights = torch.where(counts > 0, (len(train) / (present * counts.clamp_min(1))).sqrt(), 0.)
        weights = weights.clamp(max=4.)
    else:
        weights = torch.where(counts > 0, 1., 0.)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    best_loss = float('inf')
    best_actor = None
    best_epoch = 0
    patience_left = args.patience
    history = []
    for epoch in range(1, args.epochs + 1):
        actor.train()
        for batch in DataLoader(train_data, batch_size=args.batch_size, shuffle=True):
            state, labels = unpack(batch, args.history_frames)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(actor(state), labels, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), .5)
            optimizer.step()
        metrics = evaluate(actor, validation_data or train_data, args.history_frames, weights)
        history.append({'epoch': epoch, **metrics})
        if epoch == 1 or epoch % 10 == 0 or not args.fit_all:
            label = 'train' if args.fit_all else 'val'
            print(f'Epoch {epoch}: {label}_loss={metrics["weighted_loss"]:.4f} '
                  f'{label}_accuracy={metrics["accuracy"]:.1%}', flush=True)
        if metrics['weighted_loss'] < best_loss - 1e-4:
            best_loss = metrics['weighted_loss']
            best_actor = {name: value.detach().clone() for name, value in actor.state_dict().items()}
            best_epoch = epoch
            patience_left = args.patience
        elif not args.fit_all:
            patience_left -= 1
            if patience_left == 0:
                break
    actor.load_state_dict(best_actor)
    final_train = evaluate(actor, train_data, args.history_frames, weights)
    final_validation = (evaluate(actor, validation_data, args.history_frames, weights)
                        if validation_data else None)
    output = (ROOT / config.PPO_MODEL_PATH / 'fusion' / 'memory' /
              f'history_{args.history_frames}' /
              f'{datetime.now():%Y%m%d_%H%M%S_%f}_bc_{args.tag}')
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = {'action_names': list(config.ACTION_NAMES),
                  'model_spec': model_spec('resnet', args.history_frames, 'memory'),
                  'training_spec': training_spec(),
                  'observation_spec': observation_spec(config.WIDTH, config.HEIGHT),
                  'actor': actor.state_dict(), 'critic': critic.state_dict(),
                  'training_step': 0, 'episode': 0,
                  'timestamp': datetime.now().isoformat(),
                  'imitation': {'source_files': [path.name for path in args.files],
                                'best_epoch': best_epoch,
                                'validation_episode': ((Path(validation_key[0]).name, validation_key[1])
                                                       if validation_key else None),
                                'fit_all': args.fit_all,
                                'clean_inputs': args.clean_inputs,
                                'class_weighting': args.class_weighting}}
    checkpoint_path = output / 'episode_0000.pth'
    torch.save(checkpoint, checkpoint_path)
    report = {'source_files': [str(path.resolve()) for path in args.files],
              'history_frames': args.history_frames, 'filter': filter_report,
              'fit_all': args.fit_all, 'class_weighting': args.class_weighting,
              'clean_inputs': args.clean_inputs,
              'seed': args.seed, 'learning_rate': args.learning_rate,
              'episodes': episode_report, 'train_actions': dict(train_counts),
              'validation_actions': dict(validation_counts),
              'validation_episode': validation_key, 'class_weights': weights.tolist(),
              'best_epoch': best_epoch, 'train': final_train,
              'validation': final_validation, 'epochs': history,
              'checkpoint': str(checkpoint_path)}
    (output / 'imitation_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Checkpoint: {checkpoint_path}', flush=True)
    print(f'Report: {output / "imitation_report.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
