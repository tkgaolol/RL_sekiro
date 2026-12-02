"""DQN agent for the shared Sekiro training runner."""
from collections import deque
from datetime import datetime
import glob
import json
import os
import random

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.config import ACTION_NAMES
from src.algorithm.ppo.fusion import FusionNetwork, MemoryNetwork, model_spec
from src.observation_input import observation_spec, validate_observation_spec
from src.env.rewards import reward_spec

GAMMA = 0.99
REWARD_SCALE = 0.01
REPLAY_SIZE = 2000
BATCH_SIZE = 8
UPDATES_PER_ROLLOUT = 96
TARGET_UPDATE_STEPS = 50
EPSILON_START = 0.5
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 10000
MEMORY_REPLAY_SIZE = 20000
MEMORY_BATCH_SIZE = 32
MEMORY_TARGET_UPDATE_STEPS = 1000
MEMORY_EPSILON_END = 0.05
MEMORY_EPSILON_DECAY_STEPS = 100000
BC_Q_HEAD_SCALE = 0.1
BC_EPSILON_START = 0.2
BC_EPSILON_DECAY_STEPS = 50000


class RolloutBoundary:
    """Count gameplay steps independently of the persistent replay memory."""
    def __init__(self, size):
        self.size = size
        self.count = 0

    @property
    def full(self):
        return self.count >= self.size

    def store(self):
        self.count += 1

    def truncate_path(self, _last_value=0):
        pass

    def clear(self):
        self.count = 0


class DQN:
    def __init__(self, width, height, action_space, model_file, log_file,
                 specific_model=None, use_latest=False, image_encoder='resnet',
                 history_frames=4, rollout_steps=256, pretrained=True,
                 observation_mode='visual', batch_size=None):
        if batch_size is None:
            batch_size = MEMORY_BATCH_SIZE if observation_mode == 'memory' else BATCH_SIZE
        if not isinstance(batch_size, int) or batch_size < 2:
            raise ValueError('batch_size must be an integer >= 2')
        self.batch_size = batch_size
        self.replay_size = MEMORY_REPLAY_SIZE if observation_mode == 'memory' else REPLAY_SIZE
        self.target_update_steps = (MEMORY_TARGET_UPDATE_STEPS if observation_mode == 'memory'
                                    else TARGET_UPDATE_STEPS)
        self.epsilon_end = MEMORY_EPSILON_END if observation_mode == 'memory' else EPSILON_END
        self.epsilon_start = EPSILON_START
        self.epsilon_decay_steps = (MEMORY_EPSILON_DECAY_STEPS if observation_mode == 'memory'
                                    else EPSILON_DECAY_STEPS)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.width, self.height = width, height
        self.action_dim = action_space
        self.image_encoder, self.history_frames = image_encoder, history_frames
        self.observation_mode = observation_mode
        self.model_spec = model_spec(image_encoder, history_frames, observation_mode)
        self.hyperparameters = dict(gamma=GAMMA, reward_scale=REWARD_SCALE,
                                    replay_size=self.replay_size, batch_size=batch_size,
                                    updates_per_rollout=UPDATES_PER_ROLLOUT,
                                    target_update_steps=self.target_update_steps,
                                    epsilon_start=EPSILON_START, epsilon_end=self.epsilon_end,
                                    epsilon_decay_steps=self.epsilon_decay_steps,
                                    rollout_steps=rollout_steps)
        self.model_file, self.log_file = model_file, log_file
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.current_session_dir = os.path.join(model_file, stamp)
        self.current_log_dir = os.path.join(log_file, stamp)
        os.makedirs(self.current_session_dir, exist_ok=True)
        os.makedirs(self.current_log_dir, exist_ok=True)
        self.model_path = specific_model or (self._find_latest_model() if use_latest else None)
        use_pretrained = pretrained and self.model_path is None
        if observation_mode == 'memory':
            self.q_network = MemoryNetwork(action_space, history_frames, action_space).to(self.device)
            self.target_network = MemoryNetwork(action_space, history_frames, action_space).to(self.device)
        else:
            self.q_network = FusionNetwork(width, height, action_space, image_encoder,
                                           use_pretrained, history_frames, action_space,
                                           observation_mode).to(self.device)
            self.target_network = FusionNetwork(width, height, action_space, image_encoder,
                                                False, history_frames, action_space,
                                                observation_mode).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        groups = ([{'params': self.q_network.parameters(), 'lr': 1e-4}]
                  if observation_mode == 'memory' else [
            {'params': self.q_network.image.parameters(), 'lr': 1e-5},
            {'params': [p for n, p in self.q_network.named_parameters()
                        if not n.startswith('image.')], 'lr': 1e-4}])
        self.optimizer = torch.optim.Adam(groups)
        self.replay = deque(maxlen=self.replay_size)
        self.buffer = RolloutBoundary(rollout_steps)
        self.steps = self.gradient_steps = 0
        self.epsilon = EPSILON_START
        self.initialization = {'type': 'random'}
        self.last_update_metrics = {}
        if self.model_path:
            self._load_model(self.model_path)
        self.hyperparameters['epsilon_start'] = self.epsilon_start
        self.hyperparameters['epsilon_decay_steps'] = self.epsilon_decay_steps
        self.hyperparameters['initialization'] = self.initialization
        self.writer = SummaryWriter(self.current_log_dir)
        with open(os.path.join(self.current_log_dir, 'hyperparameters.json'), 'w', encoding='utf-8') as f:
            json.dump(self.hyperparameters, f, indent=2)

    def _find_latest_model(self):
        paths = glob.glob(os.path.join(self.model_file, '*', 'episode_*.pth'))
        return max(paths, key=os.path.getmtime) if paths else None

    def _load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        validate_observation_spec(checkpoint, self.width, self.height)
        if checkpoint.get('model_spec') != self.model_spec or tuple(checkpoint.get('action_names', ())) != tuple(ACTION_NAMES):
            raise ValueError('DQN checkpoint input or action mapping is incompatible')
        if 'imitation' in checkpoint:
            if self.observation_mode != 'memory' or 'actor' not in checkpoint:
                raise ValueError('BC initialization requires a memory actor checkpoint')
            source_spec = checkpoint.get('training_spec', {})
            if (source_spec.get('reward') != reward_spec() or
                    source_spec.get('reward_scale') != REWARD_SCALE):
                raise ValueError('BC checkpoint reward design is incompatible with DQN')
            self.q_network.load_state_dict(checkpoint['actor'])
            # Classification logits preserve the action ranking, but their scale is
            # arbitrary and should not become large initial Q estimates.
            with torch.no_grad():
                self.q_network.head[-1].weight.mul_(BC_Q_HEAD_SCALE)
                self.q_network.head[-1].bias.mul_(BC_Q_HEAD_SCALE)
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.epsilon_start = BC_EPSILON_START
            self.epsilon_decay_steps = BC_EPSILON_DECAY_STEPS
            self.epsilon = self.epsilon_start
            self.initialization = {'type': 'bc', 'source': os.path.basename(path),
                                   'q_head_scale': BC_Q_HEAD_SCALE}
            print(f'[INFO] Initialized DQN from BC actor: {path}; '
                  f'Q head scale={BC_Q_HEAD_SCALE}, exploration starts at {self.epsilon:.3f}',
                  flush=True)
            return
        if checkpoint.get('reward_scale') != REWARD_SCALE:
            raise ValueError('DQN checkpoint reward scale is incompatible')
        if checkpoint.get('reward_spec') != reward_spec():
            raise ValueError('DQN checkpoint reward design is incompatible; start a new run')
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint['steps']
        self.gradient_steps = checkpoint['gradient_steps']
        self.epsilon = checkpoint['epsilon']
        saved_hyperparameters = checkpoint.get('hyperparameters', {})
        self.epsilon_start = saved_hyperparameters.get('epsilon_start', EPSILON_START)
        self.epsilon_decay_steps = saved_hyperparameters.get('epsilon_decay_steps',
                                                             self.epsilon_decay_steps)
        self.initialization = dict(checkpoint.get('initialization',
                                   {'type': 'dqn_checkpoint', 'source': path}))
        if self.initialization.get('source'):
            self.initialization['source'] = os.path.basename(self.initialization['source'])

    def _tensor(self, state):
        result = {k: torch.as_tensor(v, device=self.device).float().unsqueeze(0)
                  for k, v in state.items()}
        if 'image' in result:
            result['image'] /= 255.
        return result

    def action(self, state):
        self.q_network.eval()
        with torch.no_grad():
            result = int(self.q_network(self._tensor(state)).argmax(-1).item())
        return result

    def choose_action(self, state):
        action = random.randrange(self.action_dim) if random.random() < self.epsilon else self.action(state)
        self.steps += 1
        self.epsilon = max(self.epsilon_end, self.epsilon_start -
                           (self.epsilon_start - self.epsilon_end) * self.steps / self.epsilon_decay_steps)
        return action, None, None

    def value(self, _state):
        return 0.

    def store_experience(self, state, action, reward, _value, _log_prob, done, next_state):
        self.replay.append((state, action, reward * REWARD_SCALE, next_state, done))
        self.buffer.store()

    def finish_episode(self, _last_value=0):
        pass

    def _batch(self, states):
        return {key: torch.as_tensor(np.stack([state[key] for state in states]),
                                     device=self.device).float() / (255. if key == 'image' else 1.)
                for key in states[0]}

    def update(self):
        losses = []
        self.q_network.train()
        for _ in range(UPDATES_PER_ROLLOUT):
            if len(self.replay) < self.batch_size:
                break
            batch = random.sample(self.replay, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            state_batch, next_batch = self._batch(states), self._batch(next_states)
            action_batch = torch.as_tensor(actions, device=self.device).long()
            reward_batch = torch.as_tensor(rewards, device=self.device).float()
            done_batch = torch.as_tensor(dones, device=self.device).float()
            with torch.no_grad():
                target = reward_batch + GAMMA * (1. - done_batch) * self.target_network(next_batch).max(-1).values
            predicted = self.q_network(state_batch).gather(1, action_batch[:, None]).squeeze(1)
            loss = nn.functional.mse_loss(predicted, target)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite DQN loss; update cancelled')
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5, error_if_nonfinite=True)
            self.optimizer.step()
            self.gradient_steps += 1
            if self.gradient_steps % self.target_update_steps == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())
            losses.append(loss.item())
        self.last_update_metrics = {'loss': float(np.mean(losses)) if losses else None,
                                    'gradient_steps': len(losses), 'replay_size': len(self.replay),
                                    'epsilon': self.epsilon}
        self.writer.add_scalar('Training/Loss', self.last_update_metrics['loss'] or 0., self.steps)
        self.buffer.clear()

    def log_episode_metrics(self, episode, total_reward, episode_length, average_reward):
        self.writer.add_scalar('Episode/Total_Reward', total_reward, episode)
        self.writer.add_scalar('Episode/Average_Reward', average_reward, episode)

    def save_model(self, episode=None):
        path = os.path.join(self.current_session_dir, f'episode_{episode:04d}.pth' if episode is not None else 'latest_model.pth')
        torch.save({'q_network': self.q_network.state_dict(),
                    'target_network': self.target_network.state_dict(),
                    'optimizer': self.optimizer.state_dict(), 'epsilon': self.epsilon,
                    'steps': self.steps, 'gradient_steps': self.gradient_steps,
                    'model_spec': self.model_spec, 'action_names': list(ACTION_NAMES),
                    'observation_spec': observation_spec(self.width, self.height),
                    'reward_scale': REWARD_SCALE, 'reward_spec': reward_spec(),
                    'hyperparameters': self.hyperparameters,
                    'initialization': self.initialization}, path)

    def close_writer(self):
        self.writer.close()
