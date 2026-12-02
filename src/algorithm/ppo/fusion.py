"""Alpha-style image(256) + pose(256) fusion, adapted to PPO."""
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical
from src.config import ACTION_SIZE
from src.animation_observation import ANIMATION_BUCKETS, MAX_PLAY_SECONDS
from src.env.memory_observation import MEMORY_DIM, memory_feature_spec


def model_spec(encoder, history_frames=1, observation_mode='visual'):
    if observation_mode == 'memory':
        return {'version': 2, 'type': 'memory', **memory_feature_spec(),
                'history_frames': history_frames, 'context': 'previous_action_onehot',
                'animation_buckets': ANIMATION_BUCKETS, 'animation_embedding': 16,
                'animation_time_max_seconds': MAX_PLAY_SECONDS}
    spec = {'version': 1, 'type': 'fusion', 'image_encoder': encoder,
            'pose': 'yolov8s-pose_alpha74', 'pose_coordinates': 'divide_by_image_size',
            'missing_pose': 'zero_coordinates_invalid_flags', 'dropout': 0.,
            'batchnorm': 'fixed_running_statistics', 'fusion': [256, 256, 512, 256, 128]}
    if history_frames > 1:
        spec.update(version=4, history_frames=history_frames,
                    temporal_fusion='ordered_shared_encoder',
                    context='previous_action_onehot',
                    history_padding='zeros', history_order='oldest_first')
    if observation_mode == 'visual-animation':
        spec.update(version=5, observation_mode=observation_mode,
                    animation='current_timeact_read_index',
                    animation_buckets=ANIMATION_BUCKETS,
                    animation_embedding=16,
                    animation_time_max_seconds=MAX_PLAY_SECONDS)
    elif observation_mode != 'visual':
        raise ValueError('Unknown observation mode')
    return spec



class FusionNetwork(nn.Module):
    def __init__(self, width, height, outputs, image_encoder='resnet', pretrained=True,
                 history_frames=1, action_dim=ACTION_SIZE, observation_mode='visual'):
        super().__init__()
        if image_encoder not in ('resnet', 'cnn'):
            raise ValueError('image_encoder must be resnet or cnn')
        self.image_encoder = image_encoder
        self.history_frames = history_frames
        if observation_mode not in ('visual', 'visual-animation'):
            raise ValueError('Unknown observation mode')
        self.observation_mode = observation_mode
        if image_encoder == 'resnet':
            from torchvision.models import resnet18, ResNet18_Weights
            self.image = resnet18(weights=None)
            if pretrained:
                cache = Path(__file__).resolve().parents[3] / 'pose_model'
                weights = torch.hub.load_state_dict_from_url(
                    ResNet18_Weights.IMAGENET1K_V1.url, model_dir=str(cache),
                    check_hash=True, map_location='cpu')
                self.image.load_state_dict(weights)
            self.image.fc = nn.Linear(512, 256)
        else:
            # Alpha's two 5x5 convolution stages; pooling bounds parameter count.
            self.image = nn.Sequential(
                nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d((7, 7)), nn.Flatten(), nn.Linear(64 * 7 * 7, 256))
        self.projection = nn.Linear(74, 256)
        input_size = 512 if history_frames == 1 else history_frames * (512 + action_dim)
        if observation_mode == 'visual-animation':
            self.animation_embedding = nn.Embedding(ANIMATION_BUCKETS, 16)
            input_size += 17
        self.head = nn.Sequential(nn.Linear(input_size, 256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, outputs))
        # Keep initial categorical policy near uniform despite random fusion weights.
        nn.init.orthogonal_(self.head[-1].weight, gain=.01 if outputs > 1 else 1.)
        nn.init.zeros_(self.head[-1].bias)
        scale = [width, height, width, height, 1, 1] + [width, height, 1, 1] * 17
        self.register_buffer('pose_scale', torch.tensor(scale, dtype=torch.float32))
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Batch-one rollout and minibatch update must use identical statistics.
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(self, state):
        image, pose = state['image'], state['pose']
        if self.history_frames > 1:
            batch, frames = image.shape[:2]
            if frames != self.history_frames:
                raise ValueError('History length does not match network')
            image = image.flatten(0, 1)
            pose = pose.flatten(0, 1)
        if self.image_encoder == 'resnet':
            image = (image[:, [2, 1, 0]] - self.rgb_mean) / self.rgb_std
        features = torch.cat((self.image(image), self.projection(pose / self.pose_scale)), dim=-1)
        if self.history_frames > 1:
            features = features.reshape(batch, frames, 512)
            features = torch.cat((features, state['context']), dim=-1).flatten(1)
        if self.observation_mode == 'visual-animation':
            animation = self.animation_embedding(state['animation_id'].long())
            animation_time = state['animation_time'].reshape(-1, 1)
            features = torch.cat((features, animation, animation_time), dim=-1)
        return self.head(features)


class ActorNetwork(FusionNetwork):
    def get_action_and_log_prob(self, state):
        distribution = Categorical(logits=self(state))
        action = distribution.sample()
        return action, distribution.log_prob(action)

    def get_log_prob(self, state, action):
        return Categorical(logits=self(state)).log_prob(action)


class CriticNetwork(FusionNetwork):
    def __init__(self, width, height, image_encoder='resnet', pretrained=True,
                 history_frames=1, action_dim=ACTION_SIZE, observation_mode='visual'):
        super().__init__(width, height, 1, image_encoder, pretrained,
                         history_frames, action_dim, observation_mode)

    def forward(self, state):
        return super().forward(state).squeeze(-1)


class MemoryNetwork(nn.Module):
    def __init__(self, outputs, history_frames=4, action_dim=ACTION_SIZE):
        super().__init__()
        self.history_frames = history_frames
        self.boss_animation = nn.Embedding(ANIMATION_BUCKETS, 16)
        self.player_animation = nn.Embedding(ANIMATION_BUCKETS, 16)
        inputs = MEMORY_DIM if history_frames == 1 else history_frames * (MEMORY_DIM + action_dim)
        self.head = nn.Sequential(nn.Linear(inputs + 32, 256), nn.ReLU(),
                                  nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, outputs))
        nn.init.orthogonal_(self.head[-1].weight, gain=.01 if outputs > 1 else 1.)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, state):
        memory = state['memory']
        if self.history_frames > 1:
            if memory.shape[1] != self.history_frames:
                raise ValueError('Memory history length does not match network')
            memory = torch.cat((memory, state['context']), dim=-1).flatten(1)
        features = torch.cat((memory,
                              self.boss_animation(state['animation_id'].long()),
                              self.player_animation(state['player_animation_id'].long())), dim=-1)
        return self.head(features)


class MemoryActorNetwork(MemoryNetwork):
    def get_action_and_log_prob(self, state):
        distribution = Categorical(logits=self(state))
        action = distribution.sample()
        return action, distribution.log_prob(action)

    def get_log_prob(self, state, action):
        return Categorical(logits=self(state)).log_prob(action)


class MemoryCriticNetwork(MemoryNetwork):
    def __init__(self, history_frames=4, action_dim=ACTION_SIZE):
        super().__init__(1, history_frames, action_dim)

    def forward(self, state):
        return super().forward(state).squeeze(-1)
