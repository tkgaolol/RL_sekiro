"""Alpha-style image(256) + pose(256) fusion, adapted to PPO."""
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical


def model_spec(encoder):
    return {'version': 1, 'type': 'fusion', 'image_encoder': encoder,
            'pose': 'yolov8s-pose_alpha74', 'pose_coordinates': 'divide_by_image_size',
            'missing_pose': 'zero_coordinates_invalid_flags', 'dropout': 0.,
            'batchnorm': 'fixed_running_statistics', 'fusion': [256, 256, 512, 256, 128]}


class FusionNetwork(nn.Module):
    def __init__(self, width, height, outputs, image_encoder='resnet', pretrained=True):
        super().__init__()
        if image_encoder not in ('resnet', 'cnn'):
            raise ValueError('image_encoder must be resnet or cnn')
        self.image_encoder = image_encoder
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
        self.head = nn.Sequential(nn.Linear(512, 256), nn.ReLU(),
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
        if self.image_encoder == 'resnet':
            image = (image[:, [2, 1, 0]] - self.rgb_mean) / self.rgb_std
        features = torch.cat((self.image(image), self.projection(pose / self.pose_scale)), dim=-1)
        return self.head(features)


class ActorNetwork(FusionNetwork):
    def get_action_and_log_prob(self, state):
        distribution = Categorical(logits=self(state))
        action = distribution.sample()
        return action, distribution.log_prob(action)

    def get_log_prob(self, state, action):
        return Categorical(logits=self(state)).log_prob(action)


class CriticNetwork(FusionNetwork):
    def __init__(self, width, height, image_encoder='resnet', pretrained=True):
        super().__init__(width, height, 1, image_encoder, pretrained)

    def forward(self, state):
        return super().forward(state).squeeze(-1)
