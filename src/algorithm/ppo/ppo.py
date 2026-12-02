from src.config import ACTION_NAMES, ACTION_SIZE
from src.algorithm.ppo.fusion import (ActorNetwork, CriticNetwork,
                                      MemoryActorNetwork, MemoryCriticNetwork, model_spec)
from src.env.memory_observation import MEMORY_DIM
from src.env.rewards import reward_spec
from src.observation_input import observation_spec, validate_observation_spec
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import glob
import re
import json
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# PPO Hyperparameters
GAMMA = 0.99  # Discount factor
GAE_LAMBDA = 0.95  # Longer credit assignment across combat exchanges.
CLIP_EPSILON = 0.1  # PPO clipping parameter
ACTOR_LEARNING_RATE = 3e-5  # Learning rate
CRITIC_LEARNING_RATE = 1e-4
CRITIC_IMAGE_LEARNING_RATE = 1e-5
REWARD_SCALE = .01  # Learning units only; environment rewards/logs keep their original scale.


def training_spec():
    return {'version': 3, 'reward': reward_spec(),
            'reward_scale': REWARD_SCALE, 'critic_loss': 'mse',
            'critic_lr': CRITIC_LEARNING_RATE, 'critic_image_lr': CRITIC_IMAGE_LEARNING_RATE}
ENTROPY_COEF = 0.003  # Entropy coefficient for exploration
MAX_GRAD_NORM = 0.5  # Gradient clipping
PPO_EPOCHS = 3  # Limit reuse of correlated real-time observations.
BATCH_SIZE = 8  # Leave VRAM for the game and pose detector on the 6 GiB GPU.
BUFFER_SIZE = 256  # Rollout steps; updates force a game reset.
TARGET_KL = 0.015  # Stop actor updates above 1.5x this sampled KL.


def ppo_hyperparameters(rollout_steps=BUFFER_SIZE, batch_size=BATCH_SIZE):
    return {'rollout_steps': rollout_steps, 'batch_size': batch_size,
            'epochs': PPO_EPOCHS, 'gamma': GAMMA, 'gae_lambda': GAE_LAMBDA,
            'clip_epsilon': CLIP_EPSILON, 'target_kl': TARGET_KL,
            'actor_lr': ACTOR_LEARNING_RATE, 'critic_lr': CRITIC_LEARNING_RATE,
            'critic_image_lr': CRITIC_IMAGE_LEARNING_RATE,
            'entropy_coef': ENTROPY_COEF, 'max_grad_norm': MAX_GRAD_NORM,
            'reward_scale': REWARD_SCALE}

# Gradient monitoring thresholds
GRADIENT_EXPLOSION_THRESHOLD = 10.0  # Consider gradients explosive if norm > this
GRADIENT_VANISHING_THRESHOLD = 1e-6  # Consider gradients vanishing if norm < this

class PPOBuffer:
    """Experience buffer for PPO (on-policy)"""
    def __init__(self, size, observation_shape, device, history_frames=1,
                 action_dim=ACTION_SIZE, observation_mode='visual'):
        self.size = size
        self.device = device
        self.ptr = 0
        self.full = False
        
        # Initialize buffers
        memory_mode = observation_mode == 'memory'
        self.states = torch.zeros((size,) + observation_shape,
                                  dtype=torch.float32 if memory_mode else torch.uint8)
        self.poses = None if memory_mode else torch.zeros((size, 74) if history_frames == 1 else (size, history_frames, 74), dtype=torch.float32)
        self.context = None if history_frames == 1 else torch.zeros((size, history_frames, action_dim))
        self.animation_ids = (torch.zeros(size, dtype=torch.long)
                              if observation_mode in ('visual-animation', 'memory') else None)
        self.animation_times = (torch.zeros(size, dtype=torch.float32)
                                if observation_mode == 'visual-animation' else None)
        self.player_animation_ids = (torch.zeros(size, dtype=torch.long)
                                     if memory_mode else None)
        self.actions = torch.zeros(size, dtype=torch.long)
        self.rewards = torch.zeros(size, dtype=torch.float32)
        self.values = torch.zeros(size, dtype=torch.float32)
        self.log_probs = torch.zeros(size, dtype=torch.float32)
        self.dones = torch.zeros(size, dtype=torch.bool)
        self.advantages = torch.zeros(size, dtype=torch.float32)
        self.returns = torch.zeros(size, dtype=torch.float32)
    
    def store(self, state, action, reward, value, log_prob, done):
        """Store a single step of experience"""
        if self.full:
            raise RuntimeError("Buffer is full")
        if isinstance(state, dict):
            if self.poses is not None:
                self.poses[self.ptr] = torch.as_tensor(state['pose'], dtype=torch.float32)
            if self.context is not None:
                self.context[self.ptr] = torch.as_tensor(state['context'], dtype=torch.float32)
            if self.animation_ids is not None:
                self.animation_ids[self.ptr] = int(state['animation_id'])
                if self.animation_times is not None:
                    self.animation_times[self.ptr] = float(state['animation_time'])
            if self.player_animation_ids is not None:
                self.player_animation_ids[self.ptr] = int(state['player_animation_id'])
            state = state['memory'] if self.poses is None else state['image']
        self.states[self.ptr] = torch.as_tensor(state, dtype=self.states.dtype)
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True
    
    def truncate_path(self, last_value):
        """End at the last valid observation without linking across a reset.

        Fold the time-limit bootstrap into learning reward, then stop GAE.
        This boundary is not a death and does not change environment rewards.
        """
        count = self.size if self.full else self.ptr
        if count and not self.dones[count - 1]:
            self.rewards[count - 1] += GAMMA * last_value
            self.dones[count - 1] = True

    def finish_path(self, last_value=0):
        """Compute advantages and returns using GAE"""
        path_slice = slice(0, self.ptr) if not self.full else slice(0, self.size)
        
        # Add last value for bootstrapping
        values = torch.cat([self.values[path_slice], torch.tensor([last_value])])
        rewards = self.rewards[path_slice]
        dones = self.dones[path_slice]
        
        # Compute advantages using GAE
        advantages = torch.zeros_like(rewards)
        gae = 0
        next_not_done = 1.0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            
            next_not_done = 1.0 - dones[t].float()
            delta = rewards[t] + GAMMA * next_value * next_not_done  - values[t]
            gae = delta + GAMMA * GAE_LAMBDA * next_not_done  * gae
            advantages[t] = gae
        
        # Compute returns
        returns = advantages + values[:-1]
        
        # Store computed advantages and returns
        self.advantages[path_slice] = advantages
        self.returns[path_slice] = returns
    
    def get(self):
        """Return CPU rollout views; only the current minibatch goes to the GPU."""
        if not self.full and self.ptr == 0:
            return None
        
        size = self.size if self.full else self.ptr
        
        return {
            'states': self.states[:size],
            'poses': None if self.poses is None else self.poses[:size],
            'context': None if self.context is None else self.context[:size],
            'animation_ids': None if self.animation_ids is None else self.animation_ids[:size],
            'animation_times': None if self.animation_times is None else self.animation_times[:size],
            'player_animation_ids': None if self.player_animation_ids is None else self.player_animation_ids[:size],
            'actions': self.actions[:size],
            'log_probs': self.log_probs[:size],
            'advantages': self.advantages[:size],
            'returns': self.returns[:size],
            'values': self.values[:size]
        }
    
    def clear(self):
        """Clear the buffer"""
        self.ptr = 0
        self.full = False

class PPO:
    """Proximal Policy Optimization Agent"""
    def __init__(self, observation_width, observation_height, action_space, model_file, log_file, specific_model=None, use_latest=False, image_encoder='resnet', pretrained=True, history_frames=1, rollout_steps=BUFFER_SIZE, observation_mode='visual', batch_size=BATCH_SIZE, validate_training_spec=True):
        if not isinstance(rollout_steps, int) or rollout_steps < 2:
            raise ValueError('rollout_steps must be an integer >= 2')
        if not isinstance(batch_size, int) or batch_size < 2 or batch_size > rollout_steps:
            raise ValueError('batch_size must be an integer between 2 and rollout_steps')
        self.minibatch_size = batch_size
        self.validate_training_spec = validate_training_spec
        # Device configuration
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")
        
        # Environment parameters
        self.state_w = observation_width
        self.state_h = observation_height
        self.action_dim = action_space
        if history_frames not in (1, 4):
            raise ValueError('history_frames must be 1 or 4')
        self.history_frames = history_frames
        self.observation_shape = ((MEMORY_DIM,) if observation_mode == 'memory'
                                  else (3, observation_height, observation_width))
        if history_frames > 1:
            self.observation_shape = (history_frames,) + self.observation_shape
        
        self.image_encoder = image_encoder
        self.observation_mode = observation_mode
        self.model_spec = model_spec(image_encoder, history_frames, observation_mode)
        pretrained = pretrained and not (specific_model or use_latest)
        # Create networks
        if observation_mode == 'memory':
            self.actor = MemoryActorNetwork(action_space, history_frames, action_space).to(self.device)
            self.critic = MemoryCriticNetwork(history_frames, action_space).to(self.device)
        else:
            self.actor = ActorNetwork(observation_width, observation_height, action_space, image_encoder, pretrained, history_frames, action_space, observation_mode).to(self.device)
            self.critic = CriticNetwork(observation_width, observation_height, image_encoder, pretrained, history_frames, action_space, observation_mode).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LEARNING_RATE)
        critic_groups = ([{'params': self.critic.parameters(), 'lr': CRITIC_LEARNING_RATE}]
                         if observation_mode == 'memory' else [
            {'params': self.critic.image.parameters(), 'lr': CRITIC_IMAGE_LEARNING_RATE},
            {'params': [p for n, p in self.critic.named_parameters() if not n.startswith('image.')],
             'lr': CRITIC_LEARNING_RATE}])
        self.critic_optimizer = optim.Adam(critic_groups)
        
        # Experience buffer
        self.buffer = PPOBuffer(rollout_steps, self.observation_shape, self.device,
                                history_frames, action_space, observation_mode)
        self.hyperparameters = ppo_hyperparameters(rollout_steps, batch_size)
        
        # File paths
        self.model_file = model_file
        self.log_file = log_file
        
        # Create time-based model directory
        self.session_time = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.current_session_dir = os.path.join(model_file, self.session_time)
        os.makedirs(self.current_session_dir, exist_ok=True)
        
        # Create session-specific log directory
        self.current_log_dir = os.path.join(log_file, self.session_time)
        os.makedirs(self.current_log_dir, exist_ok=True)
        
        # Load model based on parameters
        self.model_path = self._get_model_path(specific_model, use_latest)
        self.training_step = 0
        self._load_model()
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(self.current_log_dir)
        with open(os.path.join(self.current_log_dir, 'hyperparameters.json'), 'w', encoding='utf-8') as stream:
            json.dump(self.hyperparameters, stream, indent=2)
        
        # Gradient monitoring
        self.gradient_stats = {
            'actor_grad_norms': [],
            'critic_grad_norms': [],
            'gradient_explosions': 0,
            'gradient_vanishing': 0
        }
    
    def _get_model_path(self, specific_model, use_latest):
        """Get the model path based on parameters"""
        if specific_model:
            if os.path.exists(specific_model):
                print(f"[INFO] Using specified model: {specific_model}")
                return specific_model
            else:
                raise FileNotFoundError(specific_model)
        
        elif use_latest:
            latest_model = self._find_latest_model()
            if latest_model:
                print(f"[INFO] Using latest model: {latest_model}")
                return latest_model
            else:
                raise FileNotFoundError("No compatible session found; start without --latest")
        
        else:
            print("[INFO] Starting new model")
            return os.path.join(self.current_session_dir, "episode_0000.pth")
    
    def _find_latest_model(self):
        """Find the latest model from the most recent training session"""
        if not os.path.exists(self.model_file):
            return None
        
        timestamp_dirs = []
        for item in os.listdir(self.model_file):
            item_path = os.path.join(self.model_file, item)
            if os.path.isdir(item_path):
                if re.match(r'\d{8}_\d{6}', item):
                    timestamp_dirs.append(item)
        
        if not timestamp_dirs:
            return None
        
        timestamp_dirs.sort(reverse=True)
        
        for session in timestamp_dirs:
            directory = os.path.join(self.model_file, session)
            files = glob.glob(os.path.join(directory, "episode_*.pth"))
            files = [f for f in files if re.search(r'episode_(\d+)\.pth$', f)]
            if files:
                return max(files, key=lambda f: int(re.search(r'episode_(\d+)\.pth$', f).group(1)))
            latest = os.path.join(directory, 'latest_model.pth')
            if os.path.isfile(latest):
                return latest
        return None

    def _load_model(self):
        """Load model if it exists"""
        if os.path.exists(self.model_path):
            print(f"[INFO] Model exists, loading model from {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device)
            validate_observation_spec(checkpoint, self.state_w, self.state_h)
            if self.validate_training_spec and checkpoint.get('training_spec') != training_spec():
                raise ValueError('Checkpoint reward/value training design is incompatible; start a new run')
            if checkpoint.get('model_spec') != self.model_spec:
                raise ValueError('Checkpoint fusion/encoder specification is incompatible')
            if tuple(checkpoint.get('action_names', ())) != tuple(ACTION_NAMES):
                raise ValueError('Checkpoint action mapping is incompatible. Start a new eight-action training run without --latest/--model.')
            self.actor.load_state_dict(checkpoint['actor'])
            self.critic.load_state_dict(checkpoint['critic'])
            self.training_step = checkpoint.get('training_step', 0)
            for name in ('actor_optimizer', 'critic_optimizer'):
                if name in checkpoint:
                    getattr(self, name).load_state_dict(checkpoint[name])
            for group in self.actor_optimizer.param_groups:
                group['lr'] = ACTOR_LEARNING_RATE
            print("[INFO] Model loaded successfully")
        else:
            print("[INFO] Model doesn't exist, creating new one")
    
    def _calculate_gradient_norm(self, model):
        """Calculate the L2 norm of gradients for a model"""
        total_norm = 0.0
        param_count = 0
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1
        return (total_norm ** 0.5) if param_count > 0 else 0.0
    
    def _check_gradient_health(self, actor_grad_norm, critic_grad_norm):
        """Check for gradient explosion or vanishing and log warnings"""
        # Check actor gradients
        if actor_grad_norm > GRADIENT_EXPLOSION_THRESHOLD:
            self.gradient_stats['gradient_explosions'] += 1
            # Record pre-clipping norm; summarize once per update.
            return "explosion"
        elif actor_grad_norm < GRADIENT_VANISHING_THRESHOLD:
            self.gradient_stats['gradient_vanishing'] += 1
            print(f"[WARNING] Actor gradient vanishing detected! Norm: {actor_grad_norm:.6f}")
            return "vanishing"
        
        # Check critic gradients
        if critic_grad_norm > GRADIENT_EXPLOSION_THRESHOLD:
            self.gradient_stats['gradient_explosions'] += 1
            # A large finite pre-clipping norm alone does not prove divergence.
            return "explosion"
        elif critic_grad_norm < GRADIENT_VANISHING_THRESHOLD:
            self.gradient_stats['gradient_vanishing'] += 1
            print(f"[WARNING] Critic gradient vanishing detected! Norm: {critic_grad_norm:.6f}")
            return "vanishing"
        
        return "healthy"
    
    def _log_action_distribution(self, logits, step_count):
        """Log action distribution to detect if model is stuck on one action"""
        with torch.no_grad():
            probs = F.softmax(logits.mean(0), dim=-1)  # Average across batch
            action_entropy = -(probs * torch.log(probs + 1e-8)).sum()
            
            # Log to tensorboard
            if self.writer and step_count % 100 == 0:  # Log every 100 steps
                for i, prob in enumerate(probs):
                    self.writer.add_scalar(f'Action_Probs/Action_{i}', prob.item(), step_count)
                self.writer.add_scalar('Action_Distribution/Entropy', action_entropy.item(), step_count)
                
                # Check if stuck on one action
                max_prob = probs.max().item()
                if max_prob > 0.9:  # If one action has >90% probability
                    dominant_action = probs.argmax().item()
                    print(f"[WARNING] Model seems stuck on action {dominant_action} (prob: {max_prob:.3f})")
    
    def _state_tensor(self, state):
        if isinstance(state, dict):
            result = {k: torch.as_tensor(v, device=self.device).float().unsqueeze(0)
                      for k, v in state.items()}
            if 'image' in result:
                result['image'] /= 255.
            return result
        return torch.as_tensor(state, device=self.device).float().unsqueeze(0) / 255.

    def value(self, state):
        with torch.no_grad():
            return self.critic(self._state_tensor(state)).item()

    def choose_action(self, state):
        """Choose action using the current policy"""
        state_tensor = self._state_tensor(state)
        
        with torch.no_grad():
            action, log_prob = self.actor.get_action_and_log_prob(state_tensor)
            value = self.critic(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def store_experience(self, state, action, reward, value, log_prob, done, next_state=None):
        """Store experience in buffer"""
        self.buffer.store(state, action, reward * REWARD_SCALE, value, log_prob, done)
    
    def update(self):
        """Update networks using PPO algorithm"""
        # Finish the trajectory and compute advantages
        data = self.buffer.get()
        if data is None:
            return
        
        # Keep rollout storage and advantage normalization on the CPU.
        batch_size = len(data['states'])
        
        # Normalize advantages
        advantages = data['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        
        # Clear GPU cache before starting updates
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # PPO update loop
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        actor_norms, critic_norms, clipped_norms = [], [], []
        kl_values, clip_fractions = [], []
        actor_stopped = False
        actor_updates = 0
        
        for epoch in range(PPO_EPOCHS):
            # Create mini-batches
            indices = torch.randperm(batch_size)
            
            for start in range(0, batch_size, self.minibatch_size):
                end = min(start + self.minibatch_size, batch_size)  # Ensure we don't exceed bounds
                batch_indices = indices[start:end]
                
                # Index on CPU before transferring, so VRAM does not scale with rollout length.
                batch_states = ({'memory': data['states'][batch_indices].to(self.device)}
                                if self.observation_mode == 'memory' else
                                {'image': data['states'][batch_indices].to(self.device).float().div_(255.0),
                                 'pose': data['poses'][batch_indices].to(self.device)})
                if data['context'] is not None:
                    batch_states['context'] = data['context'][batch_indices].to(self.device)
                if data['animation_ids'] is not None:
                    batch_states['animation_id'] = data['animation_ids'][batch_indices].to(self.device)
                    if data['animation_times'] is not None:
                        batch_states['animation_time'] = data['animation_times'][batch_indices].to(self.device)
                if data['player_animation_ids'] is not None:
                    batch_states['player_animation_id'] = data['player_animation_ids'][batch_indices].to(self.device)
                batch_actions = data['actions'][batch_indices].to(self.device)
                batch_old_log_probs = data['log_probs'][batch_indices].to(self.device)
                batch_advantages = advantages[batch_indices].to(self.device)
                batch_returns = data['returns'][batch_indices].to(self.device)
                
                # Get current policy outputs
                current_log_probs = self.actor.get_log_prob(batch_states, batch_actions)
                current_values = self.critic(batch_states)
                
                # Calculate ratios for PPO
                ratios = torch.exp(current_log_probs - batch_old_log_probs)
                with torch.no_grad():
                    log_ratio = current_log_probs - batch_old_log_probs
                    approx_kl = ((ratios - 1) - log_ratio).mean().item()
                    if not np.isfinite(approx_kl):
                        raise RuntimeError('Non-finite PPO KL; update cancelled')
                    kl_values.append(approx_kl)
                    clip_fractions.append(((ratios - 1).abs() > CLIP_EPSILON).float().mean().item())
                    actor_stopped = actor_stopped or approx_kl > 1.5 * TARGET_KL
                
                # Calculate surrogate losses
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON) * batch_advantages
                
                # Policy loss with entropy bonus
                logits = self.actor(batch_states)
                probs = F.softmax(logits, dim=-1)
                entropy = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()
                
                policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy
                
                # Value loss
                value_loss = F.mse_loss(current_values, batch_returns)
                
                if not torch.isfinite(policy_loss) or not torch.isfinite(value_loss):
                    raise RuntimeError('Non-finite PPO loss; update cancelled')

                # Update actor
                self.actor_optimizer.zero_grad()
                if not actor_stopped:
                    policy_loss.backward(retain_graph=False)
                
                # Calculate gradient norm before clipping
                actor_grad_norm = self._calculate_gradient_norm(self.actor)
                actor_norms.append(actor_grad_norm)
                self.gradient_stats['actor_grad_norms'].append(actor_grad_norm)
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                if not actor_stopped:
                    self.actor_optimizer.step()
                    actor_updates += 1
                
                # Update critic  
                self.critic_optimizer.zero_grad()
                value_loss.backward(retain_graph=False)
                
                # Calculate gradient norm before clipping
                critic_grad_norm = self._calculate_gradient_norm(self.critic)
                critic_norms.append(critic_grad_norm)
                self.gradient_stats['critic_grad_norms'].append(critic_grad_norm)
                
                # Check gradient health
                if not actor_stopped:
                    self._check_gradient_health(actor_grad_norm, critic_grad_norm)
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                clipped_norms.append(self._calculate_gradient_norm(self.critic))
                self.critic_optimizer.step()
                
                # Log action distribution to detect if stuck
                batches_per_epoch = (batch_size + self.minibatch_size - 1) // self.minibatch_size
                self._log_action_distribution(logits, self.training_step * PPO_EPOCHS * batches_per_epoch + epoch * batches_per_epoch + (start // self.minibatch_size))
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                num_updates += 1
                
                # Clear intermediate tensors to free memory
                del batch_states, batch_actions, batch_old_log_probs, batch_advantages, batch_returns
                del current_log_probs, current_values, ratios, surr1, surr2
                del logits, probs, entropy, policy_loss, value_loss
                
                # Force garbage collection periodically
                if num_updates % 5 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Log training metrics
        self.training_step += 1
        if self.training_step % 10 == 0:
            avg_policy_loss = total_policy_loss / num_updates if num_updates > 0 else 0
            avg_value_loss = total_value_loss / num_updates if num_updates > 0 else 0
            avg_entropy = total_entropy / num_updates if num_updates > 0 else 0
            
            # Check for very low entropy (indicating deterministic policy)
            if avg_entropy < 0.1:
                print(f"[WARNING] Very low policy entropy: {avg_entropy:.6f} - Model may be stuck!")
            
        
        self.last_update_metrics = {'policy_loss': total_policy_loss / num_updates,
                                    'value_loss': total_value_loss / num_updates,
                                    'entropy': total_entropy / num_updates,
                                    'minibatches': num_updates,
                                    'reward_scale': REWARD_SCALE,
                                    'rollout_steps': batch_size,
                                    'approx_kl': float(np.mean(kl_values)),
                                    'approx_kl_max': max(kl_values),
                                    'clip_fraction': float(np.mean(clip_fractions)),
                                    'actor_early_stopped': actor_stopped,
                                    'actor_minibatches': actor_updates,
                                    'explained_variance': float(1 - (data['returns'] - data['values']).var(unbiased=False).item() / data['returns'].var(unbiased=False).item()) if data['returns'].var(unbiased=False).item() > 1e-8 else None,
                                    'actor_grad_max_before_clip': max(actor_norms),
                                    'critic_grad_max_before_clip': max(critic_norms),
                                    'critic_grad_max_after_clip': max(clipped_norms)}
        if max(critic_norms) > GRADIENT_EXPLOSION_THRESHOLD:
            print(f"[WARNING] Critic pre-clip gradient max={max(critic_norms):.3f}; "
                  f"post-clip max={max(clipped_norms):.3f}")
        self.log_training_metrics(self.training_step, total_policy_loss / num_updates,
                                  total_value_loss / num_updates, total_entropy / num_updates)
        if self.writer:
            for key in ('approx_kl', 'approx_kl_max', 'clip_fraction', 'actor_early_stopped', 'explained_variance'):
                if self.last_update_metrics[key] is not None:
                    self.writer.add_scalar(f'Training/{key}', self.last_update_metrics[key], self.training_step)
        with open(os.path.join(self.current_log_dir, 'updates.jsonl'), 'a', encoding='utf-8') as stream:
            stream.write(json.dumps({'update': self.training_step, **self.last_update_metrics}) + '\n')
        # Clear buffer and final cleanup
        self.buffer.clear()
        
        # Final memory cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def finish_episode(self, last_value=0):
        """Finish current episode and compute advantages"""
        self.buffer.finish_path(last_value)
    
    def log_training_metrics(self, step, policy_loss, value_loss, entropy):
        """Log training metrics to TensorBoard"""
        if self.writer:
            self.writer.add_scalar('Training/Policy_Loss', policy_loss, step)
            self.writer.add_scalar('Training/Value_Loss', value_loss, step)
            self.writer.add_scalar('Training/Entropy', entropy, step)
            
            # Log gradient statistics
            if self.gradient_stats['actor_grad_norms']:
                recent_actor_grad = self.gradient_stats['actor_grad_norms'][-1]
                avg_actor_grad = np.mean(self.gradient_stats['actor_grad_norms'][-100:])  # Last 100 updates
                self.writer.add_scalar('Gradients/Actor_Grad_Norm', recent_actor_grad, step)
                self.writer.add_scalar('Gradients/Actor_Grad_Norm_Avg', avg_actor_grad, step)
            
            if self.gradient_stats['critic_grad_norms']:
                recent_critic_grad = self.gradient_stats['critic_grad_norms'][-1]
                avg_critic_grad = np.mean(self.gradient_stats['critic_grad_norms'][-100:])  # Last 100 updates
                self.writer.add_scalar('Gradients/Critic_Grad_Norm', recent_critic_grad, step)
                self.writer.add_scalar('Gradients/Critic_Grad_Norm_Avg', avg_critic_grad, step)
            
            # Log gradient health statistics
            self.writer.add_scalar('Gradients/Explosions_Count', self.gradient_stats['gradient_explosions'], step)
            self.writer.add_scalar('Gradients/Vanishing_Count', self.gradient_stats['gradient_vanishing'], step)
    
    def log_episode_metrics(self, episode, total_reward, episode_length, average_reward):
        """Log episode-level metrics to TensorBoard"""
        if self.writer:
            self.writer.add_scalar('Episode/Total_Reward', total_reward, episode)
            self.writer.add_scalar('Episode/Average_Reward', average_reward, episode)
            self.writer.add_scalar('Episode/Length', episode_length, episode)
    
    def save_model(self, episode=None):
        """Save model with episode number and timestamp"""
        if episode is not None:
            model_filename = f"episode_{episode:04d}.pth"
        else:
            model_filename = "latest_model.pth"
        
        model_path = os.path.join(self.current_session_dir, model_filename)
        
        checkpoint = {
            'action_names': list(ACTION_NAMES),
            'model_spec': self.model_spec,
            'training_spec': training_spec(),
            'ppo_hyperparameters': self.hyperparameters,
            'observation_spec': observation_spec(self.state_w, self.state_h),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'training_step': self.training_step,
            'episode': episode if episode is not None else 0,
            'timestamp': datetime.now().isoformat()
        }
        torch.save(checkpoint, model_path)
        print(f"[INFO] Model saved to: {model_path}")
    
    def list_available_models(self):
        """List all available models"""
        pattern = os.path.join(self.model_file, "*", "episode_*.pth")
        model_files = glob.glob(pattern)
        
        models_info = []
        for model_file in model_files:
            match = re.search(r'episode_(\d+)\.pth', model_file)
            if match:
                episode_num = int(match.group(1))
                dir_name = os.path.basename(os.path.dirname(model_file))
                models_info.append({
                    'path': model_file,
                    'episode': episode_num,
                    'session': dir_name
                })
        
        models_info.sort(key=lambda x: x['episode'], reverse=True)
        return models_info
    
    def close_writer(self):
        """Close TensorBoard writer"""
        if self.writer:
            self.writer.close()
    
    # For testing/evaluation (deterministic action)
    def action(self, state):
        """Get deterministic action for testing"""
        state_tensor = self._state_tensor(state)
        with torch.no_grad():
            logits = self.actor(state_tensor)
            action = torch.argmax(logits, dim=-1)
            return action.item()
