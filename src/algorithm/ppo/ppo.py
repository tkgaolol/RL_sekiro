import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import os
import glob
import re
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# PPO Hyperparameters
GAMMA = 0.99  # Discount factor
GAE_LAMBDA = 0.90  # GAE lambda for advantage estimation
CLIP_EPSILON = 0.1  # PPO clipping parameter
ACTOR_LEARNING_RATE = 1e-5  # Learning rate
CRITIC_LEARNING_RATE = 1e-2  # Learning ratet
VALUE_LOSS_COEF = 0.5  # Value loss coefficient
ENTROPY_COEF = 0.01  # Entropy coefficient for exploration
MAX_GRAD_NORM = 0.5  # Gradient clipping
PPO_EPOCHS = 5  # Number of PPO epochs per batch
BATCH_SIZE = 64  # Mini-batch size for PPO updates
BUFFER_SIZE = 64  # Experience buffer size before update

# Gradient monitoring thresholds
GRADIENT_EXPLOSION_THRESHOLD = 10.0  # Consider gradients explosive if norm > this
GRADIENT_VANISHING_THRESHOLD = 1e-6  # Consider gradients vanishing if norm < this

class ActorNetwork(nn.Module):
    """Policy network (Actor) for PPO"""
    def __init__(self, observation_width, observation_height, action_space):
        super(ActorNetwork, self).__init__()
        self.action_dim = action_space
        
        # Convolutional feature extractor
        # self.features_layers = nn.Sequential(
        #     nn.Conv2d(3, 32, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Conv2d(32, 64, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Flatten()
        # )

        self.features_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # Calculate feature size
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, observation_height, observation_width)
            feature_size = self.features_layers(dummy_input).shape[1]
        
        # Policy head
        # self.policy_head = nn.Sequential(
        #     nn.Linear(feature_size, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, action_space)
        # )

        self.policy_head = nn.Sequential(
            nn.Linear(feature_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, action_space)
        )

        self.apply(self.init_weights)
        
        # # Convolutional layers
        # self.features_layers = nn.Sequential(
        #     nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=1), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Flatten()
        # )
        
        # # Calculate feature size dynamically
        # with torch.no_grad():
        #     dummy_input = torch.zeros(1, 3, observation_height, observation_width)
        #     feature_size = self.features_layers(dummy_input).shape[1]
        
        # # Fully connected layers
        # self.policy_head = nn.Sequential(
        #     nn.Linear(feature_size, 4096), nn.ReLU(),
        #     # nn.Dropout(p=0.5),
        #     nn.Linear(4096, 4096), nn.ReLU(),
        #     # nn.Dropout(p=0.5),
        #     nn.Linear(4096, self.action_dim)
        # )
    
    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

        
    def forward(self, x):
        x = self.features_layers(x)
        return self.policy_head(x)
    
    def get_action_and_log_prob(self, state):
        """Get action and log probability for given state"""
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob
    
    def get_log_prob(self, state, action):
        """Get log probability of action for given state"""
        logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        return dist.log_prob(action)

class CriticNetwork(nn.Module):
    """Value network (Critic) for PPO"""
    def __init__(self, observation_width, observation_height):
        super(CriticNetwork, self).__init__()
        
        # Convolutional feature extractor
        # self.features_layers = nn.Sequential(
        #     nn.Conv2d(3, 32, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Conv2d(32, 64, kernel_size=5, padding=2),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Flatten()
        # )

        self.features_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten()
        )

        # Calculate feature size
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, observation_height, observation_width)
            feature_size = self.features_layers(dummy_input).shape[1]
        
        # Policy head
        # self.policy_head = nn.Sequential(
        #     nn.Linear(feature_size, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 1)
        # )

        self.policy_head = nn.Sequential(
            nn.Linear(feature_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        self.apply(self.init_weights)

        # # Convolutional layers
        # self.features_layers = nn.Sequential(
        #     nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=1), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
        #     nn.MaxPool2d(kernel_size=3, stride=2),
        #     nn.Flatten()
        # )
        
        # # Calculate feature size dynamically
        # with torch.no_grad():
        #     dummy_input = torch.zeros(1, 3, observation_height, observation_width)
        #     feature_size = self.features_layers(dummy_input).shape[1]
        
        # # Fully connected layers
        # self.policy_head = nn.Sequential(
        #     nn.Linear(feature_size, 4096), nn.ReLU(),
        #     # nn.Dropout(p=0.5),
        #     nn.Linear(4096, 4096), nn.ReLU(),
        #     # nn.Dropout(p=0.5),
        #     nn.Linear(4096, 1)
        # )
    
    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

        
    def forward(self, x):
        x = self.features_layers(x)
        return self.policy_head(x).squeeze(-1)

class PPOBuffer:
    """Experience buffer for PPO (on-policy)"""
    def __init__(self, size, observation_shape, device):
        self.size = size
        self.device = device
        self.ptr = 0
        self.full = False
        
        # Initialize buffers
        self.states = torch.zeros((size,) + observation_shape, dtype=torch.float32)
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
        self.states[self.ptr] = torch.FloatTensor(state).to(self.device)
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True
    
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
            
            delta = rewards[t] + GAMMA * next_value * next_not_done  - values[t]
            gae = delta + GAMMA * GAE_LAMBDA * next_not_done  * gae
            advantages[t] = gae
            next_not_done = 1.0 - dones[t].float()
        
        # Compute returns
        returns = advantages + values[:-1]
        
        # Store computed advantages and returns
        self.advantages[path_slice] = advantages
        self.returns[path_slice] = returns
    
    def get(self):
        """Get all data from buffer"""
        if not self.full and self.ptr == 0:
            return None
        
        size = self.size if self.full else self.ptr
        
        return {
            'states': self.states[:size].to(self.device),
            'actions': self.actions[:size].to(self.device),
            'log_probs': self.log_probs[:size].to(self.device),
            'advantages': self.advantages[:size].to(self.device),
            'returns': self.returns[:size].to(self.device),
            'values': self.values[:size].to(self.device)
        }
    
    def clear(self):
        """Clear the buffer"""
        self.ptr = 0
        self.full = False

class PPO:
    """Proximal Policy Optimization Agent"""
    def __init__(self, observation_width, observation_height, action_space, model_file, log_file, specific_model=None, use_latest=False):
        # Device configuration
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")
        
        # Environment parameters
        self.state_w = observation_width
        self.state_h = observation_height
        self.action_dim = action_space
        self.observation_shape = (3, observation_height, observation_width)
        
        # Create networks
        self.actor = ActorNetwork(observation_width, observation_height, action_space).to(self.device)
        self.critic = CriticNetwork(observation_width, observation_height).to(self.device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=ACTOR_LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=CRITIC_LEARNING_RATE)
        
        # Experience buffer
        self.buffer = PPOBuffer(BUFFER_SIZE, self.observation_shape, self.device)
        
        # File paths
        self.model_file = model_file
        self.log_file = log_file
        
        # Create time-based model directory
        self.session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session_dir = os.path.join(model_file, self.session_time)
        os.makedirs(self.current_session_dir, exist_ok=True)
        
        # Create session-specific log directory
        self.current_log_dir = os.path.join(log_file, self.session_time)
        os.makedirs(self.current_log_dir, exist_ok=True)
        
        # Load model based on parameters
        self.model_path = self._get_model_path(specific_model, use_latest)
        self._load_model()
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(self.current_log_dir)
        
        # Training step counter
        self.training_step = 0
        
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
                print(f"[WARNING] Specified model {specific_model} not found, starting new model")
                return os.path.join(self.current_session_dir, "episode_0000.pth")
        
        elif use_latest:
            latest_model = self._find_latest_model()
            if latest_model:
                print(f"[INFO] Using latest model: {latest_model}")
                return latest_model
            else:
                print("[WARNING] No existing models found, starting new model")
                return os.path.join(self.current_session_dir, "episode_0000.pth")
        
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
        
        dir_path = os.path.join(self.model_file, timestamp_dirs[1])
        pattern = os.path.join(dir_path, "episode_*.pth")
        model_files = glob.glob(pattern)
        
        if model_files:
            latest_episode = -1
            latest_file = None
            
            for model_file in model_files:
                match = re.search(r'episode_(\d+)\.pth', model_file)
                if match:
                    episode_num = int(match.group(1))
                    if episode_num > latest_episode:
                        latest_episode = episode_num
                        latest_file = model_file
            
            if latest_file:
                return latest_file
        
        return None
    
    def _load_model(self):
        """Load model if it exists"""
        if os.path.exists(self.model_path):
            print(f"[INFO] Model exists, loading model from {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device)
            self.actor.load_state_dict(checkpoint['actor'])
            self.critic.load_state_dict(checkpoint['critic'])
            self.training_step = checkpoint.get('training_step', 0)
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
            print(f"[WARNING] Actor gradient explosion detected! Norm: {actor_grad_norm:.6f}")
            return "explosion"
        elif actor_grad_norm < GRADIENT_VANISHING_THRESHOLD:
            self.gradient_stats['gradient_vanishing'] += 1
            print(f"[WARNING] Actor gradient vanishing detected! Norm: {actor_grad_norm:.6f}")
            return "vanishing"
        
        # Check critic gradients
        if critic_grad_norm > GRADIENT_EXPLOSION_THRESHOLD:
            self.gradient_stats['gradient_explosions'] += 1
            print(f"[WARNING] Critic gradient explosion detected! Norm: {critic_grad_norm:.6f}")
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
    
    def choose_action(self, state):
        """Choose action using the current policy"""
        state = state / 255.0
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob = self.actor.get_action_and_log_prob(state_tensor)
            value = self.critic(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def store_experience(self, state, action, reward, value, log_prob, done):
        """Store experience in buffer"""
        self.buffer.store(state, action, reward, value, log_prob, done)
    
    def update(self):
        """Update networks using PPO algorithm"""
        # Finish the trajectory and compute advantages
        data = self.buffer.get()
        if data is None:
            return
        
        # Move data to device and ensure proper memory management
        batch_size = len(data['states'])
        
        # Normalize advantages
        advantages = data['advantages']
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Clear GPU cache before starting updates
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # PPO update loop
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for epoch in range(PPO_EPOCHS):
            # Create mini-batches
            indices = torch.randperm(batch_size, device=self.device)
            
            for start in range(0, batch_size, BATCH_SIZE):
                end = min(start + BATCH_SIZE, batch_size)  # Ensure we don't exceed bounds
                batch_indices = indices[start:end]
                
                # Get batch data - ensure all tensors are on the same device
                # batch_states = data['states'][batch_indices].detach()
                batch_states = data['states'][batch_indices].detach() / 255.0
                batch_actions = data['actions'][batch_indices].detach()
                batch_old_log_probs = data['log_probs'][batch_indices].detach()
                batch_advantages = advantages[batch_indices].detach()
                batch_returns = data['returns'][batch_indices].detach()
                
                # Get current policy outputs
                current_log_probs = self.actor.get_log_prob(batch_states, batch_actions)
                current_values = self.critic(batch_states)
                
                # Calculate ratios for PPO
                ratios = torch.exp(current_log_probs - batch_old_log_probs)
                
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
                
                # Update actor
                self.actor_optimizer.zero_grad()
                policy_loss.backward(retain_graph=False)
                
                # Calculate gradient norm before clipping
                actor_grad_norm = self._calculate_gradient_norm(self.actor)
                self.gradient_stats['actor_grad_norms'].append(actor_grad_norm)
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAX_GRAD_NORM)
                self.actor_optimizer.step()
                
                # Update critic  
                self.critic_optimizer.zero_grad()
                value_loss.backward(retain_graph=False)
                
                # Calculate gradient norm before clipping
                critic_grad_norm = self._calculate_gradient_norm(self.critic)
                self.gradient_stats['critic_grad_norms'].append(critic_grad_norm)
                
                # Check gradient health
                gradient_status = self._check_gradient_health(actor_grad_norm, critic_grad_norm)
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), MAX_GRAD_NORM)
                self.critic_optimizer.step()
                
                # Log action distribution to detect if stuck
                self._log_action_distribution(logits, self.training_step * PPO_EPOCHS * (batch_size // BATCH_SIZE) + epoch * (batch_size // BATCH_SIZE) + (start // BATCH_SIZE))
                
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
            
            # Print gradient stats every 50 steps
            if self.training_step % 50 == 0:
                self.print_gradient_stats()
            
            self.log_training_metrics(
                self.training_step,
                avg_policy_loss,
                avg_value_loss,
                avg_entropy
            )
        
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
    
    def get_gradient_stats_summary(self):
        """Get summary of gradient statistics for debugging"""
        summary = {
            'total_updates': len(self.gradient_stats['actor_grad_norms']),
            'gradient_explosions': self.gradient_stats['gradient_explosions'],
            'gradient_vanishing': self.gradient_stats['gradient_vanishing'],
        }
        
        if self.gradient_stats['actor_grad_norms']:
            actor_grads = self.gradient_stats['actor_grad_norms']
            summary.update({
                'actor_grad_mean': np.mean(actor_grads),
                'actor_grad_std': np.std(actor_grads),
                'actor_grad_min': np.min(actor_grads),
                'actor_grad_max': np.max(actor_grads),
                'recent_actor_grad': actor_grads[-1] if actor_grads else 0,
            })
        
        if self.gradient_stats['critic_grad_norms']:
            critic_grads = self.gradient_stats['critic_grad_norms']
            summary.update({
                'critic_grad_mean': np.mean(critic_grads),
                'critic_grad_std': np.std(critic_grads),
                'critic_grad_min': np.min(critic_grads),
                'critic_grad_max': np.max(critic_grads),
                'recent_critic_grad': critic_grads[-1] if critic_grads else 0,
            })
        
        return summary
    
    def print_gradient_stats(self):
        """Print gradient statistics for debugging"""
        stats = self.get_gradient_stats_summary()
        print("\n" + "="*50)
        print("GRADIENT STATISTICS SUMMARY")
        print("="*50)
        print(f"Total Updates: {stats.get('total_updates', 0)}")
        print(f"Gradient Explosions: {stats['gradient_explosions']}")
        print(f"Gradient Vanishing: {stats['gradient_vanishing']}")
        
        if 'actor_grad_mean' in stats:
            print(f"\nActor Gradients:")
            print(f"  Mean: {stats['actor_grad_mean']:.6f}")
            print(f"  Std:  {stats['actor_grad_std']:.6f}")
            print(f"  Min:  {stats['actor_grad_min']:.6f}")
            print(f"  Max:  {stats['actor_grad_max']:.6f}")
            print(f"  Recent: {stats['recent_actor_grad']:.6f}")
        
        if 'critic_grad_mean' in stats:
            print(f"\nCritic Gradients:")
            print(f"  Mean: {stats['critic_grad_mean']:.6f}")
            print(f"  Std:  {stats['critic_grad_std']:.6f}")
            print(f"  Min:  {stats['critic_grad_min']:.6f}")
            print(f"  Max:  {stats['critic_grad_max']:.6f}")
            print(f"  Recent: {stats['recent_critic_grad']:.6f}")
        
        print("="*50 + "\n")
    
    # For testing/evaluation (deterministic action)
    def action(self, state):
        """Get deterministic action for testing"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(state_tensor)
            action = torch.argmax(logits, dim=-1)
            return action.item() 