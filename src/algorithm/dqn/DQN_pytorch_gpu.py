import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
from collections import deque
import numpy as np
import os
import glob
import re
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

# experiences replay buffer size
REPLAY_SIZE = 2000
# memory size 1000
# size of minibatch
small_BATCH_SIZE = 16
big_BATCH_SIZE = 128
BATCH_SIZE_door = 1000

# these are the hyper Parameters for DQN
# discount factor for target Q to calculate the TD aim value
GAMMA = 0.9
# the start value of epsilon E
INITIAL_EPSILON = 0.5
# the final value of epsilon
FINAL_EPSILON = 0.01

class DQNNetwork(nn.Module):
    def __init__(self, observation_width, observation_height, action_space):
        super(DQNNetwork, self).__init__()
        self.state_w = observation_width
        self.state_h = observation_height
        self.action_dim = action_space
        
        # alex net
        self.net = nn.Sequential(
        nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Flatten(),
        nn.Linear(2304, 4096), nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096), nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(4096, self.action_dim))

        # # Convolutional layers
        # self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        # self.pool1 = nn.MaxPool2d(2, 2)
        # self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        # self.pool2 = nn.MaxPool2d(2, 2)
        
        # # Calculate the size after conv layers
        # conv_output_size = int((self.state_w // 4) * (self.state_h // 4) * 64)
        
        # # Fully connected layers
        # self.fc1 = nn.Linear(conv_output_size, 512)
        # self.fc2 = nn.Linear(512, 256)
        # self.fc3 = nn.Linear(256, self.action_dim)
        
    def forward(self, x):
        # # Conv layers with ReLU and pooling
        # x = self.pool1(F.relu(self.conv1(x)))
        # x = self.pool2(F.relu(self.conv2(x)))
        
        # # Flatten
        # x = x.view(x.size(0), -1)
        
        # # Fully connected layers
        # x = F.relu(self.fc1(x))
        # x = F.relu(self.fc2(x))
        # x = self.fc3(x)

        x = self.net(x)
        return x

class DQN():
    def __init__(self, observation_width, observation_height, action_space, model_file, log_file, specific_model=None, use_latest=False):
        # Device configuration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")
        
        # the state is the input vector of network
        self.state_dim = observation_width * observation_height
        self.state_w = observation_width
        self.state_h = observation_height
        # the action is the output vector
        self.action_dim = action_space
        
        # init experience replay, the deque is a list that first-in & first-out
        self.replay_buffer = deque()
        
        # Create Q-networks
        self.q_network = DQNNetwork(observation_width, observation_height, action_space).to(self.device)
        self.target_network = DQNNetwork(observation_width, observation_height, action_space).to(self.device)
        
        # Copy initial weights to target network
        self.update_target_network()
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.001)
        self.criterion = nn.MSELoss()
        
        # set the value in choose_action
        self.epsilon = INITIAL_EPSILON
        self.model_file = model_file
        self.log_file = log_file
        
        # Create time-based model directory
        self.session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session_dir = os.path.join(model_file, self.session_time)
        os.makedirs(self.current_session_dir, exist_ok=True)
        
        # Create session-specific log directory to avoid multiple lines in tensorboard
        self.current_log_dir = os.path.join(log_file, self.session_time)
        os.makedirs(self.current_log_dir, exist_ok=True)
        
        # Load model based on parameters
        self.model_path = self._get_model_path(specific_model, use_latest)
        self._load_model()
        
        # Initialize tensorboard writer with session-specific directory
        self.writer = SummaryWriter(self.current_log_dir)
        
    def _get_model_path(self, specific_model, use_latest):
        """Get the model path based on parameters"""
        if specific_model:
            # If specific model is provided, use it
            if os.path.exists(specific_model):
                print(f"[INFO] Using specified model: {specific_model}")
                return specific_model
            else:
                print(f"[WARNING] Specified model {specific_model} not found, starting new model")
                return os.path.join(self.current_session_dir, "episode_0000.pth")
        
        elif use_latest:
            # Find the latest model with highest episode number
            latest_model = self._find_latest_model()
            if latest_model:
                print(f"[INFO] Using latest model: {latest_model}")
                return latest_model
            else:
                print("[WARNING] No existing models found, starting new model")
                return os.path.join(self.current_session_dir, "episode_0000.pth")
        
        else:
            # Default: start a new model
            print("[INFO] Starting new model")
            return os.path.join(self.current_session_dir, "episode_0000.pth")
    
    def _find_latest_model(self):
        """Find the latest model from the most recent training session"""
        # Get all timestamp directories
        if not os.path.exists(self.model_file):
            return None
        
        timestamp_dirs = []
        for item in os.listdir(self.model_file):
            item_path = os.path.join(self.model_file, item)
            if os.path.isdir(item_path):
                # Check if directory name matches timestamp format (YYYYMMDD_HHMMSS)
                if re.match(r'\d{8}_\d{6}', item):
                    timestamp_dirs.append(item)
        
        if not timestamp_dirs:
            return None
        
        # Sort timestamp directories (most recent first)
        timestamp_dirs.sort(reverse=True)
        
        # Find the latest model in the most recent session
        dir_path = os.path.join(self.model_file, timestamp_dirs[1])
        pattern = os.path.join(dir_path, "episode_*.pth")
        model_files = glob.glob(pattern)
        
        if model_files:
            # Extract episode numbers and find the highest in this session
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
            self.q_network.load_state_dict(checkpoint['q_network'])
            self.target_network.load_state_dict(checkpoint['target_network'])
            self.epsilon = checkpoint.get('epsilon', INITIAL_EPSILON)
            print("[INFO] Model loaded successfully")
        else:
            print("[INFO] Model doesn't exist, creating new one")

    # this is the function that use the network output the action
    def Choose_Action(self, state):
        # Convert state to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # use epsilon greedy to get the action
        if random.random() <= self.epsilon:
            # if lower than epsilon, give a random value
            self.epsilon = max(FINAL_EPSILON, self.epsilon - (INITIAL_EPSILON - FINAL_EPSILON) / 10000)
            return random.randint(0, self.action_dim - 1)
        else:
            # if bigger than epsilon, give the argmax value
            self.epsilon = max(FINAL_EPSILON, self.epsilon - (INITIAL_EPSILON - FINAL_EPSILON) / 10000)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()

    # this the function that store the data in replay memory
    def Store_Data(self, state, action, reward, next_state, done):
        # generate a list with all 0,and set the action is 1
        one_hot_action = np.zeros(self.action_dim)
        one_hot_action[action] = 1
        # store all the elements
        self.replay_buffer.append((state, one_hot_action, reward, next_state, done))
        # if the length of replay_buffer is bigger than REPLAY_SIZE
        # delete the left value, make the len is stable
        if len(self.replay_buffer) > REPLAY_SIZE:
            self.replay_buffer.popleft()

    # train the network, update the parameters of Q_value
    def Train_Network(self, BATCH_SIZE, num_step, current_reward=None):
        # Step 1: obtain random minibatch from replay memory
        minibatch = random.sample(self.replay_buffer, BATCH_SIZE)
        
        state_batch = [data[0] for data in minibatch]
        action_batch = [data[1] for data in minibatch]
        reward_batch = [data[2] for data in minibatch]
        next_state_batch = [data[3] for data in minibatch]
        done_batch = [data[4] for data in minibatch]

        # Convert to numpy arrays first, then to tensors for better performance
        state_batch = torch.FloatTensor(np.array(state_batch)).to(self.device)
        action_batch = torch.FloatTensor(np.array(action_batch)).to(self.device)
        reward_batch = torch.FloatTensor(np.array(reward_batch)).to(self.device)
        next_state_batch = torch.FloatTensor(np.array(next_state_batch)).to(self.device)
        done_batch = torch.BoolTensor(np.array(done_batch)).to(self.device)

        # Step 2: calculate TD target values
        with torch.no_grad():
            next_q_values = self.target_network(next_state_batch)
            max_next_q_values = next_q_values.max(1)[0]
            target_q_values = reward_batch + (GAMMA * max_next_q_values * ~done_batch)

        # Step 3: calculate current Q values
        current_q_values = self.q_network(state_batch)
        action_q_values = torch.sum(current_q_values * action_batch, dim=1)

        # Step 4: calculate loss and update
        loss = self.criterion(action_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Log training metrics - call unified logging method
        if num_step % 100 == 0:
            self.log_training_metrics(num_step, loss.item(), current_reward)

    def Update_Target_Network(self):
        # update target Q network
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    # ==================== TENSORBOARD LOGGING METHODS ====================
    # Available metrics in TensorBoard:
    # Training/Loss - Training loss every 100 steps
    # Training/Step_Reward - Step reward during training every 100 steps  
    # Episode/Total_Reward - Total reward per episode
    # Episode/Average_Reward - Average reward per step in episode
    # Episode/Length - Number of steps per episode
    # Episode/Epsilon - Current epsilon (exploration rate)
    # Testing/Step_Reward - Step reward during testing
    
    def log_training_metrics(self, step, loss, reward=None):
        """
        Unified training metrics logging to TensorBoard
        Args:
            step: Current training step
            loss: Training loss value
            reward: Optional current step reward
        """
        if self.writer:
            self.writer.add_scalar('Training/Loss', loss, step)
            if reward is not None:
                self.writer.add_scalar('Training/Step_Reward', reward, step)
    
    def log_episode_metrics(self, episode, total_reward, episode_length, average_reward):
        """Log episode-level metrics to TensorBoard"""
        if self.writer:
            self.writer.add_scalar('Episode/Total_Reward', total_reward, episode)
            self.writer.add_scalar('Episode/Average_Reward', average_reward, episode)
            self.writer.add_scalar('Episode/Length', episode_length, episode)
            self.writer.add_scalar('Episode/Epsilon', self.epsilon, episode)
    
    def update_target_network(self):
        # Alias for consistency
        self.Update_Target_Network()

    # use for test
    def action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def save_model(self, episode=None):
        """Save model with episode number and timestamp"""
        if episode is not None:
            model_filename = f"episode_{episode:04d}.pth"
        else:
            model_filename = "latest_model.pth"
        
        model_path = os.path.join(self.current_session_dir, model_filename)
        
        checkpoint = {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'epsilon': self.epsilon,
            'optimizer': self.optimizer.state_dict(),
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
                # Get directory name (timestamp)
                dir_name = os.path.basename(os.path.dirname(model_file))
                models_info.append({
                    'path': model_file,
                    'episode': episode_num,
                    'session': dir_name
                })
        
        # Sort by episode number
        models_info.sort(key=lambda x: x['episode'], reverse=True)
        return models_info
        
    def close_writer(self):
        if self.writer:
            self.writer.close() 