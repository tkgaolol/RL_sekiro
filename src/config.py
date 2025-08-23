"""
Configuration file for DQN Sekiro training
Contains all hyperparameters and settings for the DQN agent
"""

# =============================================================================
# IMAGE PROCESSING PARAMETERS
# =============================================================================
# Screen capture and preprocessing settings
# Training parameters
TRAIN_WIDTH = 120  #480,240,120,60,30
TRAIN_HEIGHT = 125  #500,250,125,62,31
TRAIN_WINDOW_SIZE = (290, 50, 770, 550)  # Screen capture coordinates (x1, y1, x2, y2)

# Testing parameters (smaller for faster processing)
TEST_WIDTH = 480
TEST_HEIGHT = 500  
TEST_WINDOW_SIZE = (290, 50, 770, 550)   # Slightly different y coordinate for testing

# Common parameters
WIDTH = TRAIN_WIDTH    # Default to training values
HEIGHT = TRAIN_HEIGHT
WINDOW_SIZE = TRAIN_WINDOW_SIZE
BLOOD_WINDOW = (67, 91, 401, 562)   # Blood detection coordinates (x1, y1, x2, y2)
RIGIDITY_WINDOW = (320, 71, 725, 540)   # Rigidity detection coordinates (x1, y1, x2, y2)

# =============================================================================
# DQN TRAINING PARAMETERS
# =============================================================================
# Core DQN hyperparameters
# ACTION_SIZE = 25           # Number of available actions [5 directions × 5 actions = 25 combinations]
ACTION_SIZE = 6           # Number of available actions [1 direction + 5 actions]
EPISODES = 3000           # Total number of training episodes
BATCH_SIZE = 16           # Batch size for neural network training
UPDATE_STEP = 50          # Steps between target network updates

# =============================================================================
# FILE PATH PARAMETERS
# =============================================================================
# Model and logging directories
DQN_MODEL_PATH = "dqn_model/"
DQN_LOG_PATH = "dqn_logs/"

# PPO model and logging directories
PPO_MODEL_PATH = "ppo_model/"
PPO_LOG_PATH = "ppo_logs/"

# =============================================================================
# REWARD SYSTEM PARAMETERS
# =============================================================================
# Reward values for different game states
DEATH_PENALTY = -30       # Penalty for player death
BOSS_KILL_REWARD = 50     # Reward for killing the boss
SELF_DAMAGE_PENALTY = -5  # Penalty for taking damage
SELF_RIGIDITY_PENALTY = -5  # Penalty for taking rigidity damage
IDLE_PENALTY = -1        # Penalty for idling

# Training vs Testing boss damage rewards
TRAIN_BOSS_DAMAGE_REWARD = 15    # Reward for dealing damage to boss (training)
TEST_BOSS_DAMAGE_REWARD = 4     # Reward for dealing damage to boss (testing - lower for more conservative play)
BOSS_DAMAGE_REWARD = TRAIN_BOSS_DAMAGE_REWARD  # Default to training value

# Training vs Testing boss rigidity rewards
TRAIN_BOSS_RIGIDITY_REWARD = 15    # Reward for dealing rigidity to boss (training)
TEST_BOSS_RIGIDITY_REWARD = 4     # Reward for dealing rigidity to boss (testing - lower for more conservative play)
BOSS_RIGIDITY_REWARD = TRAIN_BOSS_RIGIDITY_REWARD  # Default to training value

# Damage detection thresholds
SELF_DAMAGE_THRESHOLD = 20    # Minimum self blood loss to trigger penalty
BOSS_DAMAGE_THRESHOLD = 4    # Minimum boss blood loss to trigger reward
SELF_RIGIDITY_DAMAGE_THRESHOLD = 10    # Minimum self rigidity loss to trigger penalty
BOSS_RIGIDITY_DAMAGE_THRESHOLD = 10    # Minimum boss rigidity loss to trigger reward

# =============================================================================
# BLOOD DETECTION PARAMETERS
# =============================================================================
# Blood count detection settings
SELF_BLOOD_GRAY_MIN = 70      # Minimum gray value for self blood detection
SELF_BLOOD_GRAY_MAX = 85      # Maximum gray value for self blood detection
BOSS_BLOOD_GRAY_MIN = 45      # Minimum gray value for boss blood detection
BOSS_BLOOD_GRAY_MAX = 70      # Maximum gray value for boss blood detection


# Blood bar coordinates (relative to blood window)
SELF_BLOOD_Y = 469           # Y coordinate for self blood bar
SELF_BLOOD_X_START = 4       # Start X coordinate for self blood bar
SELF_BLOOD_X_END = 331       # End X coordinate for self blood bar

BOSS_BLOOD_Y = 2             # Y coordinate for boss blood bar
BOSS_BLOOD_X_START = 2       # Start X coordinate for boss blood bar
BOSS_BLOOD_X_END = 218       # End X coordinate for boss blood bar

# =============================================================================
# RIGIDITY DETECTION PARAMETERS
# =============================================================================
# Rigidity count detection settings
SELF_RIGIDITY_GRAY_MIN = 100      # Minimum gray value for self rigidity detection
SELF_RIGIDITY_GRAY_MAX = 180      # Maximum gray value for self rigidity detection
SELF_RIGIDITY_GRAY_MID_MIN_1 = 170
SELF_RIGIDITY_GRAY_MID_MIN_2 = 220
BOSS_RIGIDITY_GRAY_MIN = 100      # Minimum gray value for boss rigidity detection
BOSS_RIGIDITY_GRAY_MAX = 180      # Maximum gray value for boss rigidity detection
BOSS_RIGIDITY_GRAY_MID_MIN = 220

# Rigidity bar coordinates (relative to rigidity window)
SELF_RIGIDITY_Y = 466           # Y coordinate for self rigidity bar
SELF_RIGIDITY_X_START = 94       # Start X coordinate for self rigidity bar
SELF_RIGIDITY_X_END = 309       # End X coordinate for self rigidity bar
SELF_RIGIDITY_X_MID = 106

BOSS_RIGIDITY_Y = 3             # Y coordinate for boss rigidity bar
BOSS_RIGIDITY_X_START = 12       # Start X coordinate for boss rigidity bar
BOSS_RIGIDITY_X_END = 387       # End X coordinate for boss rigidity bar
BOSS_RIGIDITY_X_MID = 188

# =============================================================================
# LOCK DETECTION PARAMETERS
# =============================================================================
# Screen changed detection settings for lock checking
WHITE_SPOT_THRESHOLD = 190       # Brightness threshold for white spot detection (0-255)
WHITE_SPOT_MIN_AREA = 5          # Minimum area for white spot to be considered valid
WHITE_SPOT_MAX_AREA = 10         # Maximum area for white spot to be considered valid
LOCK_CHECK_MAX_ATTEMPTS = 10     # Maximum number of attempts to find screen changed
LOCK_TURN_DURATION = 0.5         # Duration to turn left when no screen changed found (seconds)
LOCK_CHECK_DELAY = 0.5           # Delay between lock attempts (seconds)

# =============================================================================
# EMERGENCY BREAK PARAMETERS
# =============================================================================
# Emergency break system to prevent erroneous training
EMERGENCY_BREAK_THRESHOLD = 2      # Number of consecutive deaths/wins before emergency break
EMERGENCY_BREAK_VALUE = 100        # Value to set when emergency break is triggered

# =============================================================================
# GAME STATE PARAMETERS
# =============================================================================
# Thresholds for game state detection
MIN_SELF_BLOOD_ALIVE = 1          # Minimum self blood to be considered alive
BOSS_BLOOD_DEATH_INCREASE = 60    # Boss blood increase indicating boss death (due to reset)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def set_training_mode():
    """Set parameters optimized for training"""
    global WIDTH, HEIGHT, WINDOW_SIZE, BOSS_DAMAGE_REWARD, BOSS_RIGIDITY_REWARD
    WIDTH = TRAIN_WIDTH
    HEIGHT = TRAIN_HEIGHT
    WINDOW_SIZE = TRAIN_WINDOW_SIZE
    BOSS_DAMAGE_REWARD = TRAIN_BOSS_DAMAGE_REWARD
    BOSS_RIGIDITY_REWARD = TRAIN_BOSS_RIGIDITY_REWARD

def set_testing_mode():
    """Set parameters optimized for testing/inference"""
    global WIDTH, HEIGHT, WINDOW_SIZE, BOSS_DAMAGE_REWARD, BOSS_RIGIDITY_REWARD
    WIDTH = TEST_WIDTH
    HEIGHT = TEST_HEIGHT
    WINDOW_SIZE = TEST_WINDOW_SIZE
    BOSS_DAMAGE_REWARD = TEST_BOSS_DAMAGE_REWARD
    BOSS_RIGIDITY_REWARD = TEST_BOSS_RIGIDITY_REWARD