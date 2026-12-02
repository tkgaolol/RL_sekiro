"""
Configuration file for DQN Sekiro training
Contains all hyperparameters and settings for the DQN agent
"""

# =============================================================================
# IMAGE PROCESSING PARAMETERS
# =============================================================================
# Screen capture and preprocessing settings
# Training parameters
TRAIN_WIDTH = 224
TRAIN_HEIGHT = 224
# Shared game-client crop, expressed in alpha's 1280x720 reference coordinates.
FOCUS_REFERENCE_SIZE = (1280, 720)
FOCUS_RECT = (342, 58, 942, 658)  # Exclusive right/bottom edges.
YOLO_IMAGE_SIZE = 640  # Detector input; keep detail before policy resize.
POSE_TRACK_MAX_GAP_SECONDS = 2.5  # Covers normal RL action/wait intervals; reset clears tracking.

# Policy evaluation must use the same input shape as training.
TEST_WIDTH = TRAIN_WIDTH
TEST_HEIGHT = TRAIN_HEIGHT

# Common parameters
WIDTH = TRAIN_WIDTH    # Default to training values
HEIGHT = TRAIN_HEIGHT

# =============================================================================
# SHARED TRAINING AND COMBAT PARAMETERS
# =============================================================================
ACTION_NAMES = ('attack', 'defense', 'dodge', 'jump',
                'left_dodge', 'right_dodge', 'back_dodge', 'neutral')
ACTION_SIZE = len(ACTION_NAMES)
# Shortest tested pulse with 10/10 visible starts for all seven input actions in the settled arena.
DEFENSE_HOLD_SECONDS = 0.02
NEUTRAL_WAIT_SECONDS = 0.25  # Intentional idle time after release, before the next observation.
ACTION_HOLD_SECONDS = {
    'attack': .02, 'defense': DEFENSE_HOLD_SECONDS, 'dodge': .02,
    'jump': .02, 'left_dodge': .02, 'right_dodge': .02, 'back_dodge': .02,
}
# Current Genichiro profile: require a unique non-player match of both limits.
MEMORY_BOSS_MAX_HP = 9887
MEMORY_BOSS_MAX_POSTURE = 4083
# User-selected opening positions captured on 2026-11-02 14:31:51.
# Three consecutive reads matched exactly; both actors were at maximum HP.
RESET_POSITION = (-102.99018096923828, 53.90245819091797, 243.125)
RESET_BOSS_POSITION = (-115.906005859375, 54.07683181762695, 234.885986328125)
# Saved opening camera basis, same stationary opening positions. Radians.
RESET_CAMERA_YAW = -2.234001229121569
RESET_CAMERA_PITCH = 0.0
RESET_MAX_DISTANCE = 100.0  # Reject fixed-coordinate teleport outside this arena.
RESET_TIMEOUT_SECONDS = 30.0
RESET_DEATH_WAIT_SECONDS = 4.0  # Shared one-time protection wait before revival/teleport, alive or dead.
RESET_REVIVE_WAIT_SECONDS = 2.2
RESET_SETTLE_SECONDS = 2.0
RESET_PLAYER_POSITION_TOLERANCE = 0.75
RESET_BOSS_POSITION_TOLERANCE = 1.5  # Boss AI may move during the settle interval.
# Weights apply to normalized [0, 1] changes, in training AND evaluation.
SELF_HP_WEIGHT = 150.0
BOSS_HP_WEIGHT = 1000.0
SELF_POSTURE_WEIGHT = 10.0
BOSS_POSTURE_WEIGHT = 100.0
PLAYER_REFILL_PENALTY = 100.0
PLAYER_DEATH_PENALTY = 100.0
BOSS_REFILL_REWARD = 150.0
MIKIRI_COUNTER_REWARD = 40.0
PERFECT_DEFLECT_REWARD = 40.0
NORMAL_DEFLECT_REWARD = 20.0
PLAYER_REFILL_HP_RATIO = 0.30  # Refill living player below this ratio; not invincibility.
BOSS_REFILL_HP_RATIO = 0.40
EPISODES = 3000           # Total number of training episodes

# =============================================================================
# FILE PATH PARAMETERS
# =============================================================================
# Model and logging directories
DQN_MODEL_PATH = "logs/dqn_model/"
DQN_LOG_PATH = "logs/dqn_logs/"

# PPO model and logging directories
PPO_MODEL_PATH = "logs/ppo_model/"
PPO_LOG_PATH = "logs/ppo_logs/"

# =============================================================================
# REWARD SYSTEM PARAMETERS
# =============================================================================
# Four active weights are declared above; no fixed bonuses or pixel thresholds.

MIN_SELF_BLOOD_ALIVE = 1          # Minimum self blood to be considered alive

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def set_training_mode():
    """Set parameters optimized for training"""
    global WIDTH, HEIGHT
    WIDTH = TRAIN_WIDTH
    HEIGHT = TRAIN_HEIGHT

def set_testing_mode():
    """Set parameters optimized for testing/inference"""
    global WIDTH, HEIGHT
    WIDTH = TEST_WIDTH
    HEIGHT = TEST_HEIGHT
