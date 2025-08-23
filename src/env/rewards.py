"""
Rewards module for Sekiro environment
Handles reward calculation and game state detection
"""

from src.config import *


class RewardManager:
    """Manages reward calculation and game state detection for the Sekiro environment"""
    
    def __init__(self):
        self.stop_consecutive_damage = 0  # Prevents consecutive frame damage calculation
        self.emergency_break_count = 0    # Emergency break counter
    
    # def calculate_reward(self, boss_blood, next_boss_blood, self_blood, next_self_blood, self_rigidity, next_self_rigidity, boss_rigidity, next_boss_rigidity):
    def calculate_reward(self, boss_blood, next_boss_blood, self_blood, next_self_blood, boss_rigidity, next_boss_rigidity):    
        """
        Calculate reward based on blood changes and determine if episode is done
        
        Args:
            boss_blood: Current boss blood count
            next_boss_blood: Next boss blood count
            self_blood: Current self blood count  
            next_self_blood: Next self blood count
            self_rigidity: Current self rigidity count
            next_self_rigidity: Next self rigidity count
            boss_rigidity: Current boss rigidity count
            next_boss_rigidity: Next boss rigidity count
        Returns:
            Tuple of (reward, done, emergency_break_triggered)
        """
        # Check for death states
        if next_self_blood < MIN_SELF_BLOOD_ALIVE:  # Player death
            print("[INFO] Self dead")
            if self.emergency_break_count < EMERGENCY_BREAK_THRESHOLD:
                self.emergency_break_count += 1
                return DEATH_PENALTY, True, False
            else:
                # Emergency break triggered
                self.emergency_break_count = EMERGENCY_BREAK_VALUE
                return DEATH_PENALTY, True, True
                
        elif next_boss_blood - boss_blood > BOSS_BLOOD_DEATH_INCREASE:  # Boss death
            print("[INFO] Boss dead")
            if self.emergency_break_count < EMERGENCY_BREAK_THRESHOLD:
                self.emergency_break_count += 1
                return BOSS_KILL_REWARD, False, False
            else:
                # Emergency break triggered
                self.emergency_break_count = EMERGENCY_BREAK_VALUE
                return BOSS_KILL_REWARD, False, True
        
        # Normal gameplay rewards
        else:
            self_blood_reward = 0
            boss_blood_reward = 0
            # self_rigidity_reward = 0
            boss_rigidity_reward = 0
            
            # Self damage penalty (prevent consecutive damage calculation)
            if self_blood - next_self_blood >= SELF_DAMAGE_THRESHOLD:
                if self.stop_consecutive_damage == 0:
                    self_blood_reward = SELF_DAMAGE_PENALTY
                    self.stop_consecutive_damage = 1
            else:
                self.stop_consecutive_damage = 0
            
            # Boss damage reward
            if boss_blood - next_boss_blood >= BOSS_DAMAGE_THRESHOLD:
                boss_blood_reward = BOSS_DAMAGE_REWARD
            
            # # Self rigidity penalty (prevent consecutive rigidity calculation)
            # if next_self_rigidity - self_rigidity >= SELF_RIGIDITY_DAMAGE_THRESHOLD:
            #     if self.stop_consecutive_damage == 0:
            #         self_rigidity_reward = SELF_RIGIDITY_PENALTY
            #         self.stop_consecutive_damage = 1
            # else:
            #     self.stop_consecutive_damage = 0
            
            # Boss rigidity reward
            if next_boss_rigidity - boss_rigidity >= BOSS_RIGIDITY_DAMAGE_THRESHOLD:
                boss_rigidity_reward = BOSS_RIGIDITY_REWARD
            
            # total_reward = self_blood_reward + boss_blood_reward + self_rigidity_reward + boss_rigidity_reward
            total_reward = self_blood_reward + boss_blood_reward + boss_rigidity_reward

            if total_reward == 0:
                total_reward = IDLE_PENALTY
            self.emergency_break_count = 0  # Reset emergency break counter
            
            return total_reward, False, False
    
    def reset(self):
        """Reset the reward manager state"""
        self.stop_consecutive_damage = 0
        # Note: We don't reset emergency_break_count as it persists across episodes
    
    def is_emergency_break_triggered(self):
        """Check if emergency break is currently triggered"""
        return self.emergency_break_count == EMERGENCY_BREAK_VALUE
    
    def get_emergency_break_count(self):
        """Get current emergency break count"""
        return self.emergency_break_count 