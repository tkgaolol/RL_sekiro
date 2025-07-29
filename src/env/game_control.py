"""
Game control module for Sekiro environment
Handles game restart, pause/unpause, and other control utilities
"""

import time
import cv2
import numpy as np
import src.env.directkeys as directkeys
import win32api as wapi
from src.env.observation import ObservationManager
from src.config import *


class GameController:
    """Manages game control operations like restart and pause"""
    
    def __init__(self):
        self.paused = True  # Start paused by default
        self.keyList = ["\b"]
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ 123456789,.'£$/\\":
            self.keyList.append(char)
        # self.observation_manager = ObservationManager()

    # def check_for_white_spot(self, screen_gray, threshold=None, min_area=None, max_area=None):
    #     """
    #     Check if there's a bright white spot in the screen
    #     Args:
    #         screen_gray: Grayscale screen image
    #         threshold: Brightness threshold for white spot detection (0-255)
    #         min_area: Minimum area for white spot to be considered valid
    #     Returns:
    #         bool: True if white spot found, False otherwise
    #     """
    #     # Use config values if not provided
    #     if threshold is None:
    #         threshold = WHITE_SPOT_THRESHOLD
    #     if min_area is None:
    #         min_area = WHITE_SPOT_MIN_AREA
    #     if max_area is None:
    #         max_area = WHITE_SPOT_MAX_AREA
            
    #     # Create binary mask for bright pixels
    #     _, binary = cv2.threshold(screen_gray, threshold, 255, cv2.THRESH_BINARY)
        
    #     # Find contours of bright regions
    #     contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
    #     # Check if any contour has sufficient area
    #     for contour in contours:
    #         area = cv2.contourArea(contour)
    #         if area == 6: 
    #             return True
        
    #     return False
    
    # def move_screen_left_and_lock(self, max_attempts=None):
    #     """
    #     Move screen left and lock until screen changed
    #     Args:
    #         max_attempts: Maximum number of attempts to find screen changed
    #     Returns:
    #         bool: True if screen changed, False if max attempts reached
    #     """
    #     # Use config values if not provided
    #     if max_attempts is None:
    #         max_attempts = LOCK_CHECK_MAX_ATTEMPTS
            
    #     print("[INFO] Starting lock checking and screen movement")
        
    #     for attempt in range(max_attempts):
    #         # Lock vision
    #         last_screen_gray = cv2.cvtColor(self.observation_manager.grab_screen(self.observation_manager.window_size), cv2.COLOR_BGR2GRAY)
    #         directkeys.lock_vision()
    #         time.sleep(LOCK_CHECK_DELAY)
            
    #         # Capture screen and check for screen change
    #         screen_gray = cv2.cvtColor(self.observation_manager.grab_screen(self.observation_manager.window_size), cv2.COLOR_BGR2GRAY)

    #         diff = cv2.absdiff(last_screen_gray, screen_gray)
    #         if diff.sum() > 1000000:
    #             print(f"[INFO] Screen changed on attempt {attempt + 1}")
    #             return True
            
    #         # If no screen changed, move screen left
    #         print(f"[INFO] No screen changed, moving screen left (attempt {attempt + 1}/{max_attempts})")
    #         directkeys.turn_left(LOCK_TURN_DURATION)  # Turn left for configured duration
    #         time.sleep(LOCK_CHECK_DELAY)
        
    #     print(f"[WARNING] Screen not changed after {max_attempts} attempts")
    #     return False
    
    def restart_game(self):
        """Restart the game after death or episode end"""
        print("[INFO] Restarting game")
        time.sleep(8)

        directkeys.lock_vision()
        time.sleep(0.2)
        directkeys.attack()
        print("[INFO] 开始新一轮")
        
        # # Perform lock checking with screen movement
        # lock_success = self.move_screen_left_and_lock()
        
        # if lock_success:
        #     print("[INFO] Lock successful, proceeding with attack")
        #     time.sleep(0.2)
        #     directkeys.attack()
        #     print("[INFO] New round started")
        # else:
        #     print("[WARNING] Lock failed, pausing game")
        #     self.paused = True
            
    
    def key_check(self):
        keys = []
        for key in self.keyList:
            if wapi.GetAsyncKeyState(ord(key)):
                keys.append(key)
        return keys
    
    def handle_pause(self):
        """
        Handle pause/unpause functionality using 'T' key
        Returns: Current pause state
        """
        keys = self.key_check()
        if 'T' in keys:
            if self.paused:
                self.paused = False
                print('[INFO] Game resumed')
                time.sleep(1)
            else:
                self.paused = True
                print('[INFO] Game paused')
                time.sleep(1)
        
        if self.paused:
            print('[INFO] Game is paused')
            while True:
                keys = self.key_check()
                if 'T' in keys:
                    if self.paused:
                        self.paused = False
                        print('[INFO] Game resumed')
                        time.sleep(1)
                        break
                    else:
                        self.paused = True
                        time.sleep(1)
        
        return self.paused
    
    def is_paused(self):
        """Check if game is currently paused"""
        return self.paused
    
    def set_paused(self, paused):
        """Set pause state"""
        self.paused = paused
    
    def wait_for_unpause(self):
        """Wait until game is unpaused"""
        while self.paused:
            self.handle_pause() 