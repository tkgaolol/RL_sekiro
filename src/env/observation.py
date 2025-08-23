"""
Observation module for Sekiro environment
Handles screen capture, preprocessing, and blood detection
"""

import cv2
import numpy as np
import win32gui, win32ui, win32con, win32api
from src.config import *
import sys

class ObservationManager:
    """Manages screen capture and preprocessing for the Sekiro environment"""
    
    def __init__(self):
        self.width = WIDTH
        self.height = HEIGHT
        self.window_size = WINDOW_SIZE
        self.blood_window = BLOOD_WINDOW
        self.rigidity_window = RIGIDITY_WINDOW
        # self.last_boss_rigidity = 0
        
    def grab_screen(self, region=None):

        hwin = win32gui.GetDesktopWindow()

        if region:
                left,top,x2,y2 = region
                width = x2 - left + 1
                height = y2 - top + 1
        else:
            width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
            height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
            left = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
            top = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)

        hwindc = win32gui.GetWindowDC(hwin)
        srcdc = win32ui.CreateDCFromHandle(hwindc)
        memdc = srcdc.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(srcdc, width, height)
        memdc.SelectObject(bmp)
        memdc.BitBlt((0, 0), (width, height), srcdc, (left, top), win32con.SRCCOPY)
        
        signedIntsArray = bmp.GetBitmapBits(True)
        img = np.fromstring(signedIntsArray, dtype='uint8')
        img.shape = (height,width,4)

        srcdc.DeleteDC()
        memdc.DeleteDC()
        win32gui.ReleaseDC(hwin, hwindc)
        win32gui.DeleteObject(bmp.GetHandle())

        return img
    
    def get_screen_state(self):
        """
        Capture and preprocess the main game screen
        Returns: Preprocessed screen as numpy array (C, H, W) format for PyTorch
        """
        # # Capture screen and convert to grayscale
        # screen_gray = cv2.cvtColor(self.grab_screen(self.window_size), cv2.COLOR_BGR2GRAY)
        
        # # Resize to target dimensions
        # screen_resized = cv2.resize(screen_gray, (self.width, self.height))

        screen= self.grab_screen(self.window_size)
        screen_bgr = cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR)  # Convert from BGRA to BGR (remove alpha channel)
        screen_resized = cv2.resize(screen_bgr, (self.width, self.height))
        
        # Reshape and transpose for PyTorch (C, H, W) format
        screen_processed = np.array(screen_resized).reshape(-1, self.height, self.width, 3)[0]
        screen_processed = np.transpose(screen_processed, (2, 0, 1))  # Convert from (H, W, C) to (C, H, W)
        
        return screen_processed
    
    def get_blood_window(self):
        """
        Capture the blood window for blood detection
        Returns: Blood window as grayscale image
        """
        blood_window_gray = cv2.cvtColor(self.grab_screen(self.blood_window), cv2.COLOR_BGR2GRAY)
        return blood_window_gray
    
    def get_rigidity_window(self):
        """
        Capture the rigidity window for rigidity detection
        Returns: Rigidity window as grayscale image
        """
        rigidity_window_gray = cv2.cvtColor(self.grab_screen(self.rigidity_window), cv2.COLOR_BGR2GRAY)
        return rigidity_window_gray
    
    def count_self_blood(self, blood_window_gray):
        """
        Count self blood from blood window
        Args:
            blood_window_gray: Grayscale blood window image
        Returns: Self blood count
        """
        self_blood = 0
        self_blood = int(sum((blood_window_gray[SELF_BLOOD_Y][SELF_BLOOD_X_START:SELF_BLOOD_X_END]>SELF_BLOOD_GRAY_MIN ) \
                             & (blood_window_gray[SELF_BLOOD_Y][SELF_BLOOD_X_START:SELF_BLOOD_X_END]< SELF_BLOOD_GRAY_MAX )))
        return self_blood
    
    def count_boss_blood(self, blood_window_gray):
        """
        Count boss blood from blood window
        Args:
            blood_window_gray: Grayscale blood window image
        Returns: Boss blood count
        """
        boss_blood = 0
        boss_blood = int(sum((blood_window_gray[BOSS_BLOOD_Y][BOSS_BLOOD_X_START:BOSS_BLOOD_X_END]>BOSS_BLOOD_GRAY_MIN ) \
                             & (blood_window_gray[BOSS_BLOOD_Y][BOSS_BLOOD_X_START:BOSS_BLOOD_X_END]< BOSS_BLOOD_GRAY_MAX )))
        return boss_blood
    
    def count_self_rigidity(self, rigidity_window_gray):
        """
        Count self rigidity from rigidity window
        Args:
            rigidity_window_gray: Grayscale rigidity window image
        Returns: Self rigidity count
        """
        self_rigidity = 0
        if sum(rigidity_window_gray[SELF_RIGIDITY_Y][SELF_RIGIDITY_X_START:SELF_RIGIDITY_X_END][SELF_RIGIDITY_X_MID:SELF_RIGIDITY_X_MID+2] >= SELF_RIGIDITY_GRAY_MID_MIN_1) >= 1 or sum(rigidity_window_gray[SELF_RIGIDITY_Y][SELF_RIGIDITY_X_START:SELF_RIGIDITY_X_END][SELF_RIGIDITY_X_MID:SELF_RIGIDITY_X_MID+2] >= SELF_RIGIDITY_GRAY_MID_MIN_2) >= 1:
            self_rigidity = int(sum((rigidity_window_gray[SELF_RIGIDITY_Y][SELF_RIGIDITY_X_START:SELF_RIGIDITY_X_END]>SELF_RIGIDITY_GRAY_MIN ) \
                                & (rigidity_window_gray[SELF_RIGIDITY_Y][SELF_RIGIDITY_X_START:SELF_RIGIDITY_X_END]< SELF_RIGIDITY_GRAY_MAX )))
        return self_rigidity
    
    def count_boss_rigidity(self, rigidity_window_gray):
        """
        Count boss rigidity from rigidity window
        Args:
            rigidity_window_gray: Grayscale rigidity window image
        Returns: Boss rigidity count
        """
        boss_rigidity = 0
        if sum(rigidity_window_gray[BOSS_RIGIDITY_Y][BOSS_RIGIDITY_X_START:BOSS_RIGIDITY_X_END][BOSS_RIGIDITY_X_MID:BOSS_RIGIDITY_X_MID+2] >= BOSS_RIGIDITY_GRAY_MID_MIN) >= 1:
            boss_rigidity = int(sum((rigidity_window_gray[BOSS_RIGIDITY_Y][BOSS_RIGIDITY_X_START:BOSS_RIGIDITY_X_END]>BOSS_RIGIDITY_GRAY_MIN ) \
                                & (rigidity_window_gray[BOSS_RIGIDITY_Y][BOSS_RIGIDITY_X_START:BOSS_RIGIDITY_X_END]< BOSS_RIGIDITY_GRAY_MAX )))
        return boss_rigidity
    
    def get_blood_counts(self):
        """
        Get both self and boss blood counts
        Returns: Tuple of (self_blood, boss_blood)
        """
        blood_window_gray = self.get_blood_window()
        self_blood = self.count_self_blood(blood_window_gray)
        boss_blood = self.count_boss_blood(blood_window_gray)
        return self_blood, boss_blood 
    
    def get_rigidity_counts(self):
        """
        Get both self and boss rigidity counts
        Returns: Tuple of (self_rigidity, boss_rigidity)
        """
        rigidity_window_gray = self.get_rigidity_window()
        # self_rigidity = self.count_self_rigidity(rigidity_window_gray)
        boss_rigidity = self.count_boss_rigidity(rigidity_window_gray)
        # if boss_rigidity - self.last_boss_rigidity > 100:
        #     cv2.imwrite("last_rigidity_window_gray.png", self.last_rigidity_window_gray)
        #     cv2.imwrite("rigidity_window_gray.png", rigidity_window_gray)
        #     sys.exit()
        # self.last_boss_rigidity = boss_rigidity
        # self.last_rigidity_window_gray = rigidity_window_gray
        # return self_rigidity, boss_rigidity
        return boss_rigidity
