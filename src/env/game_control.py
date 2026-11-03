"""
Game control module for Sekiro environment
Handles window focus and training pause controls
"""

import time
import win32api as wapi
import win32gui
import win32con


class GameController:
    """Manages window focus and training pause controls"""
    
    def __init__(self):
        self.paused = True  # Start paused by default
        self.keyList = ["\b"]
        for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ 123456789,.'£$/\\":
            self.keyList.append(char)

    def focus_game(self):
        """Focus gameplay without guessing whether Esc currently opens or closes a menu."""
        handle = win32gui.FindWindow(None, 'Sekiro')
        if not handle:
            raise RuntimeError('Sekiro window not found')
        win32gui.ShowWindow(handle, win32con.SW_RESTORE)
        if win32gui.GetForegroundWindow() != handle:
            win32gui.SetForegroundWindow(handle)
        if win32gui.GetForegroundWindow() != handle:
            raise RuntimeError('Could not focus Sekiro; reset cancelled')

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
