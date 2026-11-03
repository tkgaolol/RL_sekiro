"""
Observation module for Sekiro environment
Handles screen capture and policy image preprocessing
"""

import cv2
import ctypes
import numpy as np
import win32gui, win32ui, win32con, win32api
from src import config
from src.observation_input import crop_focus, policy_image

class ObservationManager:
    """Manages screen capture and preprocessing for the Sekiro environment"""
    
    def __init__(self):
        self.width = config.WIDTH
        self.height = config.HEIGHT
        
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
        """CHW BGR uint8 from the shared, client-relative focus crop."""
        focus, _ = crop_focus(self.get_client_frame())
        return policy_image(focus, self.width, self.height)

    def get_client_frame(self):
        ctypes.windll.user32.SetProcessDPIAware()
        handle = win32gui.FindWindow(None, 'Sekiro')
        if not handle or win32gui.IsIconic(handle):
            raise RuntimeError('Sekiro must be open and unminimized for observation')
        if win32gui.GetForegroundWindow() != handle:
            raise RuntimeError('Sekiro must be foreground for observation')
        _, _, width, height = win32gui.GetClientRect(handle)
        if width < 320 or height < 240:
            raise RuntimeError('Sekiro client area is not ready')
        x, y = win32gui.ClientToScreen(handle, (0, 0))
        # grab_screen uses inclusive desktop edges; shared crop uses exclusive edges.
        frame = self.grab_screen((x, y, x + width - 1, y + height - 1))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
