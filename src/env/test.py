import cv2
import sys
import os
import numpy as np

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.env.observation import ObservationManager

# Global variables to store click coordinates
clicks = []
window_name = 'Blood Window - Click 4 corners (top-left, top-right, bottom-left, bottom-right)'

x_min, y_min, x_max, y_max = 0, 0, 0, 0

def mouse_callback(event, x, y, flags, param):
    """Mouse callback function to capture clicks"""
    global clicks
    global x_min, y_min, x_max, y_max
    
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x, y))
        print(f"Click {len(clicks)}: ({x}, {y})")
        
        # Draw a circle at the click point
        cv2.circle(param, (x, y), 5, (0, 255, 0), -1)
        cv2.imshow(window_name, param)
        
        if len(clicks) == 4:
            # Calculate window coordinates
            left_top, right_top, left_bottom, right_bottom = clicks
            
            # Extract coordinates
            x1, y1 = left_top
            x2, y2 = right_top
            x3, y3 = left_bottom
            x4, y4 = right_bottom
            
            # Calculate window bounds
            x_min = min(x1, x3)  # leftmost x
            y_min = min(y1, y2)  # topmost y
            x_max = max(x2, x4)  # rightmost x
            y_max = max(y3, y4)  # bottommost y
            
            
            print("\n" + "="*50)
            print("WINDOW COORDINATES CALCULATED:")
            print("="*50)
            print(f"Top-left corner: ({x1}, {y1})")
            print(f"Top-right corner: ({x2}, {y2})")
            print(f"Bottom-left corner: ({x3}, {y3})")
            print(f"Bottom-right corner: ({x4}, {y4})")
            print("-"*50)
            print(f"Window coordinates tuple: ({x_min}, {y_min}, {x_max}, {y_max})")
            print("="*50)
            
            # Draw the rectangle
            cv2.rectangle(param, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.imshow(window_name, param)
            
            print("\nPress any key to exit...")

# Create observation manager and capture screen
obs_manager = ObservationManager()
full_window = obs_manager.grab_screen()

# Create a copy for drawing
full_window_display = full_window.copy()

# Display the image and set up mouse callback
cv2.imshow(window_name, full_window_display)
cv2.setMouseCallback(window_name, mouse_callback, full_window_display)

print("Instructions:")
print("1. Click on the TOP-LEFT corner of the blood window")
print("2. Click on the TOP-RIGHT corner of the blood window") 
print("3. Click on the BOTTOM-LEFT corner of the blood window")
print("4. Click on the BOTTOM-RIGHT corner of the blood window")
print("The window coordinates will be calculated and displayed.")

cv2.waitKey(0)
cv2.destroyAllWindows()


region = (x_min, y_min, x_max, y_max)
blood_window = full_window[region[1]:region[3], region[0]:region[2]]
cv2.imshow('Blood Window', blood_window)
cv2.waitKey(0)




blood_window_canny = cv2.Canny(cv2.GaussianBlur(blood_window, (3, 3), 0), 0, 100)
value = blood_window_canny.argmax(axis=-1)
print(value)
print(np.mean(value))
print(np.median(value))

sys.exit()
