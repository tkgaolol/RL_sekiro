import ctypes
import time
from src import config

SendInput = ctypes.windll.user32.SendInput

dk = {
    "1":            0x02,
    "2":            0x03,
    "3":            0x04,
    "4":            0x05,
    "5":            0x06,
    "6":            0x07,
    "7":            0x08,
    "8":            0x09,
    "9":            0x0A,
    "0":            0x0B,

    "NUMPAD1":      0x4F,       "NP1":      0x4F,
    "NUMPAD2":      0x50,       "NP2":      0x50,
    "NUMPAD3":      0x51,       "NP3":      0x51,
    "NUMPAD4":      0x4B,       "NP4":      0x4B,
    "NUMPAD5":      0x4C,       "NP5":      0x4C,
    "NUMPAD6":      0x4D,       "NP6":      0x4D,
    "NUMPAD7":      0x47,       "NP7":      0x47,
    "NUMPAD8":      0x48,       "NP8":      0x48,
    "NUMPAD9":      0x49,       "NP9":      0x49,
    "NUMPAD0":      0x52,       "NP0":      0x52,
    "DIVIDE":       0xB5,       "NPDV":     0xB5,
    "MULTIPLY":     0x37,       "NPM":      0x37,
    "SUBSTRACT":    0x4A,       "NPS":      0x4A,
    "ADD":          0x4E,       "NPA":      0x4E,
    "DECIMAL":      0x53,       "NPDC":     0x53,
    "NUMPADENTER":  0x9C,       "NPE":      0x9C,

    "A":            0x1E,
    "B":            0x30,
    "C":            0x2E,
    "D":            0x20,
    "E":            0x12,
    "F":            0x21,
    "G":            0x22,
    "H":            0x23,
    "I":            0x17,
    "J":            0x24,
    "K":            0x25,
    "L":            0x26,
    "M":            0x32,
    "N":            0x31,
    "O":            0x18,
    "P":            0x19,
    "Q":            0x10,
    "R":            0x13,
    "S":            0x1F,
    "T":            0x14,
    "U":            0x16,
    "V":            0x2F,
    "W":            0x11,
    "X":            0x2D,
    "Y":            0x15,
    "Z":            0x2C,

    "F1":           0x3B,
    "F2":           0x3C,
    "F3":           0x3D,
    "F4":           0x3E,
    "F5":           0x3F,
    "F6":           0x40,
    "F7":           0x41,
    "F8":           0x42,
    "F9":           0x43,
    "F10":          0x44,
    "F11":          0x57,
    "F12":          0x58,

    "UP":           0xC8,
    "LEFT":         0xCB,
    "RIGHT":        0xCD,
    "DOWN":         0xD0,

    "ESC":          0x01,
    "SPACE":        0x39,       "SPC":      0x39,
    "RETURN":       0x1C,       "ENT":      0x1C,
    "INSERT":       0xD2,       "INS":      0xD2,
    "DELETE":       0xD3,       "DEL":      0xD3,
    "HOME":         0xC7,
    "END":          0xCF,
    "PRIOR":        0xC9,       "PGUP":     0xC9,
    "NEXT":         0xD1,       "PGDN":     0xD1,
    "BACK":         0x0E,
    "TAB":          0x0F,
    "LCONTROL":     0x1D,       "LCTRL":    0x1D,
    "RCONTROL":     0x9D,       "RCTRL":    0x9D,
    "LSHIFT":       0x2A,       "LSH":      0x2A,
    "RSHIFT":       0x36,       "RSH":      0x36,
    "LMENU":        0x38,       "LALT":     0x38,
    "RMENU":        0xB8,       "RALT":     0xB8,
    "LWIN":         0xDB,
    "RWIN":         0xDC,
    "APPS":         0xDD,
    "CAPITAL":      0x3A,       "CAPS":     0x3A,
    "NUMLOCK":      0x45,       "NUM":      0x45,
    "SCROLL":       0x46,       "SCR":      0x46,

    "MINUS":        0x0C,       "MIN":      0x0C,
    "LBRACKET":     0x1A,       "LBR":      0x1A,
    "RBRACKET":     0x1B,       "RBR":      0x1B,
    "SEMICOLON":    0x27,       "SEM":      0x27,
    "APOSTROPHE":   0x28,       "APO":      0x28,
    "GRAVE":        0x29,       "GRA":      0x29,
    "BACKSLASH":    0x2B,       "BSL":      0x2B,
    "COMMA":        0x33,       "COM":      0x33,
    "PERIOD":       0x34,       "PER":      0x34,
    "SLASH":        0x35,       "SLA":      0x35,
}

# C struct redefinitions 
PUL = ctypes.POINTER(ctypes.c_ulong)
class KeyBdInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_short),
                ("wParamH", ctypes.c_ushort)]

class MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time",ctypes.c_ulong),
                ("dwExtraInfo", PUL)]

class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput),
                 ("mi", MouseInput),
                 ("hi", HardwareInput)]

class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong),
                ("ii", Input_I)]

# Actuals Functions

def PressKey(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.ki = KeyBdInput( 0, hexKeyCode, 0x0008, 0, ctypes.pointer(extra) )
    x = Input( ctypes.c_ulong(1), ii_ )
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))

def ReleaseKey(hexKeyCode):
    extra = ctypes.c_ulong(0)
    ii_ = Input_I()
    ii_.ki = KeyBdInput( 0, hexKeyCode, 0x0008 | 0x0002, 0, ctypes.pointer(extra) )
    x = Input( ctypes.c_ulong(1), ii_ )
    ctypes.windll.user32.SendInput(1, ctypes.pointer(x), ctypes.sizeof(x))
    
    
def defense():
    try:
        PressKey(dk["M"])
        time.sleep(config.DEFENSE_HOLD_SECONDS)
    finally:
        ReleaseKey(dk["M"])
    
def attack():
    PressKey(dk["J"])
    time.sleep(0.05)
    ReleaseKey(dk["J"])
    #time.sleep(0.1)
    
def go_forward():
    PressKey(dk["W"])
    time.sleep(0.4)
    ReleaseKey(dk["W"])
    
def go_back():
    PressKey(dk["S"])
    time.sleep(0.4)
    ReleaseKey(dk["S"])
    
def go_left():
    PressKey(dk["A"])
    time.sleep(0.4)
    ReleaseKey(dk["A"])
    
def go_right():
    PressKey(dk["D"])
    time.sleep(0.4)
    ReleaseKey(dk["D"])
    
def jump():
    PressKey(dk["SPACE"])
    time.sleep(0.1)
    ReleaseKey(dk["SPACE"])
    #time.sleep(0.1)
    
def dodge():#闪避
    PressKey(dk["LSHIFT"])
    time.sleep(0.1)
    ReleaseKey(dk["LSHIFT"])
    #time.sleep(0.1)
    
def directional_dodge(direction):
    """Hold the direction while pressing dodge, always releasing both keys."""
    try:
        PressKey(dk[direction])
        PressKey(dk['LSHIFT'])
        time.sleep(0.1)
    finally:
        ReleaseKey(dk['LSHIFT'])
        ReleaseKey(dk[direction])


def left_dodge():
    directional_dodge('A')


def right_dodge():
    directional_dodge('D')


def back_dodge():
    directional_dodge('S')


def lock_vision():
    PressKey(dk["Y"])
    time.sleep(0.3)
    ReleaseKey(dk["Y"])
    time.sleep(0.1)
    
def KEEP_go_forward(t):
    PressKey(dk["W"])
    time.sleep(t)
    ReleaseKey(dk["W"])
    
def turn_left(t):
    PressKey(dk["LEFT"])
    time.sleep(t)
    ReleaseKey(dk["LEFT"])
    
def turn_up(t):
    PressKey(dk["UP"])
    time.sleep(t)
    ReleaseKey(dk["UP"])
    
def turn_right(t):
    PressKey(dk["RIGHT"])
    time.sleep(t)
    ReleaseKey(dk["RIGHT"])

def turn_down(t):
    PressKey(dk["DOWN"])
    time.sleep(t)
    ReleaseKey(dk["DOWN"])

def F_go():
    PressKey(dk["F"])
    time.sleep(0.5)
    ReleaseKey(dk["F"])
    
def forward_jump(t):
    PressKey(dk["W"])
    time.sleep(t)
    PressKey(dk["K"])
    ReleaseKey(dk["W"])
    ReleaseKey(dk["K"])
    
def press_esc():
    PressKey(dk["ESC"])
    time.sleep(0.3)
    ReleaseKey(dk["ESC"])
    
def dead():
    PressKey(dk["M"])
    time.sleep(0.5)
    ReleaseKey(dk["M"])

def pause():
    PressKey(dk["T"])
    time.sleep(0.3)
    ReleaseKey(dk["T"])

if __name__ == '__main__':
    time.sleep(5)
    time1 = time.time()
    while(True):
        if abs(time.time()-time1) > 5:
            break
        else:
            defense()
            time.sleep(1)
            attack()
            time.sleep(1)
            go_forward()
            time.sleep(1)
            go_back()
            time.sleep(1)
            go_left()
            time.sleep(1)
            go_right()
            time.sleep(1)
            jump()
            time.sleep(1)
            dodge()
            time.sleep(1)
