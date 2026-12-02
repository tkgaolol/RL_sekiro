"""Read and validate the camera basis for native memory restoration.

FieldArea/ChrCam chain: borgCode/SekiroTool, Memory/Offsets.cs (1.6.0).
"""
import math
import struct


def angle_difference(target, current):
    return math.atan2(math.sin(target - current), math.cos(target - current))


def read_camera(reader):
    area = reader._pointer(reader.base + 0x3D5C0A0)
    camera = reader._pointer(area + 0x30)
    basis = struct.unpack('<12f', reader.read(camera + 0x10, 48))
    rows = [basis[i:i+3] for i in (0, 4, 8)]
    if not all(math.isfinite(x) for x in basis):
        raise RuntimeError('Non-finite camera basis')
    if any(abs(sum(x*x for x in row) - 1) > .03 for row in rows):
        raise RuntimeError('Camera basis is not normalized')
    if any(abs(sum(a*b for a, b in zip(rows[i], rows[j]))) > .03
           for i, j in ((0, 1), (0, 2), (1, 2))):
        raise RuntimeError('Camera basis is not orthogonal')
    x, y, z = rows[2]
    return {'yaw': math.atan2(x, z), 'pitch': math.atan2(-y, math.hypot(x, z))}


def check_game_input():
    import win32api
    import win32gui
    from pathlib import Path
    if win32api.GetAsyncKeyState(0x77) & 0x8001 or (Path(__file__).resolve().parents[1] / 'logs' / 'STOP_PPO').exists() or (Path(__file__).resolve().parents[1] / 'logs' / 'STOP_DQN').exists():
        raise KeyboardInterrupt('Camera reset cancelled')
    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle or win32gui.IsIconic(handle) or win32gui.GetForegroundWindow() != handle:
        raise RuntimeError('Camera reset requires Sekiro foreground')
