"""Return from a known Sculptor's Idol to the configured Genichiro encounter.

The menu route is supplied as JSON because its order depends on the save and
language. Every run validates the starting position and the resulting boss.
"""
import argparse
import ctypes
import json
import math
import struct
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config
from src.camera_reset import angle_difference, read_camera
from src.camera_memory import restore_camera_memory
from src.memory_reader import SekiroMemoryReader
from src.memory_reset import ScopedMemoryAdapter

ASSETS = ROOT / 'tools/assets'
UI_CHECKPOINTS = {1: 'idol_menu', 10: 'rematch_selected', 11: 'boss_list',
                  13: 'genichiro_selected', 14: 'confirmation'}


def player_coordinates(reader):
    player = reader.read_player()
    character = int(player['character_address'], 16)
    status = int(player['status_address'], 16)
    if reader._pointer(status + 8) != character:
        raise RuntimeError('Player coordinate chain owner mismatch')
    address = reader._pointer(reader._pointer(character + 0x1ff8) + 0x68) + 0x80
    position = struct.unpack('<3f', reader.read(address, 12))
    if not all(math.isfinite(value) for value in position):
        raise RuntimeError('Invalid player position')
    return player, address, position


def player_position(reader):
    return player_coordinates(reader)[2]


def player_angle(reader, coordinate_address):
    angle = struct.unpack('<f', reader.read(coordinate_address - 12, 4))[0]
    if not math.isfinite(angle) or abs(angle) > 8 * math.pi:
        raise RuntimeError('Invalid player facing angle')
    return angle


def boss_present(reader):
    try:
        reader.read_combat(config.MEMORY_BOSS_MAX_HP, config.MEMORY_BOSS_MAX_POSTURE)
        return True
    except RuntimeError as exc:
        if ('Boss profile must match exactly one character; found 0' in str(exc) or
                'Player pointer unavailable: game may be loading or in menu' in str(exc)):
            return False
        raise
    except OSError:
        # A scene reload may temporarily unmap the old character allocation.
        return False


def encounter_loaded(reader):
    """A stale boss slot at the idol is not a loaded arena encounter."""
    if not boss_present(reader):
        return False
    try:
        position = player_position(reader)
    except (OSError, RuntimeError):
        return False
    return math.dist(position, config.RESET_POSITION) <= config.RESET_MAX_DISTANCE


def load_route(path):
    route = json.loads(path.read_text(encoding='utf-8'))
    origin = route['idol_position']
    if len(origin) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in origin):
        raise ValueError('idol_position must contain three finite numbers')
    tolerance = route.get('idol_tolerance', 5)
    if not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 20:
        raise ValueError('idol_tolerance must be between 0 and 20')
    source_radius = route.get('idol_source_max_distance', 20)
    if (not isinstance(source_radius, (int, float)) or not math.isfinite(source_radius)
            or not tolerance <= source_radius <= 30):
        raise ValueError('idol_source_max_distance must be between idol_tolerance and 30')
    facing = route['idol_facing_angle']
    if not isinstance(facing, (int, float)) or not math.isfinite(facing) or abs(facing) > math.pi:
        raise ValueError('idol_facing_angle must be a finite angle in radians')
    angle_tolerance = route.get('idol_angle_tolerance', .15)
    if (not isinstance(angle_tolerance, (int, float)) or not math.isfinite(angle_tolerance)
            or not .01 <= angle_tolerance <= .5):
        raise ValueError('idol_angle_tolerance must be between 0.01 and 0.5 radians')
    for key in ('idol_camera_yaw', 'idol_camera_pitch'):
        if not isinstance(route.get(key), (int, float)) or not math.isfinite(route[key]):
            raise ValueError(f'{key} must be a finite angle in radians')
    if abs(route['idol_camera_yaw']) > math.pi or abs(route['idol_camera_pitch']) > 1.3:
        raise ValueError('Idol camera angle is outside the supported range')
    steps = route['steps']
    allowed = {'E', 'F', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'RETURN', 'ESC', 'SPACE'}
    if not steps or len(steps) > 30:
        raise ValueError('steps must contain 1 to 30 entries')
    for step in steps:
        if set(step) != {'key', 'wait'} or step['key'] not in allowed:
            raise ValueError('Every step needs an allowed key and wait')
        if not isinstance(step['wait'], (int, float)) or not .1 <= step['wait'] <= 20:
            raise ValueError('Each wait must be between 0.1 and 20 seconds')
    if [step['key'] for step in steps] != (['E'] + ['DOWN'] * 9 + ['RETURN'] +
                                           ['DOWN'] * 2 + ['RETURN'] * 2):
        raise ValueError('Recorded route keys no longer match verified menu checkpoints')
    return route


def focus_game(handle):
    import win32con
    import win32gui
    if not win32gui.IsWindow(handle):
        raise RuntimeError('Sekiro window closed')
    if win32gui.IsIconic(handle):
        win32gui.ShowWindow(handle, win32con.SW_RESTORE)
    win32gui.SetForegroundWindow(handle)
    time.sleep(.25)
    if win32gui.GetForegroundWindow() != handle:
        raise RuntimeError('Sekiro is not foreground; no input sent')


def press_game_key(handle, name):
    import win32gui
    from src.env import directkeys
    if win32gui.GetForegroundWindow() != handle or win32gui.IsIconic(handle):
        raise RuntimeError('Sekiro lost foreground; stopping menu input')
    # directkeys encodes E0-prefixed keys with the high bit set (DOWN=0xD0).
    # SendInput needs the low scan code plus KEYEVENTF_EXTENDEDKEY separately;
    # sending 0xD0 without that flag can activate the trainer's Numpad 2 hotkey.
    code, base_flags = menu_key_scan(name)
    def send(up):
        extra = ctypes.c_ulong(0)
        union = directkeys.Input_I()
        union.ki = directkeys.KeyBdInput(0, code, base_flags | (0x0002 if up else 0),
                                        0, ctypes.pointer(extra))
        event = directkeys.Input(ctypes.c_ulong(1), union)
        if ctypes.windll.user32.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event)) != 1:
            raise RuntimeError(f'Input failed: {name} {"up" if up else "down"}')
    try:
        send(False)
        time.sleep(.12)
    finally:
        send(True)


def menu_key_scan(name):
    from src.env.directkeys import dk
    code = dk[name]
    return code & 0x7F, 0x0008 | (0x0001 if code & 0x80 else 0)


def check_stop():
    import win32api
    if any((ROOT / 'logs' / name).exists() for name in ('STOP_PPO', 'STOP_DQN')) or win32api.GetAsyncKeyState(0x77) & 0x8001:
        raise KeyboardInterrupt('F8 or logs/STOP_PPO or logs/STOP_DQN')


def wait_for_idol_spawn(reader, route, timeout=45):
    """Wait for the death reload to finish and the player to stop moving."""
    deadline = time.monotonic() + timeout
    previous = None
    stable = 0
    last = 'player unavailable'
    while time.monotonic() < deadline:
        check_stop()
        try:
            player = reader.read_player()
            position = player_position(reader)
            distance = math.dist(position, route['idol_position'])
            if player['hp'] > 0 and distance <= route.get('idol_source_max_distance', 20):
                if previous is not None and math.dist(position, previous) <= .1:
                    stable += 1
                else:
                    stable = 0
                if stable >= 2:
                    return position
            last = f'hp={player["hp"]} distance={distance:.2f}'
            previous = position
        except (OSError, RuntimeError) as exc:
            last = str(exc)
            previous = None
            stable = 0
        time.sleep(.5)
    raise RuntimeError(f'Idol spawn did not settle within {timeout}s: {last}')


def align_to_idol(reader, route, writer_factory=ScopedMemoryAdapter):
    """Use the encounter reset's scoped position writer, limited to the idol area."""
    target = tuple(route['idol_position'])
    tolerance = route.get('idol_tolerance', 5)
    source_radius = route.get('idol_source_max_distance', 20)
    facing = route['idol_facing_angle']
    angle_tolerance = route.get('idol_angle_tolerance', .15)
    for attempt in range(3):
        check_stop()
        player, address, current = player_coordinates(reader)
        if player['hp'] <= 0:
            raise RuntimeError('Player is dead; idol teleport cancelled')
        distance = math.dist(current, target)
        if distance > source_radius:
            raise RuntimeError(f'Player is {distance:.1f} units from configured idol; no write sent')
        angle = player_angle(reader, address)
        if distance <= tolerance and abs(angle_difference(facing, angle)) <= angle_tolerance:
            return current
        writer = writer_factory(reader, {address: 12, address - 12: 4})
        try:
            writer.write_position(address, target)
            writer.write_float(address - 12, facing)
        finally:
            writer.close()
        print(f'Idol pose request {attempt + 1}: distance={distance:.2f}, angle={angle:.3f}.',
              flush=True)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            check_stop()
            time.sleep(.1)
            fresh, fresh_address, settled = player_coordinates(reader)
            settled_angle = player_angle(reader, fresh_address)
            if (fresh['hp'] > 0 and math.dist(settled, target) <= tolerance and
                    abs(angle_difference(facing, settled_angle)) <= angle_tolerance):
                return settled
    raise RuntimeError('Player did not settle at the configured idol interaction pose')


def align_camera_to_idol(reader, route):
    yaw, pitch = route['idol_camera_yaw'], route['idol_camera_pitch']
    current = read_camera(reader)
    if (abs(angle_difference(yaw, current['yaw'])) <= .05 and
            abs(pitch - current['pitch']) <= .05):
        return current
    report = restore_camera_memory(reader, yaw, pitch)
    print(f'Idol camera verified: {report["after"]}', flush=True)
    return report['after']


@lru_cache(maxsize=None)
def ui_template(name):
    import cv2
    template = cv2.imread(str(ASSETS / f'{name}.png'), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise RuntimeError(f'Missing UI template: {name}')
    return template


def capture_game_client(handle):
    import win32gui
    from src.env.observation import ObservationManager
    if win32gui.GetForegroundWindow() != handle or win32gui.IsIconic(handle):
        raise RuntimeError('Sekiro lost foreground before UI verification')
    ctypes.windll.user32.SetProcessDPIAware()
    _, _, width, height = win32gui.GetClientRect(handle)
    if (width, height) != (1024, 576):
        raise RuntimeError(f'UI verification requires 1024x576 game client, got {width}x{height}')
    return ObservationManager().get_client_frame()


def ui_visible(frame, state):
    import cv2
    import numpy as np
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = {'idol_menu': ('idol_menu_header', (56, 41, 158, 69)),
             'boss_list': ('boss_list_header', (68, 40, 211, 68)),
             'confirmation': ('genichiro_confirm_text', (422, 255, 624, 288))}

    def matches(name):
        template_name, (x1, y1, x2, y2) = boxes[name]
        patch = gray[y1:y2, x1:x2]
        template = ui_template(template_name)
        return float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0]) >= .75

    if state == 'idol_prompt':
        return idol_prompt_score(frame) >= .8
    if state in ('idol_menu', 'rematch_selected'):
        if not matches('idol_menu'):
            return False
    elif state in ('boss_list', 'genichiro_selected', 'confirmation'):
        if not matches('boss_list'):
            return False
    else:
        raise ValueError(f'Unknown UI state: {state}')
    if state == 'idol_menu' or state == 'boss_list':
        return True
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, np.array([5, 80, 45]), np.array([30, 255, 255]))
    if state == 'rematch_selected':
        return cv2.countNonZero(orange[375:397, 40:340]) > 2500
    if state == 'genichiro_selected':
        return cv2.countNonZero(orange[239:274, 135:480]) > 5000
    return (matches('confirmation') and
            cv2.countNonZero(orange[300:330, 290:490]) > 1000)


def idol_prompt_score(frame):
    import cv2
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    search = gray[330:520, 350:650]
    return float(cv2.matchTemplate(search, ui_template('idol_prompt'),
                                   cv2.TM_CCOEFF_NORMED).max())


def wait_for_ui(handle, state, timeout=6):
    deadline = time.monotonic() + timeout
    last_frame = None
    best_prompt_score = None
    while time.monotonic() < deadline:
        check_stop()
        last_frame = capture_game_client(handle)
        if state == 'idol_prompt':
            score = idol_prompt_score(last_frame)
            best_prompt_score = score if best_prompt_score is None else max(best_prompt_score, score)
        if ui_visible(last_frame, state):
            print(f'UI checkpoint verified: {state}', flush=True)
            return
        time.sleep(.25)
    detail = ''
    if last_frame is not None:
        import cv2
        directory = ROOT / 'diagnostics' / 'return_to_boss'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{time.strftime("%Y%m%d_%H%M%S")}_{state}.png'
        if cv2.imwrite(str(path), last_frame):
            detail += f'; last frame: {path}'
    if best_prompt_score is not None:
        detail += f'; best prompt score: {best_prompt_score:.3f} (required 0.800)'
    raise RuntimeError(f'UI checkpoint not seen: {state}{detail}; no further menu input sent')


def run(route_path, *, execute=False, timeout=90):
    import win32gui
    import win32process
    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle:
        raise RuntimeError('Sekiro window not found')
    _, pid = win32process.GetWindowThreadProcessId(handle)
    reader = SekiroMemoryReader(pid)
    try:
        route = load_route(route_path)
        try:
            initial_position = player_position(reader)
        except (OSError, RuntimeError):
            initial_position = None  # Death reload may temporarily hide the player.
        present = boss_present(reader)
        print(f'boss_present={present} initial_position={initial_position}', flush=True)
        if encounter_loaded(reader):
            print('Boss already loaded; use the existing encounter reset.', flush=True)
            return True
        before = wait_for_idol_spawn(reader, route)
        print(f'player_position={before} idol_distance={math.dist(before, route["idol_position"]):.2f}',
              flush=True)
        if not execute:
            print('Route validated. Add --execute to send keys.', flush=True)
            return False
        focus_game(handle)
        align_to_idol(reader, route)
        align_camera_to_idol(reader, route)
        wait_for_ui(handle, 'idol_prompt', timeout=5)
        for index, step in enumerate(route['steps'], 1):
            check_stop()
            press_game_key(handle, step['key'])
            print(f'menu step {index}/{len(route["steps"])}: {step["key"]}', flush=True)
            time.sleep(step['wait'])
            if index in UI_CHECKPOINTS:
                wait_for_ui(handle, UI_CHECKPOINTS[index])
            if encounter_loaded(reader):
                print('Configured Boss is loaded.', flush=True)
                return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            check_stop()
            if encounter_loaded(reader):
                print('Configured Boss is loaded.', flush=True)
                return True
            time.sleep(.5)
        raise RuntimeError('Route ended, but configured Boss did not load')
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', type=Path, help='JSON menu route recorded at the idol')
    parser.add_argument('--execute', action='store_true', help='Send the configured menu keys')
    parser.add_argument('--timeout', type=float, default=90, help='Seconds to wait for Boss after menu input')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or not 1 <= args.timeout <= 300:
        parser.error('--timeout must be between 1 and 300 seconds')
    try:
        run(args.route, execute=args.execute, timeout=args.timeout)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, KeyboardInterrupt) as exc:
        print(f'Recovery stopped: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
