"""Scoped trainer toggles. Hotkeys stay ENABLED; stealth/invincibility normally OFF.

Input delivery is checked, but trainer state cannot be read back through SendInput.
This does not control the separate player-rendering hide mod used by YOLO.
"""
from contextlib import contextmanager
from datetime import datetime
import ctypes
import time

KEY_NAMES = {0x6E: 'Numpad .', 0x62: 'Numpad 2'}


def _key_log(message):
    print(f'[TRAINER {datetime.now().isoformat(timespec="milliseconds")}] {message}', flush=True)


def send_combo(keys):
    if tuple(keys) not in ((0x6E,), (0x62,)):
        raise ValueError('Only trainer stealth (Numpad .) and invincibility (Numpad 2) are allowed')
    import win32gui
    from src.env.directkeys import Input, Input_I, KeyBdInput
    handle = win32gui.FindWindow(None, 'Sekiro')
    if not handle or win32gui.GetForegroundWindow() != handle or win32gui.IsIconic(handle):
        raise RuntimeError('Trainer hotkey requires Sekiro foreground. Restore trainer baseline manually: '
                           'invincibility OFF, stealth OFF, hotkeys ENABLED.')

    def send(vk, up=False):
        extra = ctypes.c_ulong(0)
        flags = (1 if vk == 0x24 else 0) | (2 if up else 0)  # Extended Home, virtual-key input.
        union = Input_I()
        union.ki = KeyBdInput(vk, 0, flags, 0, ctypes.pointer(extra))
        event = Input(ctypes.c_ulong(1), union)
        if ctypes.windll.user32.SendInput(1, ctypes.pointer(event), ctypes.sizeof(event)) != 1:
            _key_log(f'INPUT FAILED {KEY_NAMES.get(vk, hex(vk))} {"UP" if up else "DOWN"}')
            raise RuntimeError('Trainer SendInput failed; check elevation and restore trainer baseline manually')
        _key_log(f'INPUT SENT {KEY_NAMES.get(vk, hex(vk))} {"UP" if up else "DOWN"}')

    pressed = []
    try:
        for vk in keys:
            send(vk)
            pressed.append(vk)
        time.sleep(.1)
    finally:
        failures = []
        for vk in reversed(pressed):
            try:
                send(vk, up=True)
            except RuntimeError as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError('; '.join(failures))


@contextmanager
def reset_protection(record, send=send_combo, sleep=time.sleep, *, already_active=False):
    invisible = already_active
    invincible = already_active  # Startup adopts both trainer protections already ON.
    toggle_invisible = (0x6E,)  # VK_DECIMAL: numeric keypad '.', not keyboard period.
    toggle_invincible = (0x62,)  # VK_NUMPAD2: trainer invincibility / no hit detection.

    def request(keys, intent):
        chord = '+'.join(KEY_NAMES.get(vk, hex(vk)) for vk in keys)
        _key_log(f'TOGGLE REQUEST {chord}: intended {intent}; hold=0.100s, gap=0.200s; state NOT verified')
        send(keys)

    try:
        if already_active:
            _key_log('STARTUP: assume hotkeys ON, stealth ON, invincibility ON; no activation toggle sent')
            record('trainer_existing_protection_adopted')
        if not already_active:
            request(toggle_invincible, 'invincibility ON')
            invincible = True
            record('trainer_invincibility_on_requested')
            sleep(.2)
            request(toggle_invisible, 'stealth ON')
            invisible = True
            record('trainer_stealth_on_requested')
            sleep(.2)
        yield
    finally:
        errors = []
        if invisible:
            try:
                request(toggle_invisible, 'stealth OFF')
                record('trainer_stealth_off_requested')
                sleep(.2)
            except BaseException as exc:
                errors.append(str(exc))
        if invincible:
            try:
                request(toggle_invincible, 'invincibility OFF')
                record('trainer_invincibility_off_requested')
                sleep(.2)
            except BaseException as exc:
                errors.append(str(exc))
        if errors:
            record('trainer_cleanup_failed', errors=errors)
            raise RuntimeError('Trainer cleanup failed; manually set stealth OFF, invincibility OFF; keep hotkeys ENABLED: '
                               + '; '.join(errors))
