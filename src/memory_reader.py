"""Read-only Sekiro combat state and character enumeration.

Uses only PROCESS_VM_READ and PROCESS_QUERY_INFORMATION. Never imports alpha's
Memory class (its constructor installs hooks and changes damage multipliers).
Run with 64-bit Python, elevated if the game is elevated.
"""
import ctypes as C
from ctypes import wintypes as W
import math
import re
import struct
import time


class ModuleEntry(C.Structure):
    _fields_ = [
        ('dwSize', W.DWORD), ('th32ModuleID', W.DWORD),
        ('th32ProcessID', W.DWORD), ('GlblcntUsage', W.DWORD),
        ('ProccntUsage', W.DWORD), ('modBaseAddr', C.c_void_p),
        ('modBaseSize', W.DWORD), ('hModule', W.HMODULE),
        ('szModule', W.WCHAR * 256), ('szExePath', W.WCHAR * 260),
    ]


class ReadOnlyProcess:
    def __init__(self, pid):
        if C.sizeof(C.c_void_p) != 8:
            raise RuntimeError('64-bit Python is required')
        self.api = C.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'OpenProcess': ([W.DWORD, W.BOOL, W.DWORD], W.HANDLE),
            'CloseHandle': ([W.HANDLE], W.BOOL),
            'ReadProcessMemory': ([W.HANDLE, C.c_void_p, C.c_void_p,
                                   C.c_size_t, C.POINTER(C.c_size_t)], W.BOOL),
            'CreateToolhelp32Snapshot': ([W.DWORD, W.DWORD], W.HANDLE),
            'Module32FirstW': ([W.HANDLE, C.POINTER(ModuleEntry)], W.BOOL),
            'Module32NextW': ([W.HANDLE, C.POINTER(ModuleEntry)], W.BOOL),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = args, result
        self.handle = self.api.OpenProcess(0x0400 | 0x0010, False, pid)
        if not self.handle:
            raise C.WinError(C.get_last_error())
        self.pid = pid

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None

    def read(self, address, size):
        buffer = C.create_string_buffer(size)
        count = C.c_size_t()
        if not self.api.ReadProcessMemory(self.handle, address, buffer, size, C.byref(count)):
            raise C.WinError(C.get_last_error())
        if count.value != size:
            raise RuntimeError('Incomplete process memory read')
        return buffer.raw

    def module(self):
        snapshot = self.api.CreateToolhelp32Snapshot(0x08 | 0x10, self.pid)
        if snapshot == C.c_void_p(-1).value:
            raise C.WinError(C.get_last_error())
        try:
            entry = ModuleEntry()
            entry.dwSize = C.sizeof(entry)
            ok = self.api.Module32FirstW(snapshot, C.byref(entry))
            while ok:
                if entry.szModule.lower() == 'sekiro.exe':
                    return entry.modBaseAddr, entry.modBaseSize, entry.szExePath
                ok = self.api.Module32NextW(snapshot, C.byref(entry))
            raise RuntimeError('sekiro.exe module not found')
        finally:
            self.api.CloseHandle(snapshot)


class SekiroMemoryReader(ReadOnlyProcess):
    """Read-only player telemetry for the code layout verified on 2026-11-01.

    No hooks or writes. Reject a different code layout and resolve pointers on
    every sample. Boss selection requires a unique configured HP/posture profile.
    """

    def __init__(self, pid):
        super().__init__(pid)
        try:
            self.base, _, _ = self.module()
            # Live entity lookup: entity 10000 returns [WorldChrMan + 0x88].
            checks = {
                0x6c1a1a: bytes.fromhex('48 8b 1d bf 87 6b 03'),
                0x6c1a65: bytes.fromhex('81 fa 10 27 00 00 75 12 48 8b 83 88 00 00 00'),
                0x668878: bytes.fromhex('48 8b 80 f8 1f 00 00'),
                0x668884: bytes.fromhex('48 8b 58 18'),
                0x5a9c80: bytes.fromhex('8b 81 30 01 00 00 c3'),
                0x5a9e40: bytes.fromhex('8b 81 34 01 00 00 c3'),
            }
            for rva, expected in checks.items():
                if self.read(self.base + rva, len(expected)) != expected:
                    raise RuntimeError(f'Unsupported game code layout at RVA {rva:#x}')
        except Exception:
            self.close()
            raise

    def _pointer(self, address):
        pointer = struct.unpack('<Q', self.read(address, 8))[0]
        if pointer < 0x10000 or pointer >= 0x0000800000000000:
            raise RuntimeError('Player pointer unavailable: game may be loading or in menu')
        return pointer

    def read_player(self):
        world = self._pointer(self.base + 0x3d7a1e0)
        player = self._pointer(world + 0x88)
        result = self.read_character(player)
        result['player_address'] = hex(player)
        return result

    def read_character(self, character):
        modules = self._pointer(character + 0x1ff8)
        status = self._pointer(modules + 0x18)
        data = self.read(status + 0x130, 0x20)
        hp, max_hp = struct.unpack_from('<ii', data)
        posture_raw, max_posture = struct.unpack_from('<ii', data, 0x18)
        if not (0 < max_hp <= 1000000 and 0 <= hp <= max_hp):
            raise RuntimeError(f'Invalid character HP sample: {hp}/{max_hp}')
        # A posture-breaking hit can briefly drive remaining posture slightly
        # below zero before the game resets it. Bound that overshoot, then
        # expose a valid [0, 1] ratio to the reward calculation.
        if not (0 < max_posture <= 1000000 and
                -max_posture // 10 <= posture_raw <= max_posture):
            raise RuntimeError(f'Invalid posture sample: {posture_raw}/{max_posture}')
        posture_raw = max(0, posture_raw)
        # +0x148 is remaining endurance (alpha penalizes its decreases).
        # Expose accumulated posture so growth always means closer to a break.
        return {'hp': hp, 'max_hp': max_hp, 'hp_ratio': hp / max_hp,
                'posture_raw': posture_raw, 'max_posture': max_posture,
                'posture': max_posture - posture_raw,
                'posture_ratio': 1.0 - posture_raw / max_posture,
                'character_address': hex(character),
                'status_address': hex(status), 'timestamp': time.time()}

    def read_character_animation(self, character):
        """Read the latest TimeAct queue entry for a bound character.

        This reports a raw animation ID, not a semantic attack name. The queue
        layout was checked against the live Sekiro code layout above.
        """
        modules = self._pointer(character + 0x1ff8)
        time_act = self._pointer(modules + 0x10)
        data = self.read(time_act + 0x20, 0xd0)
        write_index, read_index = struct.unpack_from('<ii', data, 0xc8)
        if not (0 <= write_index < 10 and 0 <= read_index < 10):
            raise RuntimeError(f'Invalid animation queue indices: {write_index}/{read_index}')
        offset = read_index * 0x14
        animation_id, play_time = struct.unpack_from('<if', data, offset)
        if animation_id < 0 or not math.isfinite(play_time) or play_time < 0:
            raise RuntimeError(f'Invalid animation sample: {animation_id}/{play_time}')
        return {'animation_id': animation_id, 'play_time': play_time,
                'read_index': read_index, 'write_index': write_index,
                'timestamp': time.time()}

    def read_character_position(self, actor):
        """Read the validated physics position used by encounter reset."""
        character = int(actor['character_address'], 16)
        status = int(actor['status_address'], 16)
        if self._pointer(status + 8) != character:
            raise RuntimeError('Character position owner mismatch')
        modules = self._pointer(character + 0x1ff8)
        physics = self._pointer(modules + 0x68)
        position = struct.unpack('<3f', self.read(physics + 0x80, 12))
        if not all(math.isfinite(value) for value in position):
            raise RuntimeError('Non-finite character position')
        return position

    def read_character_pose(self, actor):
        """Read physics angle and XYZ together (SekiroTool physics +0x74/+0x80)."""
        character = int(actor['character_address'], 16)
        status = int(actor['status_address'], 16)
        if self._pointer(status + 8) != character:
            raise RuntimeError('Character pose owner mismatch')
        modules = self._pointer(character + 0x1ff8)
        physics = self._pointer(modules + 0x68)
        data = self.read(physics + 0x74, 0x18)
        angle = struct.unpack_from('<f', data)[0]
        position = struct.unpack_from('<3f', data, 0xc)
        if not all(math.isfinite(value) for value in (angle, *position)):
            raise RuntimeError('Non-finite character pose')
        if abs(angle) > 2 * math.pi + .1:
            raise RuntimeError(f'Invalid character facing angle: {angle}')
        return {'position': position, 'angle': angle}

    def read_combat(self, boss_max_hp, boss_max_posture):
        player = self.read_player()
        characters = enumerate_characters(self)
        bound = getattr(self, '_bound_boss_character', None)
        candidates = [c for c in characters if bound is not None and
                      not c['is_player'] and c['character'] == bound]
        if candidates and (candidates[0]['max_hp'] != boss_max_hp or
                           candidates[0]['status_raw_130_15c'][7] != boss_max_posture):
            raise RuntimeError(
                f'Bound Boss profile changed: address={bound}, '
                f'expected={boss_max_hp}/{boss_max_posture}, '
                f'found={candidates[0]["max_hp"]}/{candidates[0]["status_raw_130_15c"][7]}')
        if not candidates:
            candidates = [c for c in characters
                      if not c['is_player'] and c['max_hp'] == boss_max_hp
                      and c['status_raw_130_15c'][7] == boss_max_posture]
        if len(candidates) != 1:
            raise RuntimeError(f'Boss profile must match exactly one character; found {len(candidates)}')
        boss = self.read_character(int(candidates[0]['character'], 16))
        if boss['character_address'] == player['character_address']:
            raise RuntimeError('Boss profile resolved to player')
        if boss['max_hp'] != boss_max_hp or boss['max_posture'] != boss_max_posture:
            raise RuntimeError(
                f'Boss profile changed during read: address={boss["character_address"]}, '
                f'expected={boss_max_hp}/{boss_max_posture}, '
                f'found={boss["max_hp"]}/{boss["max_posture"]}')
        self._bound_boss_character = candidates[0]['character']
        return {'player': player, 'boss': boss,
                'boss_selection': 'unique_hp_and_posture_profile'}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def enumerate_characters(reader):
    # Slot layout traced from live a4a160/a07b50, not a guessed heap scan.
    expected = bytes.fromhex('48 63 c2 48 6b d0 38 48 8b 41 08 48 8b 04 02 c3')
    if reader.read(reader.base + 0xa07b50, len(expected)) != expected:
        raise RuntimeError('Unsupported character slot layout')
    world = reader._pointer(reader.base + 0x3d7a1e0)
    player = reader._pointer(world + 0x88)
    count = struct.unpack('<i', reader.read(world + 0x28, 4))[0]
    if not 0 <= count <= 64:
        raise RuntimeError('Invalid character group count')
    groups = reader._pointer(world + 0x30)
    tables = [world + 0x40] + [groups + i * 0x140 + 0x80 for i in range(count)]
    seen = set()
    result = []
    for group, table in enumerate(tables):
        size = struct.unpack('<i', reader.read(table, 4))[0]
        if not 0 <= size <= 2048:
            raise RuntimeError('Invalid character slot count')
        if not size:
            continue
        slots = reader._pointer(table + 8)
        for index in range(size):
            character = struct.unpack('<Q', reader.read(slots + index * 0x38, 8))[0]
            if character == 0 or character in seen:
                continue
            seen.add(character)
            try:
                modules = reader._pointer(character + 0x1ff8)
                status = reader._pointer(modules + 0x18)
                data = reader.read(status + 0x130, 48)
                values = struct.unpack('<12i', data)
                if not 0 < values[1] <= 1000000 or not 0 <= values[0] <= values[1]:
                    continue
                raw = reader.read(character, 0x200)
                names = [m.group().decode('utf-16-le') for m in
                         re.finditer(rb'c\x00[0-9]\x00[0-9]\x00[0-9]\x00[0-9]\x00', raw)]
                result.append({'group': group, 'slot': index,
                               'character': hex(character), 'status': hex(status),
                               'is_player': character == player, 'model_names': names,
                               'hp': values[0], 'max_hp': values[1],
                               'posture_raw': values[6], 'status_raw_130_15c': values})
            except (OSError, RuntimeError):
                # Unloaded/removed slots are expected while a map is changing.
                continue
    return result
