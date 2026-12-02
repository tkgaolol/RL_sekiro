"""Explicit, scoped writes for encounter reset; telemetry stays read-only."""
import ctypes as C
from ctypes import wintypes as W
import struct
import math
import time
from contextlib import ExitStack
from src import config

class ScopedMemoryAdapter:
    def __init__(self, reader, allowed):
        self.reader = reader
        self.allowed = allowed
        self.writes = []
        self.handle = reader.api.OpenProcess(0x0400 | 0x0010 | 0x0020 | 0x0008,
                                            False, reader.pid)
        if not self.handle:
            raise C.WinError(C.get_last_error())
        self.write_fn = reader.api.WriteProcessMemory
        self.write_fn.argtypes = [W.HANDLE, C.c_void_p, C.c_void_p, C.c_size_t,
                                 C.POINTER(C.c_size_t)]
        self.write_fn.restype = W.BOOL

    def close(self):
        self.reader.api.CloseHandle(self.handle)

    def read_ulonglong(self, address):
        return struct.unpack('<Q', self.reader.read(address, 8))[0]

    def read_int(self, address):
        return struct.unpack('<i', self.reader.read(address, 4))[0]

    def read_bool(self, address):
        return bool(self.reader.read(address, 1)[0])

    def _write(self, address, data):
        if self.allowed.get(address) != len(data):
            raise RuntimeError(f'Write outside reset fields blocked: {address:#x}')
        previous = self.reader.read(address, len(data))
        buffer = C.create_string_buffer(data)
        written = C.c_size_t()
        if not self.write_fn(self.handle, address, buffer, len(data), C.byref(written)):
            raise C.WinError(C.get_last_error())
        if written.value != len(data):
            raise RuntimeError('Incomplete reset write')
        actual = self.reader.read(address, len(data))
        self.writes.append({'address': hex(address), 'before': previous.hex(),
                            'requested': data.hex(), 'readback': actual.hex(),
                            'readback_matches': actual == data})

    def write_int(self, address, value):
        self._write(address, struct.pack('<i', value))

    def write_float(self, address, value):
        self._write(address, struct.pack('<f', value))

    def write_position(self, address, position):
        # One 12-byte request avoids three separately interleaved coordinate writes.
        self._write(address, struct.pack('<3f', *position))

    def write_bool(self, address, value):
        self._write(address, bytes([bool(value)]))


class EncounterReset:
    """Alpha reset operations with dynamic maximum HP and fresh actor pointers.

    Assumes gameplay is running (Esc menu closed). Never blindly toggles Esc.
    Reset moves both actors to configured positions, fills HP and clears posture.
    """
    def __init__(self, reader, read_combat, writer_factory=ScopedMemoryAdapter,
                 clock=time.monotonic, sleep=time.sleep, protection_factory=None, camera_restore=None,
                 startup_protected=False, trace_positions=False):
        self.reader = reader
        self.read_combat = read_combat
        self.writer_factory = writer_factory
        self.clock = clock
        self.sleep = sleep
        self.writes = []
        self.events = []
        self.protection_factory = protection_factory
        self.camera_restore = camera_restore
        self.startup_protected = startup_protected
        self.trace_positions = trace_positions

    def _settle_positions(self, attempt):
        if not self.trace_positions:
            self.sleep(config.RESET_SETTLE_SECONDS)
            return
        start = self.clock()
        duration = config.RESET_SETTLE_SECONDS
        delays = sorted(set([0., duration] + [t for t in (.02, .05, .1, .25, .5, 1., 1.5) if t < duration]))
        for delay in delays:
            self.sleep(max(0., start + delay - self.clock()))
            try:
                state = self.read_combat()
                _, player = self._coordinates(state['player'], 'Player', config.RESET_POSITION)
                _, boss = self._coordinates(state['boss'], 'Boss', config.RESET_BOSS_POSITION)
                self._record('teleport_position_sample', state, attempt=attempt,
                             seconds_after_write=self.clock() - start,
                             player_position=player, boss_position=boss,
                             player_distance=math.dist(player, config.RESET_POSITION),
                             boss_distance=math.dist(boss, config.RESET_BOSS_POSITION))
            except (OSError, RuntimeError) as exc:
                self._record('teleport_position_sample_error', attempt=attempt,
                             seconds_after_write=self.clock() - start, error=str(exc))

    def _record(self, reason, state=None, **details):
        event = {'reason': reason, **details}
        if state is not None:
            event.update(player_hp=state['player']['hp'], boss_hp=state['boss']['hp'],
                         identity=list(self.identity(state)))
        self.events.append(event)

    def _acquire_lock(self, expected, deadline):
        """Re-resolve the lock pointer after teleport/revival, not before settling."""
        for attempt in range(3):
            if self.clock() >= deadline:
                raise RuntimeError('Reset timed out during post-teleport lock acquisition')
            fresh = self._wait_state(deadline)
            if self.identity(fresh) != self.identity(expected):
                self._record('actors_changed_during_lock', fresh, attempt=attempt + 1)
                return None
            if fresh['player']['hp'] <= 0 or fresh['boss']['hp'] <= 0:
                self._record('actor_dead_during_lock', fresh, attempt=attempt + 1)
                return None
            lock = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
            flag = self.reader.read(lock, 1)[0]
            if flag not in (0, 1):
                raise RuntimeError(f'Invalid lock flag after settling: {flag}')
            if flag == 0:
                try:
                    self._write({lock: 1}, lambda w: w.write_bool(lock, True))
                except RuntimeError as exc:
                    write = self.writes[-1] if self.writes else {}
                    # The game may clear a valid lock request before our immediate
                    # readback. Let the bounded lock checks decide whether it stuck.
                    if (not str(exc).startswith('Reset field readback did not match') or
                            write.get('address') != hex(lock) or
                            write.get('requested') != '01' or
                            write.get('readback') != '00'):
                        raise
                    self._record('lock_request_cleared_before_readback', fresh,
                                 attempt=attempt + 1, address=hex(lock))
            # Alpha's lockBoss checks after 10 ms. No teleport/HP writes in retries.
            self.sleep(.01)
            after = self._wait_state(deadline)
            current_lock = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
            flag = self.reader.read(current_lock, 1)[0]
            if flag not in (0, 1):
                raise RuntimeError(f'Invalid lock flag after request: {flag}')
            self._record('lock_check', after, attempt=attempt + 1, lock_flag=flag)
            if self.identity(after) != self.identity(expected):
                self._record('actors_changed_after_lock', after)
                return None
            if after['player']['hp'] <= 0 or after['boss']['hp'] <= 0:
                self._record('actor_dead_after_lock', after)
                return None
            if flag == 1:
                return after
            if attempt < 2:
                self.sleep(.15)
        # Repeating the teleport will not fix camera/target acquisition.
        raise RuntimeError('Reset lock_not_acquired: actors are alive and stable, but '
                           'lock flag stayed 0 after 3 post-teleport attempts; '
                           'face the Boss and check lock-on range/camera. No episode started.')

    def _release_lock_for_camera(self, expected, deadline):
        """Confirm target lock is clear before the native camera request."""
        for attempt in range(3):
            if self.clock() >= deadline:
                raise RuntimeError('Reset timed out during camera unlock')
            fresh = self._wait_state(deadline)
            if (self.identity(fresh) != self.identity(expected) or
                    fresh['player']['hp'] <= 0 or fresh['boss']['hp'] <= 0):
                raise RuntimeError('Actors changed or died during camera unlock; no episode started')
            lock = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
            flag = self.reader.read(lock, 1)[0]
            if flag not in (0, 1):
                raise RuntimeError(f'Invalid lock flag before camera restore: {flag}')
            if flag:
                try:
                    self._write({lock: 1}, lambda w: w.write_bool(lock, False))
                except RuntimeError as exc:
                    write = self.writes[-1] if self.writes else {}
                    # The game may restore the lock before immediate readback.
                    # Only a matching lock write may defer to the checks below.
                    if (not str(exc).startswith('Reset field readback did not match') or
                            write.get('address') != hex(lock) or
                            write.get('requested') != '00' or
                            write.get('readback') != '01'):
                        raise
                    self._record('unlock_request_reasserted_before_readback', fresh,
                                 attempt=attempt + 1, address=hex(lock))
            self.sleep(.01)
            current_lock = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
            current_flag = self.reader.read(current_lock, 1)[0]
            if current_flag not in (0, 1):
                raise RuntimeError(f'Invalid lock flag after camera unlock: {current_flag}')
            self._record('unlock_check', fresh, attempt=attempt + 1, lock_flag=current_flag)
            if current_flag == 0:
                return
            if attempt < 2:
                self.sleep(.15)
        raise RuntimeError('Reset camera_unlock_not_acquired: lock flag stayed 1 after '
                           '3 attempts; no camera request or episode started')

    def _approach_boss(self, expected, deadline):
        """Close the opening gap while reset protection is still active."""
        from src.env import directkeys
        for index in range(2):
            if self.clock() >= deadline:
                raise RuntimeError('Reset timed out during opening dodges')
            directkeys.dodge()
            self.sleep(.6)
            self._record('opening_dodge_completed', dodge=index + 1, direction='neutral')
        fresh = self._acquire_lock(expected, deadline)
        if fresh is None:
            raise RuntimeError('Actors changed or died during opening dodges; no episode started')
        return fresh

    @staticmethod
    def identity(state):
        return tuple(state[role][key] for role in ('player', 'boss')
                     for key in ('character_address', 'status_address', 'max_hp', 'max_posture'))

    def _wait_state(self, deadline):
        last_error = 'No valid combat state'
        while self.clock() < deadline:
            try:
                return self.read_combat()
            except (OSError, RuntimeError) as exc:
                last_error = str(exc)
                self.sleep(.25)
        raise RuntimeError(f'Reset timed out waiting for current actors: {last_error}')

    def _write(self, allowed, operation, *, dynamic_positions=()):
        writer = self.writer_factory(self.reader, allowed)
        try:
            operation(writer)
            for entry in writer.writes:
                if entry['readback_matches']:
                    continue
                address = int(entry.get('address', '0x0'), 16)
                if address in dynamic_positions and allowed.get(address) == 12:
                    # Game simulation can overwrite a coordinate request before
                    # its immediate readback. This is NOT success: the existing
                    # settled-position checks must pass, or retry/fail boundedly.
                    self._record('position_readback_mismatch_pending_settle',
                                 address=entry['address'], requested=entry.get('requested'),
                                 readback=entry.get('readback'))
                    continue
                raise RuntimeError(f'Reset field readback did not match the requested value: '
                                   f'address={entry.get("address", "unknown")}')
        finally:
            self.writes.extend(writer.writes)
            writer.close()

    def _coordinates(self, actor, role, target):
        character = int(actor['character_address'], 16)
        status = int(actor['status_address'], 16)
        if self.reader._pointer(status + 8) != character:
            raise RuntimeError(f'{role} coordinate chain owner mismatch')
        address = self.reader._pointer(self.reader._pointer(character + 0x1ff8) + 0x68) + 0x80
        position = struct.unpack('<3f', self.reader.read(address, 12))
        if len(target) != 3 or not all(math.isfinite(v) for v in position + tuple(target)):
            raise RuntimeError(f'Non-finite or invalid {role} reset position')
        if math.dist(position, config.RESET_POSITION) > config.RESET_MAX_DISTANCE:
            self._record('actor_outside_reset_arena', role=role, position=position,
                         distance=math.dist(position, config.RESET_POSITION),
                         character_address=actor['character_address'])
            raise RuntimeError(f'{role} is outside the configured reset arena: '
                               f'position={position}, distance={math.dist(position, config.RESET_POSITION):.2f}')
        if math.dist(target, config.RESET_POSITION) > config.RESET_MAX_DISTANCE:
            raise RuntimeError(f'{role} target is outside the configured reset arena')
        return address, position

    def run(self):
        self.protection_started = False
        with ExitStack() as scope:
            result = self._run(scope)
        if self.protection_started:
            # Capture reward baseline after both trainer protections are disabled.
            fresh = self.read_combat()
            if self.identity(fresh) != self.identity(result):
                raise RuntimeError('Actors changed while restoring trainer toggles')
            if fresh['player']['hp'] <= 0 or fresh['boss']['hp'] <= 0:
                raise RuntimeError('Actor died while restoring trainer toggles; no episode started')
            self._record('trainer_restored_baseline', fresh)
            return fresh
        return result

    def _run(self, scope):
        self.writes = []
        self.events = []
        deadline = self.clock() + config.RESET_TIMEOUT_SECONDS
        if self.startup_protected:
            if self.protection_factory is None:
                raise RuntimeError('Startup protection requires a cleanup handler')
            scope.enter_context(self.protection_factory(self._record))
            self.protection_started = True
        state = self._wait_state(deadline)
        self._record('initial', state)
        # Every teleport needs protection, including the living reset after the
        # training reset. Startup already adopted both active protections.
        if self.protection_factory is not None and not self.protection_started:
            scope.enter_context(self.protection_factory(self._record))
            self.protection_started = True
        protection_wait_done = False
        def wait_after_protection_once(reason='death'):
            nonlocal protection_wait_done
            if not protection_wait_done:
                self._record(reason + '_wait_started', seconds=config.RESET_DEATH_WAIT_SECONDS)
                self.sleep(config.RESET_DEATH_WAIT_SECONDS)
                protection_wait_done = True
                self._record(reason + '_wait_completed')

        if state['player']['hp'] == 0:
            wait_after_protection_once()
        elif self.protection_started:
            wait_after_protection_once('protection')

        # A reload may replace the actors after the first positive HP reading.
        # Retry a bounded number of times, re-enumerating before every write set.
        for attempt in range(3):
            if self.clock() >= deadline:
                break
            state = self._wait_state(deadline)
            if state['player']['hp'] == 0:
                wait_after_protection_once()
                fresh = self._wait_state(deadline)
                if self.identity(fresh) != self.identity(state):
                    self._record('actors_changed_before_revive', fresh, attempt=attempt + 1)
                    continue
                self._coordinates(fresh['player'], 'Player', config.RESET_POSITION)
                if fresh['player']['hp'] > 0:
                    # Game revived independently between reads; do not overwrite it.
                    continue
                status = int(fresh['player']['status_address'], 16)
                maximum = fresh['player']['max_hp']
                self._record('revive_requested', fresh)
                self._write({status + 0x130: 4},
                            lambda w: w.write_int(status + 0x130, maximum))
                # Observe the existing post-write settling interval rather than
                # sleeping through a death/reload. Positive HP alone is not proof
                # that the death animation has ended; final position/camera/lock
                # checks still apply before an episode can start.
                settle_until = self.clock() + config.RESET_REVIVE_WAIT_SECONDS
                while self.clock() < settle_until:
                    if self.clock() >= deadline:
                        raise RuntimeError('Reset timed out during revival monitoring')
                    self.sleep(min(.1, settle_until - self.clock(), deadline - self.clock()))
                    state = self._wait_state(deadline)
                    self._record('revive_poll', state)
                    self._coordinates(state['player'], 'Player', config.RESET_POSITION)
                    if self.identity(state) != self.identity(fresh):
                        self._record('actors_changed_during_revive', state)
                        break
                    if state['player']['hp'] <= 0:
                        break
                self._record('revive_settled', state)
                if state['player']['hp'] <= 0:
                    self._record('player_still_dead_after_revive', state, attempt=attempt + 1)
                    continue
            player, boss = state['player'], state['boss']
            player_status = int(player['status_address'], 16)
            boss_status = int(boss['status_address'], 16)
            target = config.RESET_POSITION
            boss_target = config.RESET_BOSS_POSITION
            coords, position = self._coordinates(player, 'Player', target)
            boss_coords, boss_position = self._coordinates(boss, 'Boss', boss_target)
            if abs(coords - boss_coords) < 12:
                raise RuntimeError('Player and Boss coordinate fields overlap; reset cancelled')
            if math.dist(target, boss_target) < 1.:
                raise RuntimeError('Player and Boss reset positions must be separated by at least 1 unit')
            lock = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
            if self.reader.read(lock, 1)[0] not in (0, 1):
                raise RuntimeError('Invalid lock flag')
            fresh = self._wait_state(deadline)
            if self.identity(fresh) != self.identity(state):
                self._record('actors_changed_before_write', fresh, attempt=attempt + 1)
                continue
            if fresh['player']['hp'] <= 0:
                self._record('player_died_before_teleport', fresh, attempt=attempt + 1)
                continue
            allowed = {coords: 12, boss_coords: 12,
                       player_status + 0x130: 4, boss_status + 0x130: 4,
                       player_status + 0x148: 4, boss_status + 0x148: 4}
            self._record('teleport_targets', state, player_before=position, player_target=target,
                         boss_before=boss_position, boss_target=boss_target)

            def apply(writer):
                writer.write_position(coords, target)
                writer.write_position(boss_coords, boss_target)
                writer.write_int(player_status + 0x130, player['max_hp'])
                writer.write_int(boss_status + 0x130, boss['max_hp'])
                # Remaining endurance is stored here: maximum means an empty posture bar.
                writer.write_int(player_status + 0x148, player['max_posture'])
                writer.write_int(boss_status + 0x148, boss['max_posture'])

            self._write(allowed, apply, dynamic_positions=(coords, boss_coords))
            self._settle_positions(attempt + 1)
            after = self._wait_state(deadline)
            if self.identity(after) != self.identity(state):
                self._record('actors_changed_after_settle', after, attempt=attempt + 1)
                continue
            _, player_after = self._coordinates(after['player'], 'Player', target)
            _, boss_after = self._coordinates(after['boss'], 'Boss', boss_target)
            player_distance = math.dist(player_after, target)
            boss_distance = math.dist(boss_after, boss_target)
            positions_ok = (player_distance <= config.RESET_PLAYER_POSITION_TOLERANCE and
                            boss_distance <= config.RESET_BOSS_POSITION_TOLERANCE)
            self._record('positions_settled' if positions_ok else 'position_not_settled', after,
                         attempt=attempt + 1, player_position=player_after, boss_position=boss_after,
                         player_distance=player_distance, boss_distance=boss_distance)
            if not positions_ok:
                continue
            if after['player']['hp'] > 0 and after['boss']['hp'] > 0:
                if self.camera_restore is not None:
                    # Release target tracking before submitting the native camera request.
                    self._release_lock_for_camera(after, deadline)
                    self.sleep(.05)
                    self._record('camera_restore_started')
                    camera_result = self.camera_restore()
                    self._record('camera_restore_completed', result=camera_result)
                locked = self._acquire_lock(after, deadline)
                if locked is not None:
                    locked = self._approach_boss(locked, deadline)
                    self._record('ready', locked)
                    return locked
            else:
                self._record('actor_dead_after_settle', after, attempt=attempt + 1)
        detail = self.events[-1] if self.events else {'reason': 'deadline_expired'}
        raise RuntimeError(f'Reset failed; no episode started. Last check: {detail}')

