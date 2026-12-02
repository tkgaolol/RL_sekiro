"""Combat telemetry adapter; screenshots are used only as policy observations."""
import math
import win32gui
import win32process
from contextlib import nullcontext
from src import config
from src.memory_reader import SekiroMemoryReader
from src.memory_reset import EncounterReset, ScopedMemoryAdapter
from src.trainer_hotkeys import reset_protection
from src.camera_memory import CameraRequestStalled, restore_camera_memory


class LockLostError(RuntimeError):
    """Sampling lost target lock and requires a protected encounter reset."""


class MemoryStateProvider:
    def __init__(self, pid=None):
        if pid is None:
            handle = win32gui.FindWindow(None, 'Sekiro')
            if not handle:
                raise RuntimeError('Sekiro window not found; start the game first')
            _, pid = win32process.GetWindowThreadProcessId(handle)
        self.reader = SekiroMemoryReader(pid)

    def read(self):
        return self.reader.read_combat(config.MEMORY_BOSS_MAX_HP,
                                       config.MEMORY_BOSS_MAX_POSTURE)

    def read_combat_positions(self, state):
        positions = {role: self.reader.read_character_position(state[role])
                     for role in ('player', 'boss')}
        if any(math.dist(position, config.RESET_POSITION) > config.RESET_MAX_DISTANCE
               for position in positions.values()):
            raise RuntimeError('Combat position is outside the configured arena')
        return positions

    def read_boss_animation(self):
        bound = getattr(self.reader, '_bound_boss_character', None)
        if bound is None:
            raise RuntimeError('Boss is not bound for animation observation')
        return self.reader.read_character_animation(int(bound, 16))

    def clear_boss_binding(self):
        """Force the next read to identify the configured Boss from its profile."""
        self.reader._bound_boss_character = None

    def close(self):
        self.reader.close()

    def ensure_locked(self, *, allow_restore=True):
        address = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
        flag = self.reader.read(address, 1)[0]
        if flag not in (0, 1):
            raise RuntimeError('Invalid lock flag')
        if flag == 0:
            if not allow_restore:
                raise LockLostError('Target lock flag is 0; reset encounter')
            self._write_field(address, 1, True)

    def _write_field(self, address, size, value):
        writer = ScopedMemoryAdapter(self.reader, {address: size})
        try:
            if size == 1:
                writer.write_bool(address, value)
            else:
                writer.write_int(address, value)
            if any(not w['readback_matches'] for w in writer.writes):
                raise RuntimeError('Combat field write verification failed')
        finally:
            writer.close()

    def refill_boss(self, observed):
        fresh = self.read()
        if EncounterReset.identity(fresh) != EncounterReset.identity(observed):
            raise RuntimeError('Actors changed before Boss refill')
        boss = fresh['boss']
        self._write_field(int(boss['status_address'], 16) + 0x130, 4, boss['max_hp'])
        # +0x148 stores remaining endurance; maximum clears accumulated posture.
        self._write_field(int(boss['status_address'], 16) + 0x148, 4, boss['max_posture'])

    def refill_player(self, observed):
        fresh = self.read()
        if EncounterReset.identity(fresh) != EncounterReset.identity(observed):
            raise RuntimeError('Actors changed before player refill')
        player = fresh['player']
        # Never revive a player who died between the step read and this check.
        if player['hp'] <= 0:
            return False
        self._write_field(int(player['status_address'], 16) + 0x130, 4, player['max_hp'])
        # +0x148 stores REMAINING endurance; full endurance means zero posture.
        self._write_field(int(player['status_address'], 16) + 0x148, 4, player['max_posture'])
        return True

    def _restore_camera_for_reset(self):
        expected = EncounterReset.identity(self.read())
        previous_attempts = []
        for attempt in range(2):
            report = {}
            try:
                result = restore_camera_memory(self.reader, config.RESET_CAMERA_YAW,
                                               config.RESET_CAMERA_PITCH, diagnostic=report)
            except BaseException as exc:
                self.last_camera_report.clear()
                self.last_camera_report.update(report)
                if previous_attempts:
                    self.last_camera_report['previous_attempts'] = previous_attempts
                if not isinstance(exc, CameraRequestStalled):
                    raise
                # The native request may be reissued only after its own cleanup
                # verified that the old pending request was cancelled.
                if (attempt or not report.get('pending_request_cancelled') or
                        report.get('cleanup_error')):
                    raise
                previous_attempts.append(report)
                fresh = self.read()
                if (EncounterReset.identity(fresh) != expected or
                        fresh['player']['hp'] <= 0 or fresh['boss']['hp'] <= 0):
                    raise RuntimeError('Actors changed or died before camera retry')
            else:
                self.last_camera_report.clear()
                self.last_camera_report.update(report)
                if previous_attempts:
                    self.last_camera_report['previous_attempts'] = previous_attempts
                return result

    def reset_encounter(self, *, startup_protected=False, externally_protected=False):
        if startup_protected and externally_protected:
            raise ValueError('Startup and external protection cannot both own reset')
        self.last_camera_report = {}
        resetter = EncounterReset(self.reader, self.read,
                                  startup_protected=startup_protected, trace_positions=True,
                                  protection_factory=(lambda record: nullcontext()) if externally_protected else
                                      (lambda record: reset_protection(record, already_active=startup_protected)),
                                  camera_restore=self._restore_camera_for_reset)
        try:
            state = resetter.run()
            self.last_reset_report = {'status': 'ready', 'events': resetter.events}
            return state
        except BaseException as exc:
            self.last_reset_report = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                                      'events': resetter.events}
            raise
        finally:
            self.last_reset_writes = resetter.writes
            self.last_reset_report['writes'] = resetter.writes
            self.last_reset_report['camera_diagnostic'] = self.last_camera_report
