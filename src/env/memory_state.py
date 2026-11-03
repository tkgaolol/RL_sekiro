"""Combat telemetry adapter; screenshots are used only as policy observations."""
import win32gui
import win32process
from contextlib import nullcontext
from src import config
from src.memory_reader import SekiroMemoryReader
from src.memory_reset import EncounterReset, ScopedMemoryAdapter
from src.trainer_hotkeys import reset_protection
from src.camera_memory import restore_camera_memory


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

    def close(self):
        self.reader.close()

    def ensure_locked(self):
        address = self.reader._pointer(self.reader.base + 0x3d78058) + 0x2831
        flag = self.reader.read(address, 1)[0]
        if flag not in (0, 1):
            raise RuntimeError('Invalid lock flag')
        if flag == 0:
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

    def reset_encounter(self, *, startup_protected=False, externally_protected=False):
        if startup_protected and externally_protected:
            raise ValueError('Startup and external protection cannot both own reset')
        self.last_camera_report = {}
        resetter = EncounterReset(self.reader, self.read,
                                  startup_protected=startup_protected, trace_positions=True,
                                  protection_factory=(lambda record: nullcontext()) if externally_protected else
                                      (lambda record: reset_protection(record, already_active=startup_protected)),
                                  camera_restore=lambda: restore_camera_memory(self.reader,
                                      config.RESET_CAMERA_YAW, config.RESET_CAMERA_PITCH,
                                      diagnostic=self.last_camera_report))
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
