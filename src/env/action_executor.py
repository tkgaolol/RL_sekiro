"""Nonblocking key pulses with explicit replacement and release semantics."""
import threading
import time

from . import directkeys


ACTION_KEYS = {
    'attack': ('J',), 'defense': ('M',), 'dodge': ('LSHIFT',),
    'jump': ('SPACE',), 'left_dodge': ('A', 'LSHIFT'),
    'right_dodge': ('D', 'LSHIFT'), 'back_dodge': ('S', 'LSHIFT'),
}


class TimedKeyExecutor:
    """Only directional dodge may hold a direction and Shift together.

    Every pulse completes its configured minimum hold before its keys release.
    A new action then replaces the previous pulse: release keys in reverse
    order, then press the new combination. Repeating an action creates a fresh
    up/down edge. `neutral` releases without pressing, after any active hold.
    """

    def __init__(self, hold_seconds, *, press=directkeys.PressKey,
                 release=directkeys.ReleaseKey, timer_factory=threading.Timer,
                 clock=time.perf_counter, sleep=time.sleep):
        self.hold_seconds = hold_seconds
        self.press, self.release = press, release
        self.timer_factory, self.clock, self.sleep = timer_factory, clock, sleep
        self.lock = threading.RLock()
        self.active = []
        self.timer = None
        self.hold_deadline = None
        self.generation = 0
        self.events = []
        self.error = None

    def _release_locked(self):
        if self.active and self.hold_deadline is not None:
            remaining = self.hold_deadline - self.clock()
            if remaining > 0:
                self.sleep(remaining)
        while self.active:
            key = self.active[-1]
            try:
                self.release(directkeys.dk[key])
                self.active.pop()
                self.events.append({'event': 'up', 'key': key, 'time': self.clock()})
            except BaseException as exc:
                self.error = exc
                raise
        self.hold_deadline = None

    def _expire(self, generation):
        with self.lock:
            if generation == self.generation:
                self.timer = None
                self._release_locked()

    def dispatch(self, action):
        if action != 'neutral' and action not in ACTION_KEYS:
            raise ValueError(f'Unknown action {action}')
        with self.lock:
            if self.error:
                raise RuntimeError('Prior asynchronous key release failed') from self.error
            self.generation += 1
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            self._release_locked()
            started = self.clock()
            if action != 'neutral':
                try:
                    for key in ACTION_KEYS[action]:
                        self.press(directkeys.dk[key])
                        self.active.append(key)
                        self.events.append({'event': 'down', 'key': key, 'time': self.clock()})
                except BaseException:
                    self._release_locked()
                    raise
                hold = self.hold_seconds[action]
                if hold:
                    self.hold_deadline = self.clock() + hold
                    self.timer = self.timer_factory(hold, self._expire, args=(self.generation,))
                    self.timer.daemon = True
                    self.timer.start()
                else:
                    self._release_locked()
            return {'input_dispatch_start': started, 'input_dispatch_end': self.clock(),
                    'input_hold_target_seconds': self.hold_seconds.get(action, 0.)}

    def release_all(self):
        with self.lock:
            self.generation += 1
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            self._release_locked()

    def drain_events(self):
        with self.lock:
            events, self.events = self.events, []
            return events

    close = release_all
