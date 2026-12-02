"""Record one combat attempt as a VS Code-compatible H.264 MP4."""

from pathlib import Path
import shutil
import subprocess
import threading
import time

import cv2


class BattleVideoRecorder:
    def __init__(self, path, frame_source, *, fps=30, width=1280, ffmpeg=None):
        if not 1 <= fps <= 60 or width < 320 or width % 2:
            raise ValueError('Video fps must be 1..60 and width must be even and >= 320')
        self.path = Path(path)
        self.frame_source = frame_source
        self.fps = fps
        self.width = width
        self.ffmpeg = ffmpeg or shutil.which('ffmpeg')
        if self.ffmpeg is None:
            raise RuntimeError('ffmpeg is required to record evaluation video')
        self.process = None
        self.thread = None
        self.stop_event = threading.Event()
        self.error = None
        self.frame_count = 0
        self.start_ns = None
        self.last_frame = None
        self.stderr_file = None

    def _frame(self):
        frame = self.frame_source()
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError('Game capture did not return a BGR frame')
        return cv2.resize(frame, (self.width, self.height),
                          interpolation=cv2.INTER_AREA).tobytes()

    def start(self):
        if self.process is not None:
            raise RuntimeError('Video recorder already started')
        first = self.frame_source()
        if first is None or first.ndim != 3 or first.shape[2] != 3:
            raise RuntimeError('Game capture did not return a BGR frame')
        self.height = max(2, round(first.shape[0] * self.width / first.shape[1] / 2) * 2)
        self.last_frame = cv2.resize(first, (self.width, self.height),
                                     interpolation=cv2.INTER_AREA).tobytes()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        command = [self.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s:v',
                   f'{self.width}x{self.height}', '-r', str(self.fps),
                   '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                   '-crf', '20', '-profile:v', 'baseline', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(self.path)]
        self.stderr_file = self.path.with_suffix('.ffmpeg.log').open('wb')
        try:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self.stderr_file,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.process.stdin.write(self.last_frame)
            self.frame_count = 1
            self.start_ns = time.perf_counter_ns()
            self.thread = threading.Thread(target=self._capture_loop,
                                           name='battle-video', daemon=True)
            self.thread.start()
        except BaseException:
            self._abort_start()
            raise
        return self

    def _abort_start(self):
        if self.process is not None:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.stderr_file is not None:
            self.stderr_file.close()

    def _capture_loop(self):
        try:
            while not self.stop_event.is_set():
                target_ns = self.start_ns + round(self.frame_count * 1e9 / self.fps)
                wait_seconds = (target_ns - time.perf_counter_ns()) / 1e9
                if wait_seconds > 0 and self.stop_event.wait(wait_seconds):
                    break
                # Preserve wall-clock playback when capture or encoding runs late.
                if time.perf_counter_ns() - target_ns <= 1e9 / self.fps:
                    self.last_frame = self._frame()
                self.process.stdin.write(self.last_frame)
                self.frame_count += 1
        except (OSError, RuntimeError, ValueError, BrokenPipeError) as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.stop_event.set()

    def check(self):
        if self.error:
            raise RuntimeError(f'Video capture failed: {self.error}')
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f'ffmpeg exited early with code {self.process.returncode}')

    def stop(self):
        if self.process is None:
            return None
        self.stop_event.set()
        self.thread.join(timeout=10)
        if self.thread.is_alive():
            self.process.kill()
            self.process.wait()
            self.stderr_file.close()
            raise RuntimeError('Video capture thread did not stop')
        # Include the final exchange after env.step has settled. Pad any missed
        # slots so constant-frame-rate playback stays close to wall time.
        if not self.error and self.process.poll() is None:
            try:
                self.last_frame = self._frame()
                target_count = max(self.frame_count + 1,
                                   round((time.perf_counter_ns() - self.start_ns)
                                         * self.fps / 1e9) + 1)
                for _ in range(target_count - self.frame_count):
                    self.process.stdin.write(self.last_frame)
                    self.frame_count += 1
            except (OSError, RuntimeError, ValueError, BrokenPipeError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'
        try:
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            return_code = self.process.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            self.process.kill()
            self.process.wait()
            raise RuntimeError('ffmpeg did not finalize video') from exc
        finally:
            self.stderr_file.close()
        if self.error:
            raise RuntimeError(f'Video capture failed: {self.error}')
        if return_code or not self.path.is_file() or self.path.stat().st_size == 0:
            raise RuntimeError(f'ffmpeg failed to finalize {self.path}; '
                               f'see {self.path.with_suffix(".ffmpeg.log")}')
        return {'path': str(self.path), 'frames': self.frame_count,
                'fps': self.fps, 'duration_seconds': self.frame_count / self.fps,
                'width': self.width, 'height': self.height}
