"""Native 1.6 camera reset request, verified in game and used by encounter reset.

Observed native setter RVA 734690 stages (pitch,yaw,pitch,yaw) at
ChrExFollowCam+180 and sets the two bytes at +164 to 1. Update RVA
73D672 consumes +180 into +170/+2B0; it clears +165, then +164 at
RVA 74141C. Verify the live instructions before writing these fields.
"""
import math
import struct
import time

from src.camera_reset import angle_difference, check_game_input, read_camera
from src.memory_reset import ScopedMemoryAdapter

SIGNATURES = {
    0x734690: bytes.fromhex('488b41600f28e20f28e90f14e20f14e90f14ec0f29a88001000066c780640100000101'),
    0x73D672: bytes.fromhex('80be64010000000f84e100000080be65010000007431c68665010000000f288680010000660f7f8670010000c686a3020000000f288e70010000660f7f8eb0020000'),
}


class CameraRequestStalled(RuntimeError):
    """The native camera request remained pending until the bounded deadline."""


def camera_objects(reader):
    camera = reader._pointer(reader._pointer(reader.base + 0x3D5C0A0) + 0x30)
    return camera, reader._pointer(camera + 0x60)


def restore_camera_memory(reader, yaw, pitch, *, diagnostic=None,
                          check=check_game_input, sleep=time.sleep,
                          clock=time.monotonic, writer_factory=ScopedMemoryAdapter):
    """Submit one native request, then verify consumption and stable matrix angles.

    No mouse input, executable patches, injections, or persistent angle freeze.
    On failure cancel an unconsumed request; do not silently retry another method.
    """
    if not all(math.isfinite(v) for v in (yaw, pitch)) or abs(pitch) > 1.3:
        raise ValueError('Invalid camera angles')
    yaw = angle_difference(yaw, 0.)
    report = {} if diagnostic is None else diagnostic
    report.update(status='validating', target={'yaw': yaw, 'pitch': pitch}, samples=[])
    writer = None
    submitted = False
    objects = None
    try:
        check()
        for offset, signature in SIGNATURES.items():
            if reader.read(reader.base + offset, len(signature)) != signature:
                raise RuntimeError(f'Camera code signature mismatch at RVA {offset:x}; no writes')
        objects = camera_objects(reader)
        _, follow = objects
        lock = reader._pointer(reader.base + 0x3D78058) + 0x2831
        if reader.read(lock, 1) != b'\0':
            raise RuntimeError('Unlock target before native camera test')
        flags = reader.read(follow + 0x164, 2)
        if flags != b'\0\0':
            raise RuntimeError('Camera already has a pending reset; no writes')
        report['before'] = read_camera(reader)
        original = reader.read(follow + 0x180, 16)
        staged = struct.pack('<4f', pitch, yaw, pitch, yaw)
        writer = writer_factory(reader, {follow + 0x180: 16, follow + 0x164: 2})
        check()
        if camera_objects(reader) != objects:
            raise RuntimeError('Camera object changed before write')
        writer._write(follow + 0x180, staged)
        if reader.read(follow + 0x180, 16) != staged:
            raise RuntimeError('Camera request payload did not persist')
        submitted = True
        writer._write(follow + 0x164, b'\1\1')
        start = clock()
        stable_since = None
        report['status'] = 'submitted'
        while clock() - start < 2.:
            check()
            if camera_objects(reader) != objects:
                raise RuntimeError('Camera object changed during request')
            if reader.read(lock, 1) != b'\0':
                raise RuntimeError('Target lock changed during camera request')
            flags_now = reader.read(follow + 0x164, 2)
            actual = read_camera(reader)
            elapsed = clock() - start
            report['samples'].append(dict(actual, elapsed=elapsed, flags=flags_now.hex()))
            aligned = (abs(angle_difference(yaw, actual['yaw'])) < .012 and
                       abs(pitch - actual['pitch']) < .012)
            if flags_now == b'\0\0' and aligned:
                if stable_since is None:
                    stable_since = clock()
                if clock() - stable_since >= .3:
                    report.update(status='angles_verified', after=actual,
                                  visual_match_verified=False)
                    return report
            else:
                stable_since = None
            sleep(.02)
        if flags_now != b'\0\0':
            raise CameraRequestStalled('Native camera request remained pending for 2 seconds')
        raise RuntimeError('Native camera request did not produce stable target angles within 2 seconds')
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if writer:
            try:
                # Cancel only our pending payload, even after focus/F8 cancellation.
                # Consumed requests require no undo: the game clears both flags.
                if camera_objects(reader) == objects:
                    pending = reader.read(follow + 0x164, 2)
                    ours = reader.read(follow + 0x180, 16) == staged
                    if ours and (not submitted or pending[1] == 1):
                        writer._write(follow + 0x164, flags)
                        writer._write(follow + 0x180, original)
                        report['pending_request_cancelled'] = True
            except Exception as exc:
                report['cleanup_error'] = str(exc)
            finally:
                report['writes'] = writer.writes
                writer.close()
