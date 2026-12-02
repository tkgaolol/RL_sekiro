"""Capture once, derive policy pixels and current YOLO pose from the same frame."""
import os
from pathlib import Path
import time

import numpy as np

from .observation import ObservationManager
from src.observation_input import crop_focus, policy_image, pose_to_policy
from src.pose import YoloPose, alpha_features, BossPoseTracker
from src.config import YOLO_IMAGE_SIZE, POSE_TRACK_MAX_GAP_SECONDS


def missing_pose():
    return alpha_features(np.zeros(5, np.float32), np.zeros((17, 3), np.float32))


class FusionObservationManager(ObservationManager):
    def __init__(self, detector=None, device='0'):
        super().__init__()
        os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[2]
                                                     / 'diagnostics' / 'ultralytics'))
        self.detector = detector if detector is not None else YoloPose(device=device)
        # RL steps include held keys, action waits and capture/inference. The
        # tracker timeout must cover the interval between training steps.
        self.tracker = BossPoseTracker(max_gap=POSE_TRACK_MAX_GAP_SECONDS)
        self.last_pose_info = {}

    def reset_tracking(self):
        self.tracker.reset()
        self.last_pose_info = {}

    def warmup(self):
        self.detector.predict(np.zeros((YOLO_IMAGE_SIZE, YOLO_IMAGE_SIZE, 3), dtype=np.uint8))

    def from_frame(self, frame):
        focus, _ = crop_focus(frame)
        started = time.perf_counter()
        poses, target, roi = self.tracker.predict(self.detector, frame, started)
        features = missing_pose()
        if target['valid']:
            mapped = pose_to_policy(poses[target['index']], frame.shape, self.width, self.height)
            features = alpha_features(mapped['bbox'], mapped['keypoints'])
        self.last_pose_info = {**target, 'detections': len(poses), 'pose_roi': list(roi),
                               'selector': 'quality_temporal_burst_v2',
                               'candidates': [{'bbox': p['bbox'].tolist(),
                                               'keypoints': p['keypoints'].tolist()} for p in poses],
                               'inference_ms': (time.perf_counter() - started) * 1000}
        return {'image': policy_image(focus, self.width, self.height), 'pose': features}

    def get_screen_state(self):
        # Confirmation needs NEW screenshots, not a second inference on the same
        # frozen frame. Keep both policy branches paired to the final screenshot.
        started = time.perf_counter()
        attempts = []
        for attempt in range(3):
            capture_start = time.perf_counter()
            frame = self.get_client_frame()
            capture_end = time.perf_counter()
            state = self.from_frame(frame)
            attempts.append({**self.last_pose_info, 'capture_start': capture_start,
                             'capture_end': capture_end,
                             'elapsed_ms': (time.perf_counter()-started)*1000})
            if self.last_pose_info['valid'] or attempt == 2:
                break
            reason = self.last_pose_info['reason']
            if reason == 'discontinuous':
                # Do not attach a distant candidate to the old track. Reacquire
                # with two fresh, consistent frames using the same quality rules.
                self.tracker.reset()
                self.tracker.prepare(frame.shape, time.perf_counter())
            if reason != 'confirming':
                self.tracker.force_search = True
            time.sleep(.02)
        self.last_pose_info.update(attempts=attempts, capture_attempts=len(attempts),
                                   capture_start=attempts[-1]['capture_start'],
                                   capture_end=attempts[-1]['capture_end'],
                                   observation_end=time.perf_counter(),
                                   recovered=len(attempts)>1 and self.last_pose_info['valid'],
                                   observation_ms=(time.perf_counter()-started)*1000)
        return state
