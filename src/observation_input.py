"""Shared image geometry for policy observations and YOLO diagnostics.

Game-client BGR uint8 -> native-resolution focus crop -> CHW BGR uint8 policy
image. Agents divide by 255 exactly once, on their device before inference.
"""
import cv2
import numpy as np
from src import config


def focus_bounds(shape):
    h, w = shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError('Empty client image')
    rw, rh = config.FOCUS_REFERENCE_SIZE
    x1, y1, x2, y2 = config.FOCUS_RECT
    bounds = (round(x1 * w / rw), round(y1 * h / rh),
              round(x2 * w / rw), round(y2 * h / rh))
    if not (0 <= bounds[0] < bounds[2] <= w and 0 <= bounds[1] < bounds[3] <= h):
        raise ValueError('Focus crop is outside the client image')
    return bounds


def crop_focus(frame):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected HWC BGR uint8 client frame')
    x1, y1, x2, y2 = focus_bounds(frame.shape)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def policy_image(focus, width=None, height=None):
    width = config.WIDTH if width is None else width
    height = config.HEIGHT if height is None else height
    if focus.ndim != 3 or focus.shape[2] != 3 or focus.dtype != np.uint8:
        raise ValueError('Expected HWC BGR uint8 focus crop')
    image = cv2.resize(focus, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def pose_to_policy(pose, client_shape, width=None, height=None):
    """Full-client coordinates -> policy pixels; retain out-of-crop coordinates.

    Do not clamp an invisible joint to the image edge and invent a location.
    This mapping changes coordinates only, not detection confidence.
    """
    width = config.WIDTH if width is None else width
    height = config.HEIGHT if height is None else height
    x1, y1, x2, y2 = focus_bounds(client_shape)
    scale = np.array([width / (x2 - x1), height / (y2 - y1)], dtype=np.float32)
    box, points = pose['bbox'].copy(), pose['keypoints'].copy()
    box[:4] = ((box[:4].reshape(2, 2) - (x1, y1)) * scale).ravel()
    points[:, :2] = (points[:, :2] - (x1, y1)) * scale
    return {'bbox': box, 'keypoints': points}


def observation_spec(width, height):
    return {'version': 1, 'shape': [3, height, width], 'color': 'BGR',
            'storage': 'uint8_0_255', 'network': 'float32_0_1',
            'reference_size': list(config.FOCUS_REFERENCE_SIZE),
            'focus_rect': list(config.FOCUS_RECT), 'resize': 'INTER_AREA'}


def validate_observation_spec(checkpoint, width, height):
    if checkpoint.get('observation_spec') != observation_spec(width, height):
        raise ValueError('Checkpoint image input is incompatible (shape/crop/normalization). '
                         'Start a new training run for the current observation configuration.')
