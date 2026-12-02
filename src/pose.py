"""YOLO pose features and temporal tracking for policy observations."""
from src.config import YOLO_IMAGE_SIZE
import numpy as np
from pathlib import Path

YOLO_WEIGHTS = Path(__file__).resolve().parents[1] / 'pose_model' / 'yolov8s-pose.pt'

def alpha_features(box, points):
    """Match alpha's 74 feature layout, including confidence one-hot flags."""
    box = np.asarray(box, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    if box.shape != (5,) or points.shape != (17, 3):
        raise ValueError('Expected bbox (5,) and COCO keypoints (17,3)')
    if not np.isfinite(box).all() or not np.isfinite(points).all():
        raise ValueError('Non-finite pose')
    bbox = np.zeros(6, dtype=np.float32)
    bbox[:4] = box[:4]
    bbox[5 if box[4] > .5 else 4] = 1
    keypoints = np.zeros((17, 4), dtype=np.float32)
    keypoints[:, :2] = points[:, :2] - points[:, :2].min(axis=0)
    keypoints[:, 2] = points[:, 2] <= .3
    keypoints[:, 3] = points[:, 2] > .3
    return np.concatenate((bbox, keypoints.ravel()))


def select_hidden_player_boss(poses, minimum_joints=6):
    """Only valid when the player is hidden and the arena has one visible enemy.

    Never fall back to a stale pose or choose among multiple detections.
    This is a scene assumption, not semantic Boss identity recognition.
    """
    if not poses:
        return {'valid': False, 'index': None, 'reason': 'missing', 'valid_joints': 0}
    if len(poses) != 1:
        return {'valid': False, 'index': None, 'reason': 'ambiguous', 'valid_joints': 0}
    box = np.asarray(poses[0]['bbox'])
    points = np.asarray(poses[0]['keypoints'])
    if (box.shape != (5,) or points.shape != (17, 3) or
            not np.isfinite(box).all() or not np.isfinite(points).all() or
            box[2] <= box[0] or box[3] <= box[1]):
        return {'valid': False, 'index': None, 'reason': 'invalid_pose', 'valid_joints': 0}
    joints = int((points[:, 2] > .3).sum())
    valid = bool(box[4] > .5 and joints >= minimum_joints)
    return {'valid': valid, 'index': 0 if valid else None,
            'reason': 'unique_visible_candidate' if valid else 'low_confidence',
            'valid_joints': joints}


def box_iou(a, b):
    left = np.maximum(a[:2], b[:2])
    right = np.minimum(a[2:4], b[2:4])
    intersection = float(np.prod(np.maximum(0, right - left)))
    area_a = float(np.prod(np.maximum(0, np.asarray(a[2:4]) - a[:2])))
    area_b = float(np.prod(np.maximum(0, np.asarray(b[2:4]) - b[:2])))
    return intersection / max(area_a + area_b - intersection, 1e-6)


def remap_poses(poses, origin):
    """Translate crop coordinates to full-frame coordinates without mutating results."""
    x, y = origin
    mapped = []
    for pose in poses:
        box = pose['bbox'].copy()
        points = pose['keypoints'].copy()
        box[:4] += np.array([x, y, x, y], dtype=box.dtype)
        points[:, :2] += np.array([x, y], dtype=points.dtype)
        mapped.append({'bbox': box, 'keypoints': points})
    return mapped


class BossPoseTracker:
    """Conservative spatial association for the hidden-player, single-enemy arena.

    Emits only current detections, never an old pose. Acquisition needs two
    consistent frames; association ambiguity or loss emits an invalid result.
    Box continuity is not proof of semantic identity.
    """
    def __init__(self, max_gap=.75):
        self.max_gap = max_gap
        self.track_id = 0
        self.reset()

    def reset(self):
        self.box = None
        self.last_seen = None
        self.pending = None
        self.pending_time = None
        self.shape = None
        self.misses = 0
        self.force_search = False

    def prepare(self, shape, now):
        shape = tuple(shape[:2])
        if self.shape != shape or (self.last_seen is not None and now - self.last_seen > self.max_gap):
            self.reset()
        self.shape = shape

    def roi(self, shape, now):
        self.prepare(shape, now)
        h, w = self.shape
        if self.force_search or self.misses >= 2:
            return (0, 0, w, h)
        if self.box is None:
            # A centered square preserves more Boss pixels than resizing the entire widescreen frame.
            size = min(w, h) * .94
            cx, cy = w * .5, h * .49
        else:
            cx, cy = (self.box[:2] + self.box[2:4]) / 2
            size = max(float(max(self.box[2:4] - self.box[:2])) * 2.0, min(w, h) * .65)
            # A training action can leave nearly a second between observations.
            # Grow the search area with elapsed time instead of using a tight
            # preview-sized crop around an old location.
            age = max(0., now - self.last_seen) if self.last_seen is not None else 0.
            size = max(size, min(w, h) * min(1.35, .65 + age))
        rw, rh = min(w, int(size)), min(h, int(size))
        x = int(np.clip(cx - rw / 2, 0, w - rw))
        y = int(np.clip(cy - rh / 2, 0, h - rh))
        return (x, y, x + rw, y + rh)

    def update(self, poses, shape, now):
        self.prepare(shape, now)
        eligible = [i for i, p in enumerate(poses) if select_hidden_player_boss([p])['valid']]
        reason = 'missing' if not poses else 'low_confidence'
        chosen = None
        if self.box is not None:
            ranked = sorted(((box_iou(self.box, poses[i]['bbox']), i) for i in eligible), reverse=True)
            ranked = [(score, i) for score, i in ranked if score >= .15]
            if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .15):
                chosen = ranked[0][1]
            elif ranked:
                reason = 'ambiguous_match'
            elif eligible:
                reason = 'discontinuous'
        elif len(eligible) == 1:
            i = eligible[0]
            box = poses[i]['bbox'][:4]
            if (self.pending is not None and now - self.pending_time <= self.max_gap
                    and box_iou(self.pending, box) >= .25):
                chosen = i
                self.track_id += 1
            else:
                self.pending = box.copy()
                self.pending_time = now
                reason = 'confirming'
        elif len(eligible) > 1:
            reason = 'ambiguous_acquisition'

        if chosen is None:
            self.misses += 1
            if reason != 'confirming':
                self.pending = self.pending_time = None
            return {'valid': False, 'index': None, 'reason': reason,
                    'valid_joints': 0, 'track_id': None}
        self.box = poses[chosen]['bbox'][:4].copy()
        self.last_seen = now
        self.pending = self.pending_time = None
        self.misses = 0
        self.force_search = False
        return {'valid': True, 'index': chosen, 'reason': 'tracked', 'track_id': self.track_id,
                'valid_joints': int((poses[chosen]['keypoints'][:, 2] > .3).sum())}

    def predict(self, detector, frame, now):
        x1, y1, x2, y2 = self.roi(frame.shape, now)
        local = detector.predict(frame[y1:y2, x1:x2])
        poses = remap_poses(local, (x1, y1))
        # A clipped detection can create a misleading body shape; retry a wider view next frame.
        clipped = set()
        for i, pose in enumerate(poses):
            b = pose['bbox']
            if ((x1 > 0 and b[0] <= x1 + 4) or (y1 > 0 and b[1] <= y1 + 4) or
                    (x2 < frame.shape[1] and b[2] >= x2 - 4) or
                    (y2 < frame.shape[0] and b[3] >= y2 - 4)):
                clipped.add(i)
        usable = [p for i, p in enumerate(poses) if i not in clipped]
        indices = [i for i in range(len(poses)) if i not in clipped]
        target = self.update(usable, frame.shape, now)
        if target['valid']:
            target['index'] = indices[target['index']]
        elif clipped:
            target['reason'] = 'crop_edge'
            self.force_search = True
        return poses, target, (x1, y1, x2, y2)


class YoloPose:
    def __init__(self, device='0', imgsz=YOLO_IMAGE_SIZE, confidence=.25):
        from ultralytics import YOLO
        if not YOLO_WEIGHTS.is_file():
            raise FileNotFoundError(f'Missing YOLOv8s-pose weights: {YOLO_WEIGHTS}')
        self.model = YOLO(str(YOLO_WEIGHTS), task='pose')
        self.device, self.imgsz, self.confidence = device, imgsz, confidence

    def predict(self, image):
        result = self.model.predict(image, device=self.device, imgsz=self.imgsz,
                                    conf=self.confidence, verbose=False,
                                    project=str(YOLO_WEIGHTS.parents[1]), name='.',
                                    exist_ok=True, save=False, save_txt=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        points = result.keypoints.data.cpu().numpy()
        return [{'bbox': np.append(box, score).astype(np.float32), 'keypoints': pose}
                for box, score, pose in zip(boxes, scores, points)]
