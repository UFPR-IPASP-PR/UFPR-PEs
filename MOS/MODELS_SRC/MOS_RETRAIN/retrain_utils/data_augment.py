"""
Data augmentation for MOS face detection training.

Implements:
- Random crop with IoF-based face filtering
- Photometric distortion (brightness, contrast, saturation, hue)
- Random horizontal flip (with landmark mirroring)
- Resize to target input size (640x640)
- RGB mean subtraction
"""

import cv2
import numpy as np
from utils.box_utils import matrix_iof


# ImageNet RGB mean values
RGB_MEAN = (104, 117, 123)


def _intersect(box_a, box_b):
    max_xy = np.minimum(box_a[:, 2:], box_b[2:])
    min_xy = np.maximum(box_a[:, :2], box_b[:2])
    inter = np.clip((max_xy - min_xy), a_min=0, a_max=np.inf)
    return inter[:, 0] * inter[:, 1]


def _crop(image, boxes, labels, landmarks, poses, img_dim):
    """Random crop with IoF-based filtering."""
    height, width, _ = image.shape
    pad_image_flag = True

    for _ in range(250):
        # Random scale for crop area
        PRE_SCALES = [0.3, 0.45, 0.6, 0.8, 1.0]
        scale = np.random.choice(PRE_SCALES)
        short_side = min(width, height)
        w = int(short_side * scale)
        h = w

        if width == w:
            l = 0
        else:
            l = np.random.randint(0, width - w)
        if height == h:
            t = 0
        else:
            t = np.random.randint(0, height - h)

        roi = np.array((l, t, l + w, t + h))

        value = matrix_iof(boxes, roi[np.newaxis])
        flag = (value >= 1)
        if not flag.any():
            continue

        centers = (boxes[:, :2] + boxes[:, 2:]) / 2.0
        mask_a = np.logical_and(roi[:2] < centers, centers < roi[2:]).all(axis=1)
        boxes_t = boxes[mask_a].copy()
        labels_t = labels[mask_a].copy()
        landmarks_t = landmarks[mask_a].copy()
        poses_t = poses[mask_a].copy()

        if boxes_t.shape[0] == 0:
            continue

        image_t = image[roi[1]:roi[3], roi[0]:roi[2]]

        boxes_t[:, :2] = np.maximum(boxes_t[:, :2], roi[:2])
        boxes_t[:, :2] -= roi[:2]
        boxes_t[:, 2:] = np.minimum(boxes_t[:, 2:], roi[2:])
        boxes_t[:, 2:] -= roi[:2]

        # Adjust landmarks
        landmarks_t[:, :, :2] -= roi[:2].reshape(1, 1, 2)

        # Filter out invalid landmarks (outside crop)
        for i in range(landmarks_t.shape[0]):
            for j in range(5):
                if landmarks_t[i, j, 0] < 0 or landmarks_t[i, j, 0] > w:
                    landmarks_t[i, j, :] = -1
                if landmarks_t[i, j, 1] < 0 or landmarks_t[i, j, 1] > h:
                    landmarks_t[i, j, :] = -1

        return image_t, boxes_t, labels_t, landmarks_t, poses_t, pad_image_flag

    return image, boxes, labels, landmarks, poses, pad_image_flag


def _distort(image):
    """Photometric distortion."""
    def _convert(image, alpha=1, beta=0):
        tmp = image.astype(float) * alpha + beta
        tmp[tmp < 0] = 0
        tmp[tmp > 255] = 255
        image[:] = tmp

    image = image.copy()

    if np.random.randint(2):
        # Brightness
        _convert(image, beta=np.random.uniform(-32, 32))

    if np.random.randint(2):
        # Contrast
        _convert(image, alpha=np.random.uniform(0.5, 1.5))

    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    if np.random.randint(2):
        # Saturation
        _convert(image[:, :, 1], alpha=np.random.uniform(0.5, 1.5))

    if np.random.randint(2):
        # Hue
        tmp = image[:, :, 0].astype(int) + np.random.randint(-18, 18)
        tmp %= 180
        image[:, :, 0] = tmp

    image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)

    return image


def _mirror(image, boxes, landmarks):
    """Random horizontal flip with landmark mirroring."""
    _, width, _ = image.shape
    if np.random.randint(2):
        image = image[:, ::-1].copy()
        boxes = boxes.copy()
        boxes[:, 0::2] = width - boxes[:, 2::-2]

        # Mirror landmarks
        landmarks = landmarks.copy()
        landmarks[:, :, 0] = width - landmarks[:, :, 0]

        # Swap left-right landmark pairs:
        # 0(left_eye) <-> 1(right_eye)
        # 3(left_mouth) <-> 4(right_mouth)
        # 2(nose) stays
        tmp = landmarks[:, 0, :].copy()
        landmarks[:, 0, :] = landmarks[:, 1, :]
        landmarks[:, 1, :] = tmp

        tmp = landmarks[:, 3, :].copy()
        landmarks[:, 3, :] = landmarks[:, 4, :]
        landmarks[:, 4, :] = tmp

    return image, boxes, landmarks


def _pad_to_square(image, rgb_mean, pad_image_flag):
    """Pad image to square."""
    if not pad_image_flag:
        return image
    height, width, _ = image.shape
    long_side = max(width, height)
    image_t = np.empty((long_side, long_side, 3), dtype=image.dtype)
    image_t[:, :] = rgb_mean
    image_t[0:0 + height, 0:0 + width] = image
    return image_t


def _resize_subtract_mean(image, img_dim, rgb_mean):
    """Resize and subtract mean."""
    interp_methods = [cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA,
                      cv2.INTER_NEAREST, cv2.INTER_LANCZOS4]
    interp_method = interp_methods[np.random.randint(5)]
    image = cv2.resize(image, (img_dim, img_dim), interpolation=interp_method)
    image = image.astype(np.float32)
    image -= rgb_mean
    return image.transpose(2, 0, 1)  # HWC -> CHW


class preproc(object):
    """Preprocessing pipeline for MOS training.

    Args:
        img_dim (int): Target image dimension (default 640).
        rgb_mean (tuple): RGB mean values for normalization.
    """

    def __init__(self, img_dim, rgb_mean=RGB_MEAN):
        self.img_dim = img_dim
        self.rgb_mean = rgb_mean

    def __call__(self, image, targets):
        assert targets.shape[0] > 0, "No targets found in annotation"

        # Parse targets
        # targets columns: [x1, y1, x2, y2, lm1x, lm1y, ..., lm5x, lm5y, pitch, yaw, roll, class]
        # That's 4 + 10 + 3 + 1 = 18 columns
        boxes = targets[:, :4].copy()
        labels = targets[:, 17].copy()  # class label

        # Landmarks: reshape to (N, 5, 2)
        landm = targets[:, 4:14].copy()
        landmarks = landm.reshape(-1, 5, 2)

        # Pose angles (pitch, yaw, roll)
        poses = targets[:, 14:17].copy()

        image_t, boxes_t, labels_t, landmarks_t, poses_t, pad_image_flag = \
            _crop(image, boxes, labels, landmarks, poses, self.img_dim)

        image_t = _distort(image_t)

        image_t = _pad_to_square(image_t, self.rgb_mean, pad_image_flag)

        image_t, boxes_t, landmarks_t = _mirror(image_t, boxes_t, landmarks_t)

        height, width, _ = image_t.shape

        # Normalize coordinates to [0, 1]
        # bbox is [x1, y1, x2, y2]
        boxes_t[:, 0] /= width   # x1
        boxes_t[:, 1] /= height  # y1
        boxes_t[:, 2] /= width   # x2
        boxes_t[:, 3] /= height  # y2

        landmarks_t[:, :, 0] /= width
        landmarks_t[:, :, 1] /= height

        # Flatten landmarks back to (N, 10)
        landmarks_t = landmarks_t.reshape(-1, 10)

        image_t = _resize_subtract_mean(image_t, self.img_dim, self.rgb_mean)

        w = boxes_t[:, 2] - boxes_t[:, 0]
        h = boxes_t[:, 3] - boxes_t[:, 1]

        # Cria uma máscara mantendo apenas caixas que tenham pelo menos ~1 pixel
        # (0.001 em escala normalizada) e onde x2 > x1 e y2 > y1
        valid_mask = (w > 0.001) & (h > 0.001)

        # Filtra todos os tensores usando a máscara
        boxes_t = boxes_t[valid_mask]
        landmarks_t = landmarks_t[valid_mask]
        poses_t = poses_t[valid_mask]
        labels_t = labels_t[valid_mask]
        # ------------------------------------------------------------------

        # Reassemble targets
        targets_t = np.hstack((boxes_t, landmarks_t, poses_t,
                               labels_t[:, np.newaxis]))

        return image_t, targets_t
