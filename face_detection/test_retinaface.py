import os
import sys
import numpy as np
import cv2
from retinaface.retinaface import RetinaFace


def draw_bbox(img, bbox):
    result_img = img.copy()
    x1, y1, x2, y2 = bbox
    color = (0, 255, 0)  # Green color
    thickness = 2
    cv2.rectangle(result_img, (int(round(x1)), int(round(y1))),
                              (int(round(x2)), int(round(y2))), color, thickness)
    return result_img


def draw_lmks(img, lmks):
    if not (type(lmks[0]) is list or type(lmks[0]) is np.ndarray):
        lmks = [lmks]
    result_img = img.copy()
    for l in range(len(lmks)):
        color = (0, 0, 255)
        if l == 0 or l == 3:
            color = (0, 255, 0)
        cv2.circle(result_img, (int(round(lmks[l][0])), int(round(lmks[l][1]))), 1, color, 2)
    return result_img


# gpu_id = 0  # GPU
gpu_id = -1   # CPU

nms = 0.4

det_path = './retinaface/model/retinaface-R50/R50'
detector = RetinaFace(det_path, 0, gpu_id, 'net3', nms=nms)

img_path = 'sample_face.png'
face_img = cv2.imread(img_path)

thresh = 0.5
scales = [0.5]
bbox, points = detector.detect(face_img, thresh, scales, do_flip=False)
print('bbox:', bbox)
print('points:', points)

if bbox.shape[0] == 0:
    print(f'No face detected in image')
    sys.exit(0)

for bbox_idx in range(bbox.shape[0]):
    bbox_ = bbox[bbox_idx, 0:4]
    points_ = points[bbox_idx, :].reshape((5, 2))
    conf_ = bbox[bbox_idx, 4]

    face_img_bbox = draw_bbox(face_img, bbox_)
    face_img_bbox = draw_lmks(face_img_bbox, points_)

    img_path_drawn = f'{os.path.splitext(img_path)[0]}_bbox_lmk.png'
    print(f'Saving image with bbox and landmarks: \'{img_path_drawn}\'')
    cv2.imwrite(img_path_drawn, face_img_bbox)
