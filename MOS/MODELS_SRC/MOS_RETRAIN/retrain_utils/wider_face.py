"""
WIDER FACE dataset loader for MOS training.

Annotation format (from the MOS-released label.txt):
  # relative/path/to/image.jpg
  x y w h lm1x lm1y 0 lm2x lm2y 0 lm3x lm3y 0 lm4x lm4y 0 lm5x lm5y 0 conf pitch yaw roll
  ...
  # next_image.jpg
  ...

Each face has 23 values:
  [0:4]   -> bbox (x, y, w, h)
  [4:19]  -> 5 landmarks (x, y, visibility_flag) x 5
  [19]    -> landmark confidence
  [20:23] -> pose angles (pitch, yaw, roll)
"""

import os
import os.path
import numpy as np
import cv2
import torch
import torch.utils.data as data


class WiderFaceDetection(data.Dataset):
    """WIDER FACE Detection Dataset with pose annotations.

    Args:
        txt_path (str): Path to label.txt annotation file.
        img_dir (str): Root directory of images (e.g., ./data/widerface/train/images/).
        preproc (callable, optional): Data augmentation/preprocessing transform.
    """

    def __init__(self, txt_path, img_dir, preproc=None):
        self.preproc = preproc
        self.img_dir = img_dir
        self.imgs_path = []
        self.words = []
        self._parse_annotations(txt_path)

    def _parse_annotations(self, txt_path):
        with open(txt_path, 'r') as f:
            lines = f.readlines()

        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            if line.startswith('#'):
                # Image path line
                img_path = line[2:]  # Remove "# "
                self.imgs_path.append(img_path)
                idx += 1
                faces = []
                while idx < len(lines) and not lines[idx].strip().startswith('#'):
                    line = lines[idx].strip()
                    if len(line) == 0:
                        idx += 1
                        continue
                    face = [float(x) for x in line.split()]
                    faces.append(face)
                    idx += 1
                self.words.append(faces)
            else:
                idx += 1

    def __len__(self):
        return len(self.imgs_path)

    def __getitem__(self, index):
        # Aplica o stitching se o gerenciador determinar
        if hasattr(self, 'feedback_manager') and self.feedback_manager.should_stitch():
            img, annotations = self.feedback_manager.generate_stitched_sample(self)
            # Aplica o augmentation padrao por cima do mosaico
            if self.preproc is not None:
                img, annotations = self.preproc(img, annotations)
            return torch.from_numpy(img), annotations, -1        

        img = cv2.imread(os.path.join(self.img_dir, self.imgs_path[index]))
        
        if img is None:
            raise ValueError(f"Failed to load image: {self.imgs_path[index]}")

        height, width, _ = img.shape

        labels = self.words[index]
        annotations = np.zeros((0, 18))  # bbox(4) + landmarks(10) + pose(3) + class(1)

        if len(labels) == 0:
            if self.preproc is not None:
                img, annotations = self.preproc(img, annotations)
            return torch.from_numpy(img), annotations

        for face in labels:
            annotation = np.zeros((1, 18))

            # Bounding box: convert (x, y, w, h) -> (x1, y1, x2, y2)
            annotation[0, 0] = face[0]                   # x1
            annotation[0, 1] = face[1]                   # y1
            annotation[0, 2] = face[0] + face[2]         # x2 = x + w
            annotation[0, 3] = face[1] + face[3]         # y2 = y + h

            # Landmarks: extract x, y pairs (skip the visibility flag at every 3rd position)
            if len(face) >= 19:
                for i in range(5):
                    annotation[0, 4 + i * 2]     = face[4 + i * 3]      # lm_x
                    annotation[0, 4 + i * 2 + 1] = face[4 + i * 3 + 1]  # lm_y

            # Pose angles (pitch, yaw, roll) — in degrees
            if len(face) >= 23:
                annotation[0, 14] = face[20]  # pitch
                annotation[0, 15] = face[21]  # yaw
                annotation[0, 16] = face[22]  # roll
            else:
                # If no pose label, mark with special value
                annotation[0, 14] = -999
                annotation[0, 15] = -999
                annotation[0, 16] = -999

            # Class label (face = 1)
            annotation[0, 17] = 1.0

            annotations = np.append(annotations, annotation, axis=0)

        if self.preproc is not None:
            img, annotations = self.preproc(img, annotations)

        return torch.from_numpy(img), annotations, index

    def get_raw_data(self, index):
        # Obtem a imagem crua sem aplicar preproc
        img = cv2.imread(os.path.join(self.img_dir, self.imgs_path[index]))
        labels = self.words[index]

        annotations = np.zeros((0, 18))

        for face in labels:
            annotation = np.zeros((1, 18))
            annotation[0, 0] = face[0]
            annotation[0, 1] = face[1]
            annotation[0, 2] = face[0] + face[2]
            annotation[0, 3] = face[1] + face[3]

            if len(face) >= 19:
                for i in range(5):
                    annotation[0, 4 + i * 2] = face[4 + i * 3]
                    annotation[0, 4 + i * 2 + 1] = face[4 + i * 3 + 1]

            if len(face) >= 23:
                annotation[0, 14:17] = face[20:23]
            else:
                annotation[0, 14:17] = -999

            annotation[0, 17] = 1.0
            annotations = np.append(annotations, annotation, axis=0)

        return img, annotations



def detection_collate(batch):
    """Custom collate function for dealing with batches of images
    with varying number of face annotations.

    Returns:
        tuple: (images_tensor, list_of_annotation_tensors)
    """
    targets = []
    imgs = []
    indices = []
    for sample in batch:
        img, annot, idx = sample
        imgs.append(img)
        targets.append(torch.from_numpy(annot).float() if isinstance(annot, np.ndarray) else annot.float())
        indices.append(idx)
    return torch.stack(imgs, 0), targets, indices
