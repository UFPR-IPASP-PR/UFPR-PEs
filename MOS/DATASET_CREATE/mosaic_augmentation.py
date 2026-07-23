"""
Mosaic Augmentation for MOS (Multi-Task Face Detection, Landmark Localization,
Head Pose Estimation, and Facial Expression Recognition).

Inspired by YOLOv4 mosaic augmentation, adapted for multi-task dense annotations.
Implements dynamic resizing with safety margins, random positioning within quadrants,
and safe coordinate translation for bounding boxes and landmarks.
Handles missing labels using flags to support mixed datasets training.

CPU uses OpenCV/NumPy and is ideal for Dataset __getitem__ parallel workers.
GPU uses PyTorch tensors and is ideal for batched processing inside the training loop.
"""

import cv2
import numpy as np
import random
import glob
import os
import torch
import torch.nn.functional as F

class MosaicMOSEngine:
    def __init__(self, bg_pool_dir=None):
        # Carrega a lista de caminhos das imagens de fundo. Expande o '~' para caminhos absolutos.
        if bg_pool_dir:
            bg_pool_dir = os.path.expanduser(bg_pool_dir)
            # Busca jpg, jpeg e png
            self.bg_pool = []
            for ext in ('*.jpg', '*.jpeg', '*.png'):
                self.bg_pool.extend(glob.glob(os.path.join(bg_pool_dir, ext)))
        else:
            self.bg_pool = []

    def get_background_cpu(self, size):
        # Retorna um canvas usando numpy (CPU)
        if self.bg_pool:
            bg = cv2.imread(random.choice(self.bg_pool))
            if bg is not None:
                return cv2.resize(bg, (size, size))
        return np.full((size, size, 3), 114, dtype=np.uint8)

    def get_background_gpu(self, size, device):
        # Retorna um canvas usando tensores (GPU) no formato (C, H, W)
        if self.bg_pool:
            bg = cv2.imread(random.choice(self.bg_pool))
            if bg is not None:
                bg = cv2.resize(bg, (size, size))
                # Converte OpenCV (H, W, C) para PyTorch (C, H, W)
                bg_tensor = torch.from_numpy(bg).permute(2, 0, 1).float().to(device)
                return bg_tensor
        return torch.full((3, size, size), 114, dtype=torch.float32, device=device)

    def apply_mosaic_cpu(self, images, targets, grid_size=(2, 2)):
        # Implementacao focada em OpenCV e NumPy (HWC format)
        canvas_size = 640
        canvas = self.get_background_cpu(canvas_size)
        rows, cols = grid_size
        h_cell = canvas_size // rows
        w_cell = canvas_size // cols

        new_targets = []
        for i, (img, target) in enumerate(zip(images, targets)):
            h_orig, w_orig = img.shape[:2]

            # Escala dinamica com margem de seguranca
            scale = min((w_cell * 0.8) / w_orig, (h_cell * 0.8) / h_orig)
            nw = int(w_orig * scale)
            nh = int(h_orig * scale)
            img_res = cv2.resize(img, (nw, nh))

            # Posicionamento aleatorio seguro na celula
            off_x = (i % cols) * w_cell
            off_y = (i // cols) * h_cell
            dx = random.randint(0, max(0, w_cell - nw))
            dy = random.randint(0, max(0, h_cell - nh))

            canvas[off_y+dy : off_y+dy+nh, off_x+dx : off_x+dx+nw] = img_res

            if target.shape[0] > 0:
                new_t = target.copy()

                # Translacao das bounding boxes
                offset_array = np.array([off_x + dx, off_y + dy, off_x + dx, off_y + dy])
                new_t[:, 0:4] = (new_t[:, 0:4] * scale) + offset_array

                # Translacao segura dos landmarks
                if new_t.shape[1] >= 14:
                    for lm_idx in range(5):
                        x_col = 4 + (lm_idx * 2)
                        y_col = 5 + (lm_idx * 2)

                        valid_mask = new_t[:, x_col] > 0

                        new_t[valid_mask, x_col] = (new_t[valid_mask, x_col] * scale) + (off_x + dx)
                        new_t[valid_mask, y_col] = (new_t[valid_mask, y_col] * scale) + (off_y + dy)

                new_targets.append(new_t)

        if len(new_targets) > 0:
            final_targets = np.vstack(new_targets)
        else:
            final_targets = np.zeros((0, 19))

        return canvas, final_targets


    def apply_mosaic_gpu(self, images, targets, device, grid_size=(2, 2)):
        """
        Implementacao focada em PyTorch tensores.
        Requisito: 'images' deve ser uma lista de tensores no formato (C, H, W) e no device especificado.
        """
        canvas_size = 640
        
        # Agora o canvas puxa dinamicamente a imagem de fundo ou o cinza base
        canvas = self.get_background_gpu(canvas_size, device)
        
        rows, cols = grid_size
        h_cell = canvas_size // rows
        w_cell = canvas_size // cols

        new_targets = []
        for i, (img, target) in enumerate(zip(images, targets)):
            # Formato tensor: Canais(0), Altura(1), Largura(2)
            h_orig, w_orig = img.shape[1], img.shape[2]

            scale = min((w_cell * 0.8) / w_orig, (h_cell * 0.8) / h_orig)
            nw = int(w_orig * scale)
            nh = int(h_orig * scale)
            
            # O PyTorch precisa da dimensao de batch para interpolar (B, C, H, W)
            img_unsqueeze = img.unsqueeze(0) 
            img_res = F.interpolate(img_unsqueeze, size=(nh, nw), mode='bilinear', align_corners=False).squeeze(0)

            off_x = (i % cols) * w_cell
            off_y = (i // cols) * h_cell
            dx = random.randint(0, max(0, w_cell - nw))
            dy = random.randint(0, max(0, h_cell - nh))

            canvas[:, off_y+dy : off_y+dy+nh, off_x+dx : off_x+dx+nw] = img_res

            if target.shape[0] > 0:
                new_t = target.clone()

                offset_tensor = torch.tensor([off_x + dx, off_y + dy, off_x + dx, off_y + dy], device=device)
                new_t[:, 0:4] = (new_t[:, 0:4] * scale) + offset_tensor

                if new_t.shape[1] >= 14:
                    for lm_idx in range(5):
                        x_col = 4 + (lm_idx * 2)
                        y_col = 5 + (lm_idx * 2)

                        valid_mask = new_t[:, x_col] > 0

                        new_t[valid_mask, x_col] = (new_t[valid_mask, x_col] * scale) + (off_x + dx)
                        new_t[valid_mask, y_col] = (new_t[valid_mask, y_col] * scale) + (off_y + dy)

                new_targets.append(new_t)

        if len(new_targets) > 0:
            final_targets = torch.vstack(new_targets)
        else:
            final_targets = torch.zeros((0, 19), device=device)

        return canvas, final_targets
