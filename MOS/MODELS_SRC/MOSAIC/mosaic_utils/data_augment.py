"""
Data Augmentation for MOS + FER Pipeline.
Handles Bounding Boxes, 5 Landmarks, 3D Head Pose, and FER classes.
"""

import cv2
import numpy as np
import random

def matrix_iou(a, b):
    """Calcula a Intersecao sobre Uniao (IoU) para o Crop."""
    lt = np.maximum(a[:, :2], b[:2])
    rb = np.minimum(a[:, 2:], b[2:])
    area_i = np.prod(rb - lt, axis=1) * (lt < rb).all(axis=1)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[2:] - b[:2])
    return area_i / (area_a + area_b - area_i)

def _distort(image):
    """Distorcao basica de cor (Brilho, Contraste, Saturacao) para robustez."""
    def _convert(image, alpha=1, beta=0):
        tmp = image.astype(float) * alpha + beta
        tmp[tmp < 0] = 0
        tmp[tmp > 255] = 255
        image[:] = tmp
    
    image = image.copy()
    if random.randrange(2):
        _convert(image, beta=random.uniform(-32, 32))
    if random.randrange(2):
        _convert(image, alpha=random.uniform(0.5, 1.5))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if random.randrange(2):
        tmp = image[:, :, 1].astype(float) * random.uniform(0.5, 1.5)
        tmp[tmp < 0] = 0
        tmp[tmp > 255] = 255
        image[:, :, 1] = tmp
    if random.randrange(2):
        tmp = image[:, :, 2].astype(float) * random.uniform(0.5, 1.5)
        tmp[tmp < 0] = 0
        tmp[tmp > 255] = 255
        image[:, :, 2] = tmp
    image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)
    return image

def _crop(image, boxes, labels, landm, poses, fers, img_dim):
    """
    SABOTADOR B NEUTRALIZADO:
    Recorte aleatorio desativado para treinamento com Mosaicos Offline.
    Retorna os dados originais instantaneamente, salvando processamento de CPU.
    """
    pad_image_flag = True

    # O loop de 'for _ in range(250):' foi removido para eliminar o gargalo.
    
    return image, boxes, labels, landm, poses, fers, pad_image_flag

def _mirror(image, boxes, landms, poses):
    """Espelhamento horizontal com correcao de landmarks e ângulos de pose."""
    _, width, _ = image.shape
    if random.randrange(2):
        image = image[:, ::-1]
        boxes = boxes.copy()
        boxes[:, 0::2] = width - boxes[:, 2::-2]

        # Correcao dos Landmarks (Troca lado esquerdo pelo direito)
        landms = landms.copy()
        landms = landms.reshape([-1, 5, 2])
        landms[:, :, 0] = width - landms[:, :, 0]
        
        # Troca olho esquerdo (0) com direito (1)
        tmp = landms[:, 1, :].copy()
        landms[:, 1, :] = landms[:, 0, :]
        landms[:, 0, :] = tmp
        
        # Troca canto da boca esquerdo (3) com direito (4)
        tmp = landms[:, 4, :].copy()
        landms[:, 4, :] = landms[:, 3, :]
        landms[:, 3, :] = tmp
        landms = landms.reshape([-1, 10])
        
        # Correcao da Pose (Inverte Yaw e Roll)
        poses = poses.copy()
        valid_poses = poses[:, 0] > -900 # Ignora anotações de padding
        poses[valid_poses, 1] = -poses[valid_poses, 1] # Yaw
        poses[valid_poses, 2] = -poses[valid_poses, 2] # Roll

    return image, boxes, landms, poses

def _pad_to_square(image, rgb_mean, pad_image_flag):
    """Adiciona bordas para deixar a imagem quadrada."""
    if not pad_image_flag:
        return image
    height, width, _ = image.shape
    long_side = max(width, height)
    image_t = np.empty((long_side, long_side, 3), dtype=image.dtype)
    image_t[:, :] = rgb_mean
    image_t[0:0 + height, 0:0 + width] = image
    return image_t

def _resize_subtract_mean(image, insize, rgb_mean):
    """Redimensiona e subtrai a media RGB para normalizacao."""
    interp_methods = [cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_NEAREST, cv2.INTER_LANCZOS4]
    interp_method = interp_methods[random.randrange(5)]
    image = cv2.resize(image, (insize, insize), interpolation=interp_method)
    image = image.astype(np.float32)
    image -= rgb_mean
    return image.transpose(2, 0, 1)

class preproc(object):
    """
    Pipeline principal de pre-processamento chamado pelo DataLoader.
    """
    def __init__(self, img_dim, rgb_means):
        self.img_dim = img_dim
        self.rgb_means = rgb_means

    def __call__(self, image, targets):
        # Quebra o target tensor em suas colunas constituintes
        boxes = targets[:, 0:4].copy()
        landm = targets[:, 4:14].copy()
        poses = targets[:, 14:17].copy()
        labels = targets[:, 17].copy() # Confianca da classe face
        fers = targets[:, 18].copy()

        # 1. Distorcao de cor
        image_t = _distort(image)

        # 2. Crop (Agora funciona como um passthrough imediato)
        image_t, boxes_t, labels_t, landm_t, poses_t, fers_t, pad_image_flag = _crop(
            image_t, boxes, labels, landm, poses, fers, self.img_dim)

        # 3. Espelhamento (Flip Horizontal)
        image_t, boxes_t, landm_t, poses_t = _mirror(image_t, boxes_t, landm_t, poses_t)

        # 4. Padding e Resize
        image_t = _pad_to_square(image_t, self.rgb_means, pad_image_flag)
        image_t = _resize_subtract_mean(image_t, self.img_dim, self.rgb_means)

        # 5. Reconstroi o tensor de 19 colunas
        targets_t = np.hstack((
            boxes_t, 
            landm_t, 
            poses_t, 
            labels_t[:, np.newaxis], 
            fers_t[:, np.newaxis]
        ))

        return image_t, targets_t
