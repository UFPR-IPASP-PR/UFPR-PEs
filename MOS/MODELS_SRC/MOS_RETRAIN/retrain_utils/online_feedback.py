import numpy as np
import cv2
import random

class OnlineFeedbackManager:
    def __init__(self, dataset_size, threshold=0.35, img_dim=640):
        self.threshold = threshold
        self.img_dim = img_dim
        # Inicia o conjunto S com todas as amostras
        self.hard_pool_indices = list(range(dataset_size))
        self.current_ratio = 1.0

    def update_ratio(self, loss_box_small, loss_box_total):
        # Media movel para suavizar ruidos entre batches
        if loss_box_total > 0:
            ratio = loss_box_small / loss_box_total
            self.current_ratio = 0.9 * self.current_ratio + 0.1 * ratio

    def should_stitch(self):
        # Retorna True se a proporcao estiver abaixo de T
        return self.current_ratio < self.threshold

    def generate_stitched_sample(self, dataset):
        # Escolhe 4 imagens dificeis do conjunto S
        indices = np.random.choice(self.hard_pool_indices, 4, replace=False)
        
        images = []
        targets = []
        
        for idx in indices:
            # Obtem dados crus antes do pre processamento padrao
            img, annot = dataset.get_raw_data(idx)
            images.append(img)
            targets.append(annot)
            
        return self.stitch_images(images, targets)

    def stitch_images(self, images, targets):
        stitched_img = np.zeros((self.img_dim, self.img_dim, 3), dtype=np.uint8)
        stitched_targets = []
        
        half_dim = self.img_dim // 2
        
        offsets = [
            (0, 0),                 # Top-Left
            (half_dim, 0),          # Top-Right
            (0, half_dim),          # Bottom-Left
            (half_dim, half_dim)    # Bottom-Right
        ]
        
        for i, (img, target) in enumerate(zip(images, targets)):
            h, w, _ = img.shape
            scale_x = half_dim / float(w)
            scale_y = half_dim / float(h)
            
            img_resized = cv2.resize(img, (half_dim, half_dim))
            off_x, off_y = offsets[i]
            
            stitched_img[off_y:off_y+half_dim, off_x:off_x+half_dim] = img_resized
            
            if target.shape[0] > 0:
                t = target.copy()
                
                # Escala as bounding boxes de acordo com a proporcao original da imagem
                t[:, 0] = (t[:, 0] * scale_x) + off_x 
                t[:, 1] = (t[:, 1] * scale_y) + off_y 
                t[:, 2] = (t[:, 2] * scale_x) + off_x 
                t[:, 3] = (t[:, 3] * scale_y) + off_y 
                
                # Escala os pontos focais (landmarks)
                if t.shape[1] >= 14:
                    for lm_idx in range(5):
                        t[:, 4 + lm_idx*2] = (t[:, 4 + lm_idx*2] * scale_x) + off_x
                        t[:, 4 + lm_idx*2 + 1] = (t[:, 4 + lm_idx*2 + 1] * scale_y) + off_y
                        
                # Nota: Angulos de pose nao mudam
                stitched_targets.append(t)
                
        if len(stitched_targets) > 0:
            final_targets = np.vstack(stitched_targets)
        else:
            final_targets = np.zeros((0, 18))
            
        return stitched_img, final_targets
