"""
Mosaic Feedback Manager for Online Feedback Sampling (OFS).

This module monitors the loss of small faces during training. When the network
starts ignoring them (ratio drops below a threshold), it triggers the creation
of a special batch of mosaic images to force the network to learn difficult samples.
"""

import numpy as np
import torch

class MosaicFeedbackManager:
    def __init__(self, threshold=0.35, mosaic_engine=None):
        self.threshold = threshold
        self.mosaic_engine = mosaic_engine
        self.current_ratio = 1.0

    def update_ratio(self, loss_box_small, loss_box_total, batch_size=32):
        # Media movel para suavizar ruidos entre batches
        if loss_box_total > 0:
            # Transforma a soma da loss de caixas pequenas em media
            loss_small_mean = loss_box_small / batch_size
            ratio = loss_small_mean / loss_box_total
            self.current_ratio = 0.9 * self.current_ratio + 0.1 * ratio
    
    def should_trigger(self):
        # Retorna True se a proporcao cair abaixo do limite estabelecido
        return self.current_ratio < self.threshold

    def generate_mosaic_batch(self, dataset, preproc_fn, device, batch_size=2):
        """Gera um mini-lote contendo exclusivamente Mosaicos para reforco."""
        mosaics = []
        mosaic_targets = []
        
        for _ in range(batch_size):
            # Seleciona 4 indices aleatorios para compor 1 imagem de mosaico
            inds = np.random.choice(len(dataset), 4, replace=False)
            imgs, tgts = [], []
            
            for idx in inds:
                img, tgt = dataset.get_raw_data(idx)
                imgs.append(img)
                tgts.append(tgt)
                
            # Aplica o mosaico espacial na CPU
            canvas, final_tgt = self.mosaic_engine.apply_mosaic_cpu(imgs, tgts)
            
            # Passa pelo pipeline de normalizacao (RGB mean, resize) e converte pra tensor
            if preproc_fn is not None:
                canvas, final_tgt = preproc_fn(canvas, final_tgt)
                
            mosaics.append(torch.from_numpy(canvas))
            mosaic_targets.append(torch.from_numpy(final_tgt).float())

        return torch.stack(mosaics, 0).to(device), [t.to(device) for t in mosaic_targets]
