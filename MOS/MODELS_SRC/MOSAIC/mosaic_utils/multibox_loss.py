"""
Multi-Task Loss for MOS with Facial Expression Recognition (FER) and Uncertainty Multi-task Loss (UML).

Implements:
  - Face classification loss (softmax cross-entropy)
  - Bounding box regression loss (Smooth L1)
  - Landmark regression loss (Smooth L1)
  - Head pose estimation loss (Cross-entropy + MSE, Hopenet-style, 66 bins)
  - Facial Expression Recognition (FER) loss (cross-entropy with masking for mixed datasets)
  - Uncertainty Multi-task Loss (UML) for automatic task weight learning

Inspired by Liu et al., "MOS: A Low Latency and Lightweight Framework for Face
Detection, Landmark Localization, and Head Pose Estimation", BMVC 2021.

Expanded UML Formula to include FER classification:
  L* = (1/T1^2) * Lcls + (1/2σ1^2) * Lbox + (1/2σ2^2) * Lpts + (1/2σ3^2) * Lpose + (1/T2^2) * Lfer + log(T1·σ1·σ2·σ3·T2)

where T1, σ1, σ2, σ3, T2 are learnable parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from MOS_ORIGINAL.utils.box_utils import log_sum_exp, encode, encode_landm

def match_priors(threshold, truths, priors, variances, labels, landms, poses, fers, loc_t, conf_t, landm_t, pose_t, fer_t, landm_valid_t, idx):
    """Match each prior box with the ground truth box of the highest jaccard overlap."""
    from MOS_ORIGINAL.utils.box_utils import point_form, intersect, jaccard

    overlaps = jaccard(truths, point_form(priors))

    # Best prior for each ground truth
    best_prior_overlap, best_prior_idx = overlaps.max(1, keepdim=True)

    # Best ground truth for each prior
    best_truth_overlap, best_truth_idx = overlaps.max(0, keepdim=True)

    best_truth_idx.squeeze_(0)
    best_truth_overlap.squeeze_(0)
    best_prior_idx.squeeze_(1)
    best_prior_overlap.squeeze_(1)

    # Ensure best prior for each GT is matched
    best_truth_overlap.index_fill_(0, best_prior_idx, 2)
    for j in range(best_prior_idx.size(0)):
        best_truth_idx[best_prior_idx[j]] = j

    # --- BBOX AND CLASS MATCHING ---
    matches = truths[best_truth_idx]           # [num_priors, 4]
    conf = labels[best_truth_idx]              # [num_priors]
    conf[best_truth_overlap < threshold] = 0   # background
    loc = encode(matches, priors, variances)

    # --- LANDMARKS MATCHING ---
    matches_landm = landms[best_truth_idx]     # [num_priors, 10]
    
    # Cria a mascara antes do encode para isolar pontos validos
    landm_valid_t[idx] = (matches_landm[:, 0] > 0.0) & (matches_landm[:, 0] < 1.0)
    
    landm = encode_landm(matches_landm, priors, variances)

    # --- POSE ANGLES MATCHING ---
    matches_pose = poses[best_truth_idx]       # [num_priors, 3]

    # --- FER MATCHING ---
    # Preserva o label -1 para ancoras com ground truth sem FER mapeado
    matches_fer = fers[best_truth_idx]         # [num_priors]

    # --- OUTPUT TENSORS ---
    loc_t[idx] = loc
    conf_t[idx] = conf
    landm_t[idx] = landm
    pose_t[idx] = matches_pose
    fer_t[idx] = matches_fer


class MultiBoxLoss(nn.Module):
    """Multi-task loss for MOS with UML, including FER.

    Args:
        num_classes (int): Number of classes (2 for face/bg).
        num_fer_classes (int): Number of FER classes (e.g., 7 for standard emotions).
        overlap_thresh (float): IoU threshold for anchor matching.
        neg_pos_ratio (int): Ratio of negatives to positives for OHEM.
        use_uml (bool): Whether to use Uncertainty Multi-task Loss.
        num_pose_bins (int): Number of bins for pose discretization (default: 66).
        pose_beta (float): Weight for MSE in pose loss (default: 0.001).
        img_dim (int): Image dimension for dynamic threshold calculation (default: 640).
    """

    def __init__(self, num_classes, num_fer_classes, overlap_thresh, neg_pos_ratio,
                 use_uml=False, num_pose_bins=66, pose_beta=0.001, img_dim=640):
        super(MultiBoxLoss, self).__init__()
        self.num_classes = num_classes
        self.num_fer_classes = num_fer_classes
        self.threshold = overlap_thresh
        self.negpos_ratio = neg_pos_ratio
        self.use_uml = use_uml
        self.num_pose_bins = num_pose_bins
        self.pose_beta = pose_beta
        self.img_dim = img_dim
        self.variance = [0.1, 0.2]

        if self.use_uml:
            # Parametros treinaveis do UML (log-space para estabilidade numerica)
            self.log_T1 = nn.Parameter(torch.zeros(1))      # Temperatura para classificacao (face)
            self.log_sigma1 = nn.Parameter(torch.zeros(1))  # Ruido para bbox
            self.log_sigma2 = nn.Parameter(torch.zeros(1))  # Ruido para landmarks
            self.log_sigma3 = nn.Parameter(torch.zeros(1))  # Ruido para pose
            self.log_T2 = nn.Parameter(torch.zeros(1))      # Temperatura para classificacao FER
        else:
            # Pesos heuristicos: Lcls : Lbox : Lpts : Lpose : Lfer = 2 : 1 : 1 : 0.25 : 1
            self.w_cls = 2.0
            self.w_box = 1.0
            self.w_ldm = 1.0
            self.w_pose = 0.025 #era 0.25 , reduzido em 10x
            self.w_fer = 1.0

    def _angle_to_bin(self, angles, min_angle=-99, max_angle=99):
        """Convert continuous angles to discrete bins for classification."""
        angles = angles.clamp(min_angle, max_angle)
        bin_width = (max_angle - min_angle) / self.num_pose_bins
        bins = ((angles - min_angle) / bin_width).long()
        bins = bins.clamp(0, self.num_pose_bins - 1)
        return bins

    def _pose_loss_single(self, pred, target_angle, pos_mask):
        """Compute pose loss for a single angle (yaw/pitch/roll)."""
        if pos_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        # Filtra poses invalidas (marcadas como -999)
        valid = (target_angle > -900) & pos_mask
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        pred_pos = pred[valid]           
        angles_pos = target_angle[valid] 

        bins = self._angle_to_bin(angles_pos)
        ce_loss = F.cross_entropy(pred_pos, bins, reduction='mean')

        # Valor esperado em softmax para MSE
        idx_tensor = torch.arange(self.num_pose_bins, device=pred.device, dtype=torch.float32)
        min_angle, max_angle = -99.0, 99.0
        bin_centers = min_angle + (idx_tensor + 0.5) * (max_angle - min_angle) / self.num_pose_bins
        pred_angles = torch.sum(F.softmax(pred_pos, dim=-1) * bin_centers, dim=-1)

        mse_loss = F.mse_loss(pred_angles, angles_pos, reduction='mean')

        return ce_loss + self.pose_beta * mse_loss

    def forward(self, predictions, priors, targets, indices=None):
        # Desempacota as predicoes incluindo a nova cabeca de FER
        loc_pred, conf_pred, landm_pred, pose_y_pred, pose_p_pred, pose_r_pred, fer_pred = predictions

        batch_size = loc_pred.size(0)
        num_priors = priors.size(0)

        loc_t = torch.zeros(batch_size, num_priors, 4, dtype=torch.float32)
        conf_t = torch.zeros(batch_size, num_priors, dtype=torch.long)
        landm_t = torch.zeros(batch_size, num_priors, 10, dtype=torch.float32)
        pose_t = torch.zeros(batch_size, num_priors, 3, dtype=torch.float32)
        fer_t = torch.full((batch_size, num_priors), -1, dtype=torch.long) # Inicializa com -1 (ignorar)
        landm_valid_t = torch.zeros(batch_size, num_priors, dtype=torch.bool)

        for idx in range(batch_size):
            gt = targets[idx]
            if gt.shape[0] == 0:
                continue

            # ====================================================================
            # NORMALIZAÇÃO ESPACIAL APLICADA
            # Converte de pixels absolutos (0-640) para normalizados (0.0-1.0)
            # ====================================================================
            truths = gt[:, :4].data / self.img_dim
            
            # Normaliza os landmarks apenas onde eles são maiores que zero
            # Isso evita corromper as flags negativas (-1 ou -999)
            landms = gt[:, 4:14].data.clone()
            valid_ldm = landms > 0
            landms[valid_ldm] = landms[valid_ldm] / self.img_dim

            poses = gt[:, 14:17].data   
            
            if (poses <= -900).any():
                img_id = indices[idx].item() if indices is not None else "Desconhecido"
                print(f' Pose inválida no índice do dataset: {img_id} \n Valores da pose: {poses.tolist()}')
        

            labels = gt[:, 17].data     
            fers = gt[:, 18].data       # Extrai a nova coluna do FER

            match_priors(self.threshold, truths, priors.data, self.variance,
                         labels, landms, poses, fers, loc_t, conf_t, landm_t, pose_t, fer_t, landm_valid_t, idx)

        device = loc_pred.device
        loc_t = loc_t.to(device)
        conf_t = conf_t.to(device)
        landm_t = landm_t.to(device)
        pose_t = pose_t.to(device)
        fer_t = fer_t.to(device)
        landm_valid_t = landm_valid_t.to(device)

        pos = conf_t > 0  
        num_pos = pos.long().sum()

        if num_pos == 0:
            return torch.tensor(0.0, device=device, requires_grad=True), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        # ===== BBOX LOSS =====
        pos_idx = pos.unsqueeze(2).expand_as(loc_pred)
        loc_p = loc_pred[pos_idx].view(-1, 4)
        loc_target = loc_t[pos_idx].view(-1, 4)
        loss_box = F.smooth_l1_loss(loc_p, loc_target, reduction='sum')

        # --- ONLINE FEEDBACK SAMPLING: loss_box_small ---
        priors_expanded = priors.unsqueeze(0).expand(batch_size, num_priors, 4)
        priors_pos = priors_expanded[pos_idx].view(-1, 4)
        
        priors_w = priors_pos[:, 2]
        priors_h = priors_pos[:, 3]
        
        small_threshold = 25.0 / float(self.img_dim)
        small_mask = (priors_w < small_threshold) & (priors_h < small_threshold)
        
        loss_box_small = 0.0
        if small_mask.sum() > 0:
            loss_box_small = F.smooth_l1_loss(loc_p[small_mask], loc_target[small_mask], reduction='sum').item()

        # ===== LANDMARK LOSS =====
        pos_idx_ldm = pos.unsqueeze(2).expand_as(landm_pred)
        landm_p = landm_pred[pos_idx_ldm].view(-1, 10)
        landm_target = landm_t[pos_idx_ldm].view(-1, 10)

        valid_mask = landm_valid_t[pos] 

        if valid_mask.sum() > 0:
            loss_landm = F.smooth_l1_loss(landm_p[valid_mask], landm_target[valid_mask], reduction='sum')
        else:
            loss_landm = torch.tensor(0.0, device=device)

        # ===== CLASSIFICATION LOSS (OHEM) =====
        batch_conf = conf_pred.view(-1, self.num_classes)
        loss_c_all = log_sum_exp(batch_conf) - batch_conf.gather(1, conf_t.view(-1, 1))
        loss_c_all = loss_c_all.view(batch_size, -1)
        loss_c_all[pos] = 0

        _, loss_idx = loss_c_all.sort(1, descending=True)
        _, idx_rank = loss_idx.sort(1)

        num_pos_per_img = pos.long().sum(1, keepdim=True)
        num_neg = torch.clamp(self.negpos_ratio * num_pos_per_img, max=num_priors - 1)
        neg = idx_rank < num_neg.expand_as(idx_rank)

        pos_and_neg = (pos | neg).unsqueeze(2).expand_as(conf_pred)
        conf_pred_selected = conf_pred[pos_and_neg].view(-1, self.num_classes)
        conf_target_selected = conf_t[(pos | neg)]
        loss_cls = F.cross_entropy(conf_pred_selected, conf_target_selected, reduction='sum')

        # ===== POSE LOSS =====
        loss_pose_y = self._pose_loss_single(pose_y_pred, pose_t[:, :, 1], pos)
        loss_pose_p = self._pose_loss_single(pose_p_pred, pose_t[:, :, 0], pos)
        loss_pose_r = self._pose_loss_single(pose_r_pred, pose_t[:, :, 2], pos)
        loss_pose = loss_pose_y + loss_pose_p + loss_pose_r

        # ===== FER LOSS (Masked for Mixed Datasets) =====
        # Calcula a loss de FER apenas para faces positivas (pos) ONDE o target fer_t nao seja -1
        valid_fer_mask = pos & (fer_t != -1)
        
        if valid_fer_mask.sum() > 0:
            fer_p = fer_pred[valid_fer_mask]
            fer_target = fer_t[valid_fer_mask]
	    
	    # 1. Calcula a Cross Entropy bruta (sem somar ainda)
            ce_loss = F.cross_entropy(fer_p, fer_target, reduction='none')
            
            # 2. Descobre a probabilidade (pt) que a rede atribuiu à classe correta
            pt = torch.exp(-ce_loss)
            
            # 3. Aplica o fator de modulação da Focal Loss (gamma = 2.0)
            gamma = 2.0
            focal_loss_fer = ((1 - pt) ** gamma) * ce_loss
            
            # 4. Soma a perda penalizada
            loss_fer = focal_loss_fer.sum()
        else:
            loss_fer = torch.tensor(0.0, device=device)

        # ===== NORMALIZATION =====
        N = max(num_pos.float(), 1.0)
        loss_box = loss_box / N
        loss_landm = loss_landm / N
        loss_cls = loss_cls / N
        
        N_fer = max(valid_fer_mask.long().sum().float(), 1.0)
        if loss_fer.item() > 0:
            loss_fer = loss_fer / N_fer

        # ===== UNCERTAINTY MULTI-TASK LOSS(corrected) =====
        if self.use_uml:
            T1 = torch.clamp(torch.exp(self.log_T1), min=1e-4)
            sigma1 = torch.clamp(torch.exp(self.log_sigma1), min=1e-4)
            sigma2 = torch.clamp(torch.exp(self.log_sigma2), min=1e-4)
            sigma3 = torch.clamp(torch.exp(self.log_sigma3), min=1e-4)
            T2 = torch.clamp(torch.exp(self.log_T2), min=1e-4)

            # Inicia a perda e o log apenas com as tarefas obrigatórias (Face Cls e BBox)
            total_loss = (1.0 / (T1 ** 2)) * loss_cls + (1.0 / (2 * sigma1 ** 2)) * loss_box
            log_terms = torch.log(T1) + torch.log(sigma1)

            # Só adiciona Landmark na perda e no log se houver algum válido no batch
            if valid_mask.sum() > 0:
                total_loss += (1.0 / (2 * sigma2 ** 2)) * loss_landm
                log_terms += torch.log(sigma2)

            # Só adiciona Pose se houver predição positiva
            if num_pos > 0:
                total_loss += (1.0 / (2 * sigma3 ** 2)) * loss_pose
                log_terms += torch.log(sigma3)

            if valid_fer_mask.sum() > 0:
                total_loss += (1.0 / (T2 ** 2)) * loss_fer
                log_terms += torch.log(T2)

            total_loss += log_terms
        else:
            total_loss = (
                self.w_cls * loss_cls +
                self.w_box * loss_box +
                self.w_ldm * loss_landm +
                self.w_pose * loss_pose +
                self.w_fer * loss_fer
            )

        return total_loss, loss_cls.item(), loss_box.item(), loss_landm.item(), loss_pose.item(), loss_fer.item(), loss_box_small
