"""
Multi-Task Loss for MOS with Uncertainty Multi-task Loss (UML).

Implements:
  - Face classification loss (softmax cross-entropy)
  - Bounding box regression loss (Smooth L1)
  - Landmark regression loss (Smooth L1)
  - Head pose estimation loss (Cross-entropy + MSE, Hopenet-style, 66 bins)
  - Uncertainty Multi-task Loss (UML) for automatic task weight learning

From the paper (Eq. 7):
  L* = (1/T1²) * Lcls + (1/2σ1²) * Lbox + (1/2σ2²) * Lpts + (1/2σ3²) * Lpose + log(T1·σ1·σ2·σ3)

where T1, σ1, σ2, σ3 are learnable parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.box_utils import log_sum_exp, encode, encode_landm


def match_priors(threshold, truths, priors, variances, labels, landms, poses, loc_t, conf_t, landm_t, pose_t, landm_valid_t, idx):
    """Match each prior box with the ground truth box of the highest jaccard overlap."""
    from utils.box_utils import point_form, intersect, jaccard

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

    # --- MATCHING BBOX E CLASSES ---
    matches = truths[best_truth_idx]          # [num_priors, 4]
    conf = labels[best_truth_idx]              # [num_priors]
    conf[best_truth_overlap < threshold] = 0   # background
    loc = encode(matches, priors, variances)

    # --- MATCHING LANDMARKS ---
    matches_landm = landms[best_truth_idx]     # [num_priors, 10]
    
    # CRIA A MÁSCARA ANTES DO ENCODE (evitando o bug dos números negativos)
    landm_valid_t[idx] = matches_landm[:, 0] > 0
    
    landm = encode_landm(matches_landm, priors, variances)

    # --- MATCHING ANGULOS DE POSE ---
    matches_pose = poses[best_truth_idx]       # [num_priors, 3]

    # --- SALVA TUDO NOS TENSORES DE SAIDA ---
    loc_t[idx] = loc
    conf_t[idx] = conf
    landm_t[idx] = landm
    pose_t[idx] = matches_pose


class MultiBoxLoss(nn.Module):
    """Multi-task loss for MOS with Uncertainty Multi-task Loss (UML).

    Args:
        num_classes (int): Number of classes (2 for face/bg).
        overlap_thresh (float): IoU threshold for anchor matching.
        neg_pos_ratio (int): Ratio of negatives to positives for OHEM.
        use_uml (bool): Whether to use Uncertainty Multi-task Loss.
        num_pose_bins (int): Number of bins for pose discretization (default: 66).
        pose_beta (float): Weight for MSE in pose loss (default: 0.001).
        img_dim (int): Image dimension for dynamic threshold calculation (default: 640).
    """

    def __init__(self, num_classes, overlap_thresh, neg_pos_ratio,
                 use_uml=True, num_pose_bins=66, pose_beta=0.001, img_dim=640):
        super(MultiBoxLoss, self).__init__()
        self.num_classes = num_classes
        self.threshold = overlap_thresh
        self.negpos_ratio = neg_pos_ratio
        self.use_uml = use_uml
        self.num_pose_bins = num_pose_bins
        self.pose_beta = pose_beta
        self.img_dim = img_dim
        self.variance = [0.1, 0.2]

        if self.use_uml:
            # Learnable UML parameters (log-space for numerical stability)
            self.log_T1 = nn.Parameter(torch.zeros(1))      # temperature for classification
            self.log_sigma1 = nn.Parameter(torch.zeros(1))  # noise for bbox
            self.log_sigma2 = nn.Parameter(torch.zeros(1))  # noise for landmarks
            self.log_sigma3 = nn.Parameter(torch.zeros(1))  # noise for pose
        else:
            # Heuristic weights: Lcls : Lbox : Lpts : Lpose = 2 : 1 : 1 : 0.25
            self.w_cls = 2.0
            self.w_box = 1.0
            self.w_ldm = 1.0
            self.w_pose = 0.25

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

        # Filter valid poses (not -999)
        valid = (target_angle > -900) & pos_mask
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        pred_pos = pred[valid]           # [N_pos, 66]
        angles_pos = target_angle[valid] # [N_pos]

        # Discretize angles to bins
        bins = self._angle_to_bin(angles_pos)

        # Cross-entropy loss
        ce_loss = F.cross_entropy(pred_pos, bins, reduction='mean')

        # Expected value from softmax for MSE
        idx_tensor = torch.arange(self.num_pose_bins, device=pred.device, dtype=torch.float32)
        min_angle, max_angle = -99.0, 99.0
        bin_centers = min_angle + (idx_tensor + 0.5) * (max_angle - min_angle) / self.num_pose_bins
        pred_angles = torch.sum(F.softmax(pred_pos, dim=-1) * bin_centers, dim=-1)

        mse_loss = F.mse_loss(pred_angles, angles_pos, reduction='mean')

        return ce_loss + self.pose_beta * mse_loss

    def forward(self, predictions, priors, targets):
        loc_pred, conf_pred, landm_pred, pose_y_pred, pose_p_pred, pose_r_pred = predictions

        batch_size = loc_pred.size(0)
        num_priors = priors.size(0)

        # Output tensors
        loc_t = torch.zeros(batch_size, num_priors, 4, dtype=torch.float32)
        conf_t = torch.zeros(batch_size, num_priors, dtype=torch.long)
        landm_t = torch.zeros(batch_size, num_priors, 10, dtype=torch.float32)
        pose_t = torch.zeros(batch_size, num_priors, 3, dtype=torch.float32)

        # MÁSCARA para guardar quais âncoras têm landmarks reais
        landm_valid_t = torch.zeros(batch_size, num_priors, dtype=torch.bool)

        for idx in range(batch_size):
            gt = targets[idx]
            if gt.shape[0] == 0:
                continue

            truths = gt[:, :4].data     # bbox
            landms = gt[:, 4:14].data   # landmarks
            poses = gt[:, 14:17].data   # pitch, yaw, roll
            labels = gt[:, 17].data     # class

            match_priors(self.threshold, truths, priors.data, self.variance,
                         labels, landms, poses, loc_t, conf_t, landm_t, pose_t, landm_valid_t, idx)

        device = loc_pred.device
        loc_t = loc_t.to(device)
        conf_t = conf_t.to(device)
        landm_t = landm_t.to(device)
        pose_t = pose_t.to(device)
        landm_valid_t = landm_valid_t.to(device)

        # Positive mask
        pos = conf_t > 0  # [batch, num_priors]
        num_pos = pos.long().sum()

        if num_pos == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # ===== Bbox regression loss =====
        pos_idx = pos.unsqueeze(2).expand_as(loc_pred)
        loc_p = loc_pred[pos_idx].view(-1, 4)
        loc_target = loc_t[pos_idx].view(-1, 4)
        loss_box = F.smooth_l1_loss(loc_p, loc_target, reduction='sum')

        # --- ONLINE FEEDBACK SAMPLING: Calculo de L_box_small ---
        priors_expanded = priors.unsqueeze(0).expand(batch_size, num_priors, 4)
        priors_pos = priors_expanded[pos_idx].view(-1, 4)
        
        priors_w = priors_pos[:, 2]
        priors_h = priors_pos[:, 3]
        
        # Limiar de 25 pixels normalizado dinamicamente pelo img_dim configurado
        small_threshold = 25.0 / float(self.img_dim)
        small_mask = (priors_w < small_threshold) & (priors_h < small_threshold)
        
        loss_box_small = 0.0
        if small_mask.sum() > 0:
            loss_box_small = F.smooth_l1_loss(loc_p[small_mask], loc_target[small_mask], reduction='sum').item()

        
        # ===== Landmark regression loss =====
        pos_idx_ldm = pos.unsqueeze(2).expand_as(landm_pred)
        landm_p = landm_pred[pos_idx_ldm].view(-1, 10)
        landm_target = landm_t[pos_idx_ldm].view(-1, 10)

        # Filtra corretamente usando a máscara segura
        valid_mask = landm_valid_t[pos] 

        if valid_mask.sum() > 0:
            loss_landm = F.smooth_l1_loss(
                landm_p[valid_mask], landm_target[valid_mask],
                reduction='sum'
            )
        else:
            loss_landm = torch.tensor(0.0, device=device)

        # ===== Classification loss (with OHEM) =====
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

        # ===== Pose estimation loss =====
        loss_pose_y = self._pose_loss_single(pose_y_pred, pose_t[:, :, 1], pos)
        loss_pose_p = self._pose_loss_single(pose_p_pred, pose_t[:, :, 0], pos)
        loss_pose_r = self._pose_loss_single(pose_r_pred, pose_t[:, :, 2], pos)
        loss_pose = loss_pose_y + loss_pose_p + loss_pose_r

        # ===== Normalize by number of positives =====
        N = max(num_pos.float(), 1.0)
        loss_box = loss_box / N
        loss_landm = loss_landm / N
        loss_cls = loss_cls / N

        # ===== Combine with UML or heuristic weights =====
        if self.use_uml:
            T1 = torch.clamp(torch.exp(self.log_T1), min=1e-4)
            sigma1 = torch.clamp(torch.exp(self.log_sigma1), min=1e-4)
            sigma2 = torch.clamp(torch.exp(self.log_sigma2), min=1e-4)
            sigma3 = torch.clamp(torch.exp(self.log_sigma3), min=1e-4)
        
            total_loss = (
                (1.0 / (T1 ** 2)) * loss_cls +
                (1.0 / (2 * sigma1 ** 2)) * loss_box +
                (1.0 / (2 * sigma2 ** 2)) * loss_landm +
                (1.0 / (2 * sigma3 ** 2)) * loss_pose +
                torch.log(T1 * sigma1 * sigma2 * sigma3)
            )
        else:
            total_loss = (
                self.w_cls * loss_cls +
                self.w_box * loss_box +
                self.w_ldm * loss_landm +
                self.w_pose * loss_pose
            )

        return total_loss, loss_cls.item(), loss_box.item(), loss_landm.item(), loss_pose.item(), loss_box_small
