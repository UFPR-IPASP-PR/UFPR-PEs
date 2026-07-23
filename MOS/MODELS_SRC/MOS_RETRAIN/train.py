"""
Training Script for Original MOS: Face Detection, Landmarks, and Pose.
"""

import os
import sys
import yaml
import argparse
import time
import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.utils.data as data

# Carrega configurações do YAML
with open('config.yaml', 'r') as f:
    config_inicial = yaml.safe_load(f)

models_src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
mos_original_path = os.path.join(models_src_path, 'MOS_ORIGINAL')
for path in [models_src_path, mos_original_path]:
    if path not in sys.path:
        sys.path.insert(0, path) 
        
from MOS_ORIGINAL.config.config import cfg_mos_m, cfg_mos_s
from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
from MOS_ORIGINAL.models.MOS import MOS

from retrain_utils.data_augment import preproc
from retrain_utils.multibox_loss import MultiBoxLoss
from retrain_utils.wider_face import WiderFaceDetection, detection_collate
from retrain_utils.online_feedback import OnlineFeedbackManager

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
cudnn.benchmark = True

def parse_args():
    parser = argparse.ArgumentParser(description='Treinamento MOS Original (Sem FER)')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path para o arquivo yaml de configuracao')
    return parser.parse_args()

def train():
    args_cli = parse_args()
    
    with open(args_cli.config, 'r') as file:
        config = yaml.safe_load(file)
        
    paths = config['paths']
    training = config['training']

    if not os.path.exists(paths['save_folder']):
        os.makedirs(paths['save_folder'])

    cfg = cfg_mos_m if training['network'] == 'cfg_mos_m' else cfg_mos_s
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{device}] Iniciando treinamento com {training['network']}...")

    rgb_means = (104, 117, 123)
    
    # Resolve o caminho do dataset expandindo o '~' do seu config.yaml
    dataset_root = os.path.abspath(os.path.expanduser(paths['training_dataset']))
    
    # Mapeia dinamicamente os caminhos esperados pelo WiderFaceDetection
    wider_label_path = os.path.join(dataset_root, 'label.txt')
    wider_img_dir = os.path.join(dataset_root, 'images')

    print(f"[INFO] Carregando anotações de: {wider_label_path}")
    print(f"[INFO] Carregando imagens de: {wider_img_dir}")

    dataset_primario = WiderFaceDetection(
        txt_path=wider_label_path,
        img_dir=wider_img_dir,
        preproc=preproc(cfg['image_size'], rgb_means)
    )

    # Inicializa o Online Feedback Sampling do MOS original
    feedback_manager = OnlineFeedbackManager(
        dataset_size=len(dataset_primario), 
        threshold=0.35, 
        img_dim=cfg['image_size']
    )
    dataset_primario.feedback_manager = feedback_manager

    dataloader = data.DataLoader(
        dataset_primario, training['batch_size'], shuffle=True, 
        num_workers=training['num_workers'], collate_fn=detection_collate, 
        drop_last=True, pin_memory=True
    )

    net = MOS(cfg=cfg, phase='train')
    net = net.to(device)
   
    if 'resume' in paths and paths['resume']:
        caminho_real = os.path.expanduser(paths['resume'])
        print(f"Carregando pesos base de: {caminho_real}")
        checkpoint = torch.load(caminho_real, map_location=device)

        if 'model_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            net.load_state_dict(checkpoint, strict=False)
        print("Pesos herdados com sucesso.")

    # Inicializa a MultiBoxLoss focada nos parâmetros do paper
    criterion = MultiBoxLoss(
        num_classes=2, overlap_thresh=0.35, neg_pos_ratio=7,
        use_uml=True, img_dim=cfg['image_size']
    )
    criterion = criterion.to(device)
    

    params_to_optimize = [p for p in net.parameters() if p.requires_grad] + list(criterion.parameters())

    optimizer = optim.SGD(params_to_optimize, lr=training['lr'], momentum=training['momentum'], weight_decay=training['weight_decay'])
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80], gamma=0.1)

    priorbox = PriorBox(cfg, image_size=(cfg['image_size'], cfg['image_size']))
    with torch.no_grad():
        priors = priorbox.forward().to(device)

    for epoch in range(training['epochs']):
        net.train() 
        t_epoch_start = time.time()
        epoch_loss = 0.0
        epoch_cls, epoch_box, epoch_ldm, epoch_pose = 0, 0, 0, 0
        batch_count = 0
        
        current_lr = scheduler.get_last_lr()[0]
        
        for iteration, (images, targets, indices) in enumerate(dataloader):
            images = images.to(device)
            targets = [t.to(device) for t in targets]

            out = net(images)
            optimizer.zero_grad()
            
            # O multibox_loss.py nativo espera 3 tensores e retorna 6 variáveis
            loss, l_cls, l_box, l_ldm, l_pose, l_box_small = criterion(out, priors, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            
            # Atualiza o gerencimento de ratio do feedback online com métricas normais
            if l_box > 0:
                feedback_manager.update_ratio(l_box_small, l_box)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_cls += l_cls
            epoch_box += l_box
            epoch_ldm += l_ldm
            epoch_pose += l_pose
            batch_count += 1

            if iteration % 50 == 0:
                print(f"Epoch [{epoch+1}/{training['epochs']}] | Batch [{iteration}/{len(dataloader)}] | "
                      f"LR: {current_lr:.6f} | Loss: {loss.item():.4f} | OFS Ratio: {feedback_manager.current_ratio:.3f}")

        scheduler.step()

        t_epoch = time.time() - t_epoch_start
        avg_loss = epoch_loss / max(batch_count, 1)
        
        avg_cls = epoch_cls / batch_count
        avg_box = epoch_box / batch_count
        avg_ldm = epoch_ldm / batch_count
        avg_pose = epoch_pose / batch_count

        print(f"\n--- Epoch {epoch+1}/{training['epochs']} Treino Concluído em {t_epoch:.1f}s ---")
        print(f"    Train Avg Loss: {avg_loss:.4f} | Cls: {avg_cls:.4f} | Box: {avg_box:.4f} | Ldm: {avg_ldm:.4f} | Pose: {avg_pose:.4f}\n")
        
        torch.cuda.empty_cache()

        torch.save(net.state_dict(), os.path.join(paths['save_folder'], f"MOS_{cfg['name']}_latest.pth"))

        if (epoch + 1) % training.get('save_interval', 10) == 0:
            save_path = os.path.join(paths['save_folder'], f"MOS_{cfg['name']}_epoch_{epoch+1}.pth")
            save_dict = {
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_loss
            }
            torch.save(save_dict, save_path)
            print(f"Checkpoint completo salvo: {save_path}\n")

if __name__ == '__main__':
    train()
