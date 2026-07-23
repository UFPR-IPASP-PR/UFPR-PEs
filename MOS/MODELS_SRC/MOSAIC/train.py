"""
Hybrid Training Script for MOS: Face Detection, Landmarks, Pose, and FER.
"""

import os
import sys
import yaml
import argparse
import random
import time
import numpy as np

import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
import torch.utils.data as data

# Carrega configurações do YAML
with open('config.yaml', 'r') as f:
    config_inicial = yaml.safe_load(f)

models_src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if models_src_path not in sys.path:
    sys.path.append(models_src_path)

from MOS_ORIGINAL.config.config import cfg_mos_m, cfg_mos_s
from MOS_ORIGINAL.utils.functions.prior_box import PriorBox

from mosaic_utils.data_loader import DynamicHybridDataset, OfflineMosaicDataset, OFSHardDataset, dynamic_collate, filter_valid_faces
from mosaic_utils.data_augment import preproc
from mosaic_utils.multibox_loss import MultiBoxLoss
from mosaic_utils.mosaic_augmentation import MosaicMOSEngine
from mosaic_utils.MOS import MOS
from mosaic_utils.online_feedback import MosaicFeedbackManager

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128" #memoria tava fragmentada
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
cudnn.benchmark = True

def parse_args():
    parser = argparse.ArgumentParser(description='Treinamento Híbrido MOS + FER')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path para o arquivo yaml de configuracao')
    return parser.parse_args()

def prepare_mosaic_batch(dataset, mosaic_engine, batch_size, min_face_size, rgb_means=(104, 117, 123)):
    batch_images = []
    batch_targets = []
    for _ in range(batch_size):
        num_images = random.randint(1, 9)
        indices = np.random.choice(len(dataset), num_images, replace=False)
        img_list, tgt_list = [], []
        for idx in indices:
            img, tgt = dataset.get_raw_data(idx)
            img_list.append(img)
            tgt_list.append(tgt)
            
        cols = int(np.ceil(np.sqrt(num_images)))
        rows = int(np.ceil(num_images / cols))
        canvas, final_targets = mosaic_engine.apply_mosaic_cpu(img_list, tgt_list, grid_size=(rows, cols))
        final_targets = filter_valid_faces(final_targets, min_face_size=min_face_size)
        
        canvas = canvas.astype(np.float32)
        canvas -= rgb_means
        canvas = canvas.transpose(2, 0, 1)
        batch_images.append(torch.from_numpy(canvas))
        batch_targets.append(torch.from_numpy(final_targets).float())
    return torch.stack(batch_images, 0), batch_targets

def train():
    args_cli = parse_args()
    
    with open(args_cli.config, 'r') as file:
        config = yaml.safe_load(file)
        
    paths = config['paths']
    training = config['training']
    ofs = config['ofs']

    if not os.path.exists(paths['save_folder']):
        os.makedirs(paths['save_folder'])

    cfg = cfg_mos_m if training['network'] == 'cfg_mos_m' else cfg_mos_s
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{device}] Iniciando treinamento com {training['network']}...")
    print(f"[INFO] OFS Desativado Manualmente: {ofs['disable_ofs']}")

    rgb_means = (104, 117, 123)
    
    val_dataloader = None
    if paths.get('offline_mosaic_dir'):
        print(f"[INFO] Carregando dataset primário OFFLINE a partir de: {paths['offline_mosaic_dir']}")
        dataset_primario = OfflineMosaicDataset(
            paths['offline_mosaic_dir'],
            preproc=preproc(cfg['image_size'], rgb_means)
        )
        
        # Mapeamento automático do diretório de validação espelhado
        val_dir = paths['offline_mosaic_dir'].replace('/train', '/validation')
        try:
            dataset_val = OfflineMosaicDataset(
                val_dir,
                preproc=preproc(cfg['image_size'], rgb_means)
            )
            val_dataloader = data.DataLoader(
                dataset_val, training['batch_size'], shuffle=False, 
                num_workers=training['num_workers'], collate_fn=dynamic_collate, 
                drop_last=False, pin_memory=False
            )
            print(f"[INFO] Dataset de VALIDAÇÃO carregado a partir de: {val_dir}")
        except Exception:
            print("[AVISO] Não foi possível carregar a pasta de validação automática. O treino seguirá sem validação por época!")
    else:
        print("[INFO] Carregando dataset primário DINÂMICO (WIDER+FER originais)...")
        dataset_primario = DynamicHybridDataset(
            paths['wider_label'], paths['wider_img_dir'], paths['fer_dir'], 
            preproc=preproc(cfg['image_size'], rgb_means)
        )
    
    dataloader = data.DataLoader(
        dataset_primario, training['batch_size'], shuffle=True, 
        num_workers=training['num_workers'], collate_fn=dynamic_collate, 
        drop_last=True, pin_memory=True
    )

    dataset_ofs = None
    if paths.get('ofs_txt_list') and not ofs['disable_ofs']:
        dataset_ofs = OFSHardDataset(
            txt_path=paths['ofs_txt_list'],
            img_dir=paths['wider_img_dir'],
            min_size=ofs['ofs_min_size'],
            max_size=ofs['ofs_max_size'],
            preproc=None
        )

    net = MOS(cfg=cfg, phase='train')
    net = net.to(device)
   
    if paths.get('resume_path'):
        caminho_real = os.path.expanduser(paths['resume_path'])
        
        print(f"Carregando pesos base de: {caminho_real}")
        checkpoint = torch.load(caminho_real, map_location=device)

        if 'model_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            net.load_state_dict(checkpoint, strict=False)
        print("A rede herdou os pesos base.")

    criterion = MultiBoxLoss(
        num_classes=2, num_fer_classes=7, overlap_thresh=0.35, neg_pos_ratio=7,
        use_uml=True, img_dim=cfg['image_size']
    )
    criterion = criterion.to(device)
    
    # Inicializa os módulos base que sempre são congelados
    frozen_modules = ["Backbone", "FPN"]

    for name, param in net.named_parameters():
        # Sempre congela o backbone e a FPN
        if 'body' in name or 'fpn' in name:
            param.requires_grad = False
            
        # Congela as cabeças da Detecção Facial de forma condicional
        if training.get('freeze_detect', False):
            if 'ClassHead' in name or 'BboxHead' in name or 'stitch_classhead' in name or 'stitch_BboxHead' in name:
                param.requires_grad = False
                if "Detecção Facial" not in frozen_modules:
                    frozen_modules.append("Detecção Facial")

        # Verifica flags adicionais de congelamento via config.yaml
        if training.get('freeze_ldm', False) and 'LandmarkHead' in name:
            param.requires_grad = False
            if "Landmarks" not in frozen_modules: 
                frozen_modules.append("Landmarks")
            
        if training.get('freeze_pose', False) and 'PoseHead' in name:
            param.requires_grad = False
            if "Pose" not in frozen_modules: 
                frozen_modules.append("Pose")
            
        if training.get('freeze_fer', False) and ('FerHead' in name or 'FERHead' in name):
            param.requires_grad = False
            if "FER" not in frozen_modules: 
                frozen_modules.append("FER")

    print(f"Módulos congelados: {', '.join(frozen_modules)}")

    params_to_optimize = [p for p in net.parameters() if p.requires_grad] + list(criterion.parameters())

    optimizer = optim.SGD(params_to_optimize, lr=training['lr'], momentum=training['momentum'], weight_decay=training['weight_decay'])
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 80], gamma=0.1)

    priorbox = PriorBox(cfg, image_size=(cfg['image_size'], cfg['image_size']))
    with torch.no_grad():
        priors = priorbox.forward().to(device)

    mosaic_engine = MosaicMOSEngine(bg_pool_dir=paths.get('bg_pool'))
    feedback_manager = MosaicFeedbackManager(threshold=0.35, mosaic_engine=mosaic_engine)

    # Inicialização do Early Stopping
    best_val_loss = float('inf')
    epochs_no_improve = 0
    patience = training.get('patience', 10)

    for epoch in range(training['epochs']):
        net.train() 
        t_epoch_start = time.time()
        epoch_loss = 0.0
        epoch_cls, epoch_box, epoch_ldm, epoch_pose, epoch_fer = 0, 0, 0, 0, 0
        batch_count = 0
        
        current_lr = scheduler.get_last_lr()[0]
        
        for iteration, (images, raw_targets, indices) in enumerate(dataloader):
            if training.get('use_mosaic', False) and not paths.get('offline_mosaic_dir'):
                images, targets = prepare_mosaic_batch(dataset_primario, mosaic_engine, training['batch_size'], training.get('min_face_size', 10), rgb_means)
                images = images.to(device)
                targets = [t.to(device) for t in targets]
                indices = None  
            else:
                images = images.to(device)
                targets = []
                
                # Filtragem nativa no PyTorch (GPU acelerada)
                min_face_size = training.get('min_face_size', 0)
                for tgt in raw_targets:
                    tgt = tgt.to(device)
                    if tgt.shape[0] > 0 and min_face_size > 0:
                        ws = tgt[:, 2] - tgt[:, 0]
                        hs = tgt[:, 3] - tgt[:, 1]
                        valid_mask = (ws >= min_face_size) & (hs >= min_face_size)
                        tgt = tgt[valid_mask]
                    targets.append(tgt)

            out = net(images)
            optimizer.zero_grad()
            
            loss, l_cls, l_box, l_ldm, l_pose, l_fer, l_box_small = criterion(out, priors, targets, indices)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            
            if not ofs['disable_ofs']:
                val_small_mean = l_box_small / training['batch_size']
                feedback_manager.update_ratio(val_small_mean, l_box)
                
                if feedback_manager.should_trigger():
                    alvo_ofs = dataset_ofs if dataset_ofs is not None else dataset_primario
                    
                    mos_images, mos_targets = feedback_manager.generate_mosaic_batch(
                        alvo_ofs, preproc(cfg['image_size'], rgb_means), device, batch_size=4
                    )
                    
                    mos_out = net(mos_images)
                    mos_loss, _, _, _, _, _, _ = criterion(mos_out, priors, mos_targets, indices=None)
                    mos_loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_cls += l_cls
            epoch_box += l_box
            epoch_ldm += l_ldm
            epoch_pose += l_pose
            epoch_fer += l_fer
            batch_count += 1

            if iteration % 50 == 0:
                ofs_str = f"{feedback_manager.current_ratio:.3f}" if not ofs['disable_ofs'] else "DESATIVADO"
                print(f"Epoch [{epoch+1}/{training['epochs']}] | Batch [{iteration}/{len(dataloader)}] | "
                      f"LR: {current_lr:.6f} | Loss: {loss.item():.4f} | OFS Ratio: {ofs_str}")

        scheduler.step()

        t_epoch = time.time() - t_epoch_start
        avg_loss = epoch_loss / max(batch_count, 1)
        
        avg_cls = (epoch_cls / batch_count).item() if torch.is_tensor(epoch_cls) else (epoch_cls / batch_count)
        avg_box = (epoch_box / batch_count).item() if torch.is_tensor(epoch_box) else (epoch_box / batch_count)
        avg_ldm = (epoch_ldm / batch_count).item() if torch.is_tensor(epoch_ldm) else (epoch_ldm / batch_count)
        avg_pose = (epoch_pose / batch_count).item() if torch.is_tensor(epoch_pose) else (epoch_pose / batch_count)
        avg_fer = (epoch_fer / batch_count).item() if torch.is_tensor(epoch_fer) else (epoch_fer / batch_count)

        print(f"\n--- Epoch {epoch+1}/{training['epochs']} Treino Concluído em {t_epoch:.1f}s ---")
        print(f"    Train Avg Loss: {avg_loss:.4f} | Cls: {avg_cls:.4f} | Box: {avg_box:.4f} | Ldm: {avg_ldm:.4f} | Pose: {avg_pose:.4f} | FER: {avg_fer:.4f}")
        
        # --- ETAPA DE VALIDAÇÃO ---
        if val_dataloader is not None:
            net.eval()
            val_loss = 0.0
            val_batch_count = 0
            print(f"[VALIDAÇÃO] Avaliando época {epoch+1} com o conjunto de validação...")
            
            with torch.no_grad():
                for val_iteration, (val_images, val_raw_targets, val_indices) in enumerate(val_dataloader):
                    val_images = val_images.to(device)
                    val_targets = []
                    
                    min_face_size = training.get('min_face_size', 0)
                    for tgt in val_raw_targets:
                        tgt = tgt.to(device)
                        if tgt.shape[0] > 0 and min_face_size > 0:
                            ws = tgt[:, 2] - tgt[:, 0]
                            hs = tgt[:, 3] - tgt[:, 1]
                            valid_mask = (ws >= min_face_size) & (hs >= min_face_size)
                            tgt = tgt[valid_mask]
                        val_targets.append(tgt)
                    
                    val_out = net(val_images)
                    v_loss, _, _, _, _, _, _ = criterion(val_out, priors, val_targets, val_indices)
                    val_loss += v_loss.item()
                    val_batch_count += 1
            
            avg_val_loss = val_loss / max(val_batch_count, 1)
            print(f"    Val Avg Loss: {avg_val_loss:.4f}\n")

            # Lógica do Early Stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                best_model_path = os.path.join(paths['save_folder'], f"MOS_{cfg['name']}_best.pth")
                torch.save(net.state_dict(), best_model_path)
                print(f"    [INFO] Novo melhor modelo salvo com Val Loss: {best_val_loss:.4f}!")
            else:
                epochs_no_improve += 1
                print(f"    [AVISO] Sem melhoria na validação. Paciência: {epochs_no_improve}/{patience}")
                if epochs_no_improve >= patience:
                    print("\n[!] Early stopping acionado! Interrompendo o treinamento!")
                    break

            torch.cuda.empty_cache() # limpa cache

        # Salvamentos controlados
        torch.save(net.state_dict(), os.path.join(paths['save_folder'], f"MOS_{cfg['name']}_latest.pth"))

        if (epoch + 1) % training.get('save_interval', 1) == 0:
            save_path = os.path.join(paths['save_folder'], f"MOS_{cfg['name']}_epoch_{epoch+1}.pth")
            save_dict = {
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_loss
            }
            if val_dataloader is not None:
                save_dict['val_loss'] = avg_val_loss
                
            torch.save(save_dict, save_path)
            print(f"Checkpoint completo salvo para a época {epoch+1}: {save_path}\n")

if __name__ == '__main__':
    train()
