import os
import argparse
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

# Obtém o diretório do arquivo atual e adiciona o diretório pai (1 nível acima)
diretorio_pai = Path(__file__).resolve().parent.parent
sys.path.append(str(diretorio_pai))

# Obtém o pai do pai (2 níveis acima)
pai_do_pai = Path(__file__).resolve().parents[1]
sys.path.append(str(pai_do_pai))

# Importações do seu projeto
from config import cfg_mos_s, cfg_mos_m
from data_loader import OfflineMosaicDataset, dynamic_collate, filter_valid_faces
from data_augment import preproc
from multibox_loss import MultiBoxLoss
from utils.functions.prior_box import PriorBox
from MOS import MOS

def parse_args():
    parser = argparse.ArgumentParser(description='Depuração da MultiBoxLoss e OFS Ratio')
    parser.add_argument('--offline_mosaic_dir', required=True, help='Caminho para o dataset offline')
    parser.add_argument('--batch_size', default=32, type=int, help='Tamanho do lote para testar')
    parser.add_argument('--network', default='cfg_mos_s', help='Backbone: cfg_mos_m ou cfg_mos_s')
    parser.add_argument('--min_face_size', type=float, default=12.0, help='Tamanho mínimo absoluto em pixels')
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[DEBUG] A iniciar depuração no dispositivo: {device}")
    
    cfg = cfg_mos_m if args.network == 'cfg_mos_m' else cfg_mos_s
    rgb_means = (104, 117, 123)

    # 1. Carregar apenas o Dataset Offline
    print(f"[DEBUG] A carregar dataset em: {args.offline_mosaic_dir}")
    dataset = OfflineMosaicDataset(
        args.offline_mosaic_dir,
        preproc=preproc(cfg['image_size'], rgb_means)
    )
    
    dataloader = DataLoader(
        dataset, args.batch_size, shuffle=True, 
        num_workers=2, collate_fn=dynamic_collate, drop_last=True
    )

    # 2. Inicializar o Modelo e a Loss Dummy
    print("[DEBUG] A construir a rede e o critério de perda...")
    net = MOS(cfg=cfg, phase='train').to(device)
    net.eval() # Modo eval para não alterar pesos acidentalmente
    
    criterion = MultiBoxLoss(
        num_classes=2, num_fer_classes=7, overlap_thresh=0.35, neg_pos_ratio=7,
        use_uml=True, img_dim=cfg['image_size']
    ).to(device)

    priorbox = PriorBox(cfg, image_size=(cfg['image_size'], cfg['image_size']))
    with torch.no_grad():
        priors = priorbox.forward().to(device)

    # 3. Executar o Loop de Depuração
    print("\n" + "="*60)
    print(" INÍCIO DA EXTRAÇÃO DE DADOS DA LOSS")
    print("="*60)

    with torch.no_grad(): # Não precisamos de gradientes para depurar as saídas
        for iteration, (images, raw_targets, _) in enumerate(dataloader):
            if iteration >= 2: # Parar após 2 lotes
                break
                
            print(f"\n--- A processar Lote {iteration + 1} ---")
            images = images.to(device)
            targets = []
            
            # Filtro de validade e envio para GPU
            for tgt in raw_targets:
                valid_tgt = filter_valid_faces(tgt.numpy(), min_face_size=args.min_face_size)
                targets.append(torch.from_numpy(valid_tgt).float().to(device))

            # Passagem direta (Forward pass)
            out = net(images)
            loss, l_cls, l_box, l_ldm, l_pose, l_fer, l_box_small = criterion(out, priors, targets)

            # Extração dos valores absolutos
            val_total_box = l_box.item() if torch.is_tensor(l_box) else float(l_box)
            val_small_box = l_box_small.item() if torch.is_tensor(l_box_small) else float(l_box_small)
            
            print(f"-> Tamanho do Lote (Batch Size): {args.batch_size}")
            print(f"-> Valor de l_box (Loss média de Bounding Boxes): {val_total_box:.6f}")
            print(f"-> Valor de l_box_small (Loss de Bounding Boxes pequenas): {val_small_box:.6f}")
            
            # Simulação do Rácio do OFS que está a ocorrer no seu train.py
            ofs_bugado = val_small_box / val_total_box if val_total_box > 0 else 0.0
            print(f"\n[ANÁLISE DO BUG]")
            print(f"Rácio OFS atual (l_box_small / l_box) = {ofs_bugado:.3f}")
            
            if abs(ofs_bugado - args.batch_size) < 1.0:
                print(">> DIAGNÓSTICO: CONFIRMADO! O l_box_small é uma SOMA do lote, enquanto o l_box é uma MÉDIA.")
                print(">> SOLUÇÃO: O rácio deve ser calculado como: (l_box_small / batch_size) / l_box")
                ofs_corrigido = (val_small_box / args.batch_size) / val_total_box if val_total_box > 0 else 0.0
                print(f">> Rácio OFS Corrigido resultaria em = {ofs_corrigido:.3f}")
            else:
                print(">> DIAGNÓSTICO: O rácio não bate exatamente com o tamanho do lote. Verifique se o critério de tamanho pequeno na MultiBoxLoss (25x25) está a capturar todas as faces.")

    print("\n" + "="*60)
    print(" FIM DA DEPURAÇÃO")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()
