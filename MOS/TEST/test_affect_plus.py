import os
import sys
import glob
import json
import hashlib
import cv2
import numpy as np
import torch
import argparse
import random
from tqdm import tqdm

# 1. Defina o diretório primeiro de tudo
current_dir = os.path.dirname(os.path.abspath(__file__))

# 2. Configure o sys.path antes de qualquer importação de módulos locais
models_src_path = os.path.abspath(os.path.join(current_dir, "../MODELS_SRC"))
mosaic_path = os.path.join(models_src_path, "MOSAIC")

if models_src_path not in sys.path: sys.path.append(models_src_path)
if mosaic_path not in sys.path: sys.path.append(mosaic_path)

def parse_args():
    parser = argparse.ArgumentParser(description='Avaliação MOS em Lote (Mosaico Progressivo) - AffectNet+')
    parser.add_argument('-d', '--weights_dir', required=True, type=str, help='Pasta contendo os modelos .pth')
    parser.add_argument('--bg_pool', type=str, default=None, help='(Opcional) Pasta com backgrounds para Mosaico')
    # === ADIÇÃO: Flag para escolher a arquitetura ===
    parser.add_argument('--model_type', choices=['old', 'new'], default='new', help='Versão do MOS: old (sem 3x3) ou new (com 3x3)')
    return parser.parse_args()

# ==========================================
# 1. Configurações de Path e Importações
# ==========================================
args = parse_args()

# Importação condicional da arquitetura
if args.model_type == 'old':
    from mosaic_utils.MOS_old import MOS 
    print("[INFO] Usando arquitetura MOS_old (FERHead simples)")
else:
    from mosaic_utils.MOS import MOS
    print("[INFO] Usando arquitetura MOS_new (FERHead com spatial_context)")
# Configura o path apenas uma vez
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(current_dir, "../MODELS_SRC")))
sys.path.append(os.path.join(current_dir, "../MODELS_SRC/MOSAIC"))

from mosaic_utils.mosaic_augmentation import MosaicMOSEngine
from MOS_ORIGINAL.config.config import cfg_mos_s, cfg_mos_m
from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
from MOS_ORIGINAL.utils.box_utils import decode
from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms

# Caminhos Fixos de Dados
TRAIN_DIR = os.path.expanduser("~/face_rec_pep/sibgrapi2026/shared_face_rec_pep/polo/AffectNet/train")
VAL_IMG_DIR = os.path.expanduser("~/face_rec_pep/sibgrapi2026/shared_face_rec_pep/AffectNet+/human_annotated/validation_set/images")
VAL_ANN_DIR = os.path.expanduser("~/face_rec_pep/sibgrapi2026/shared_face_rec_pep/AffectNet+/human_annotated/validation_set/annotations")

AFFECTNET_TO_MODEL = {
    0: 6, 1: 3, 2: 4, 3: 5, 4: 2, 5: 1, 6: 0 
}
MODEL_ID_TO_NAME = {
    0: "anger", 1: "disgust", 2: "fear", 3: "happy",
    4: "sad", 5: "surprise", 6: "neutral"
}

# ==========================================
# 2. Funções de Mapeamento (Hashes)
# ==========================================
def get_image_hash(filepath):
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception:
        return None

def get_train_hashes(train_dir):
    print("\n[PRE-PROCESSING] Mapeando hashes do conjunto de treinamento...")
    train_hashes = set()
    image_paths = glob.glob(os.path.join(train_dir, "**", "*.jpg"), recursive=True)
    for img_path in tqdm(image_paths, desc="Gerando hashes do treino"):
        img_hash = get_image_hash(img_path)
        if img_hash: train_hashes.add(img_hash)
    return train_hashes

# ==========================================
# 3. Pré-processamento de JSONs e Imagens
# ==========================================
def prepare_validation_data(train_hashes):
    val_images = glob.glob(os.path.join(VAL_IMG_DIR, "*.jpg"))
    valid_data = []
    skipped_leakage = 0
    skipped_missing_json = 0
    
    print("\n[PRE-PROCESSING] Pré-filtrando imagens válidas do AffectNet+...")
    for img_path in tqdm(val_images, desc="Filtrando anotações válidas"):
        img_hash = get_image_hash(img_path)
        if not img_hash or img_hash in train_hashes:
            skipped_leakage += 1
            continue
            
        basename = os.path.basename(img_path).replace(".jpg", ".json")
        ann_path = os.path.join(VAL_ANN_DIR, basename)
        
        if not os.path.exists(ann_path):
            skipped_missing_json += 1
            continue
            
        try:
            with open(ann_path, 'r') as f:
                annotation = json.load(f)
                gt_affectnet_id = int(annotation.get('human-label', -1))
        except Exception:
            skipped_missing_json += 1
            continue
            
        if gt_affectnet_id not in AFFECTNET_TO_MODEL:
            continue
            
        gt_model_id = AFFECTNET_TO_MODEL[gt_affectnet_id]
        
        valid_data.append({
            'path': img_path,
            'gt': gt_model_id,
            'emo_name': MODEL_ID_TO_NAME[gt_model_id]
        })
        
    print(f"[PRE-PROCESSING] Concluído! {len(valid_data)} imagens aptas para inferência.")
    return valid_data, skipped_leakage, skipped_missing_json

# ==========================================
# 4. Avaliação do Modelo nos Múltiplos Regimes
# ==========================================
def evaluate_model(model_path, valid_data, skipped_leakage, skipped_missing, device, cfg, bg_pool, model_type):
    nome_modelo = os.path.basename(model_path).replace('.pth', '')
    pasta_pai = os.path.basename(os.path.dirname(model_path))
    
    print(f"\n" + "="*60)
    print(f" [AVALIANDO] Modelo: {pasta_pai}/{nome_modelo}")
    print("="*60)
    
    net = MOS(cfg=cfg, phase='test')
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    if model_type == 'new':
        # Se for modelo NOVO mas tentando carregar pesos VELHOS, filtra as chaves
        pretrained_dict = {k: v for k, v in state_dict.items() if 'spatial_context' not in k}
        net.load_state_dict(pretrained_dict, strict=False)
    else:
        # Se for modelo VELHO, carrega estritamente
        net.load_state_dict(state_dict, strict=True)

    net.to(device)
    net.eval()
    
    priorbox = PriorBox(cfg, image_size=(640, 640))
    priors = priorbox.forward().to(device)
    prior_data = priors.data
    
    # Motor de mosaico do próprio projeto (para gerar grids dinamicamente)
    mosaic_engine = MosaicMOSEngine(bg_pool_dir=bg_pool)

    # Definição dos Regimes de Teste
    regimes = [
        ("1 Foto (Full)", lambda: 1),
        ("2 Fotos (Mosaico)", lambda: 2),
        ("4 Fotos (Mosaico)", lambda: 4),
        ("6 a 9 Fotos (Mosaico)", lambda: random.randint(6, 9))
    ]
    
    # Armazena as linhas do relatório final deste modelo
    report_lines = []
    report_lines.append("="*60)
    report_lines.append(f" RELATÓRIO DE AVALIAÇÃO - MOSAICO PROGRESSIVO (7 Emoções)")
    report_lines.append(f" Modelo: {pasta_pai}/{nome_modelo}")
    report_lines.append("="*60 + "\n")
    report_lines.append(f"-> Ignoradas globalmente (vazamento): {skipped_leakage}")
    report_lines.append(f"-> Ignoradas globalmente (sem anotação): {skipped_missing}\n")

    # Loop de avaliação sobre cada Regime
    for regime_name, get_num_imgs in regimes:
        stats = {
            "total_examined": 0, "total_correct": 0, "no_face_detected": 0,
            "emotions": {v: {"examined": 0, "correct": 0, "guesses": {}} for v in MODEL_ID_TO_NAME.values()},
            "failed_images": 0
        }
        
        i = 0
        pbar = tqdm(total=len(valid_data), desc=f"Testando Regime: {regime_name}")
        while i < len(valid_data):
            num_imgs = get_num_imgs()
            chunk = valid_data[i : min(i + num_imgs, len(valid_data))]
            i += len(chunk)
            pbar.update(len(chunk))
            
            img_list = []
            tgt_list = []
            
            # 4.1. Preparando Alvos Fake (Apenas para MosaicoEngine transpor)
            for item in chunk:
                try:
                    img_raw = cv2.imread(item['path'], cv2.IMREAD_COLOR)
                    if img_raw is None: continue
                    h_orig, w_orig, _ = img_raw.shape
                    
                    # Cria target Fake com a classe Real (1x19)
                    tgt = np.zeros((1, 19), dtype=np.float32)
                    tgt[0, 0:4] = [0, 0, w_orig, h_orig] 
                    tgt[0, 18] = item['gt']
                    
                    img_list.append(img_raw)
                    tgt_list.append(tgt)
                except Exception:
                    stats["failed_images"] += 1
            
            if len(img_list) == 0: continue
            
            # 4.2. Aplicação do Mosaico (Calcula grade automaticamente)
            rows = int(np.ceil(np.sqrt(len(img_list))))
            cols = int(np.ceil(len(img_list) / rows))
            canvas, final_targets = mosaic_engine.apply_mosaic_cpu(img_list, tgt_list, grid_size=(rows, cols))
            
            # 4.3. Pré-processamento
            canvas_input = canvas.astype(np.float32)
            canvas_input -= (104, 117, 123)
            canvas_input = canvas_input.transpose(2, 0, 1)
            canvas_tensor = torch.from_numpy(canvas_input).unsqueeze(0).to(device)

            # 4.4. Forward Pass
            loc, conf, _, _, _, _, fer = net(canvas_tensor)
            
            # Decode e NMS
            boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance']).cpu().numpy()
            boxes = boxes * 640.0 
            scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
            fer_scores = fer.squeeze(0).data.cpu().numpy()
            
            inds = np.where(scores > 0.4)[0]
            boxes = boxes[inds]
            scores = scores[inds]
            fer_scores = fer_scores[inds]
            
            order = scores.argsort()[::-1]
            boxes = boxes[order]
            scores = scores[order]
            fer_scores = fer_scores[order]
            
            dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
            keep = py_cpu_nms(dets, 0.4)
            
            boxes = boxes[keep]
            fer_scores = fer_scores[keep]
            
            # Geometria do Box (Cálculo dos Centros)
            cx, cy = np.array([]), np.array([])
            if len(boxes) > 0:
                cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
                cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
                
            # 4.5. Match Predição vs Ground Truth via Coordenadas do Mosaico
            for t_idx, ftgt in enumerate(final_targets):
                tx1, ty1, tx2, ty2 = ftgt[0:4]
                gt_id = int(ftgt[18])
                emo_name = MODEL_ID_TO_NAME[gt_id]
                
                matched_fer_id = -1
                if len(boxes) > 0:
                    # Rosto predito caiu dentro da caixa do rosto Ground Truth
                    in_box = (cx >= tx1) & (cx <= tx2) & (cy >= ty1) & (cy <= ty2)
                    valid_idx = np.where(in_box)[0]
                    if len(valid_idx) > 0:
                        best_idx = valid_idx[0]
                        matched_fer_id = np.argmax(fer_scores[best_idx])
                        
                stats["total_examined"] += 1
                stats["emotions"][emo_name]["examined"] += 1
                
                if matched_fer_id == -1:
                    stats["no_face_detected"] += 1
                    pred_name = "SEM ROSTO"
                else:
                    pred_name = MODEL_ID_TO_NAME[matched_fer_id].upper()
                    
                # Registrando o Chute
                if pred_name not in stats["emotions"][emo_name]["guesses"]:
                    stats["emotions"][emo_name]["guesses"][pred_name] = 0
                stats["emotions"][emo_name]["guesses"][pred_name] += 1
                
                if matched_fer_id == gt_id:
                    stats["total_correct"] += 1
                    stats["emotions"][emo_name]["correct"] += 1

        pbar.close()

        # ==========================================
        # Compilando Bloco do Relatório (Regime)
        # ==========================================
        report_lines.append("#" * 60)
        report_lines.append(f" REGIME: {regime_name}")
        report_lines.append("#" * 60)
        
        if stats["total_examined"] > 0:
            geral_acc = (stats["total_correct"] / stats["total_examined"]) * 100
            report_lines.append(f"Acurácia Global : {geral_acc:.2f}%")
            report_lines.append(f"Total Examinadas: {stats['total_examined']}")
            report_lines.append(f"Total Acertos   : {stats['total_correct']}")
            report_lines.append(f"Sem Rosto       : {stats['no_face_detected']}")
            report_lines.append(f"Falha de Canvas : {stats['failed_images']}\n")
            
            for emo, data in stats["emotions"].items():
                examined = data["examined"]
                correct = data["correct"]
                acc = (correct / examined * 100) if examined > 0 else 0.0
                
                # Pegando Top 1 e Top 2 Palpites
                guesses = data["guesses"]
                sorted_guesses = sorted(guesses.items(), key=lambda x: x[1], reverse=True)
                
                guesses_str_list = [f"{g_emo} ({g_count})" for g_emo, g_count in sorted_guesses]
                
                # Junta tudo com um separador visual
                full_guesses_str = " | ".join(guesses_str_list) if len(guesses_str_list) > 0 else "Nenhum palpite registrado"
                
                report_lines.append(f"Emoção: {emo.upper().ljust(10)} | Acurácia: {acc:5.2f}% | Examinadas: {examined:4} | Acertos: {correct:4}")
                report_lines.append(f"    -> Distribuição de Palpites: {full_guesses_str}")
        else:
            report_lines.append("Nenhuma imagem processada neste regime.\n")
        report_lines.append("\n")

    # Salvando Relatório Específico do Modelo
    REPORT_PATH = os.path.join(current_dir, "TEST_RESULTS", f"affectnet_plus_eval_{pasta_pai}_{nome_modelo}.txt")
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(report_lines))
    print(f"[OK] Teste finalizado! Relatório unificado salvo em: {REPORT_PATH}\n")

# ==========================================
# Fluxo Principal (Main)
# ==========================================
def main():
    # === FIXAÇÃO DE SEMENTE PARA RESULTADOS IDÊNTICOS ===
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    args = parse_args()
    weights_dir = args.weights_dir
    bg_pool = args.bg_pool
    
    if not os.path.exists(weights_dir):
        print(f"[ERRO] Diretório não encontrado: {weights_dir}")
        return

    todos_modelos = sorted(glob.glob(os.path.join(weights_dir, "*.pth")))
    models_to_test = []
    
    for model_path in todos_modelos:
        basename = os.path.basename(model_path)
        
        # Mantém o modelo 'latest' na fila
        if "latest" in basename:
            models_to_test.append(model_path)
            
        # Se for um modelo de época, extrai o número e checa se é >= 20
        elif "epoch_" in basename:
            try:
                # Corta a string: "MOS_mos_s_epoch_24.pth" -> "24"
                epoch_str = basename.split('epoch_')[-1].replace('.pth', '')
                epoch_num = int(epoch_str)
                
                if epoch_num >= 20:
                    models_to_test.append(model_path)
            except ValueError:
                pass
    
    if len(models_to_test) == 0:
        print(f"[ERRO] Nenhum modelo .pth encontrado na pasta: {weights_dir}")
        return
        
    print(f"[INFO] {len(models_to_test)} modelos encontrados para testes em lote.")

    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Executa a filtragem cara de validação APENAS UMA VEZ
    train_hashes = get_train_hashes(TRAIN_DIR)
    valid_data, skipped_leakage, skipped_missing = prepare_validation_data(train_hashes)
    
    if len(valid_data) == 0:
        print("[ERRO FATAL] Zero imagens válidas para inferência.")
        return

    cfg = cfg_mos_s # Ajuste se for usar a resnet (cfg_mos_m)

    for model_path in models_to_test:
        # Passando o args.model_type para a função
        evaluate_model(model_path, valid_data, skipped_leakage, skipped_missing, device, cfg, bg_pool, args.model_type)

if __name__ == "__main__":
    main()
