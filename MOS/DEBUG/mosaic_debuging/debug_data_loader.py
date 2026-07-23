"""
Visual Debugging Script for the DynamicHybridDataset (Headless Version).

Salva 'N' imagens em disco. Desenha Bounding Boxes, Landmarks, Head Pose 3D (Eixos) e Emoções.
"""

import argparse
import cv2
import sys
import os
import numpy as np
from math import cos, sin

# Adiciona a pasta pai ao escopo do Python para achar o data_loader.py
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

try:
    from data_loader import DynamicHybridDataset
except ImportError as e:
    print(f"[ERRO CRITICO] Falha ao importar: {e}")
    sys.exit(1)

# Mapeamento padrao de classes do AffectNet (ajuste se o seu dataset usar outro padrao)
FER_MAP = {
    0: "Neutro",
    1: "Feliz",
    2: "Triste",
    3: "Surpresa",
    4: "Medo",
    5: "Nojo",
    6: "Raiva"
}

def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size=40):
    """Desenha os eixos de orientacao da cabeca (Baseado no detect_video.py)"""
    pitch = pitch * np.pi / 180
    yaw = -(yaw * np.pi / 180)
    roll = roll * np.pi / 180

    if tdx is None or tdy is None:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    # Eixo X (Direita) - Vermelho
    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy

    # Eixo Y (Cima/Baixo) - Verde
    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy

    # Eixo Z (Saindo da tela) - Azul
    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0, 0, 255), 3)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0, 255, 0), 3)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255, 0, 0), 3)

    return img

def draw_annotations(image, target_tensor):
    img_draw = image.copy()
    
    for face in target_tensor:
        # Bounding Box
        x1, y1, x2, y2 = map(int, face[0:4])
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Landmarks
        for i in range(5):
            lm_x = int(face[4 + (i * 2)])
            lm_y = int(face[5 + (i * 2)])
            if lm_x > 0 and lm_y > 0:
                cv2.circle(img_draw, (lm_x, lm_y), 3, (0, 0, 255), -1)
                
        # Pose Angles & FER
        pitch = face[14]
        yaw = face[15]
        roll = face[16]
        fer_id = int(face[18])
        
        # Verifica se a pose existe (diferente do padding -999)
        if pitch > -900:
            # Tenta pegar o landmark do nariz (Indice 2 dos 5 landmarks = colunas 8 e 9 do tensor)
            nose_x = int(face[8])
            nose_y = int(face[9])
            
            # Se não houver landmark anotado, plota no meio do rosto
            tdx = nose_x if nose_x > 0 else (x1 + x2) // 2
            tdy = nose_y if nose_y > 0 else (y1 + y2) // 2
            
            draw_axis(img_draw, yaw, pitch, roll, tdx=tdx, tdy=tdy, size=40)
        
        # Texto Informativo (Apenas FER)
        if fer_id != -1: 
            sentiment = FER_MAP.get(fer_id, f"ID:{fer_id}")
            text_str = f"Emocao: {sentiment}"
            
            text_y = y1 - 10 if y1 > 20 else y2 + 20
            cv2.putText(img_draw, text_str, (x1, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
    return img_draw

def main():
    parser = argparse.ArgumentParser(description="Testar visualizacao do Dataset (Salva em disco)")
    parser.add_argument("--wider_label", type=str, required=True)
    parser.add_argument("--wider_img_dir", type=str, required=True)
    parser.add_argument("--fer_dir", type=str, required=True)
    # Novo argumento de limitador de amostras (Padrão: 1)
    parser.add_argument("-n", "--num_samples", type=int, default=1, help="Numero de amostras por dataset para gerar")
    args = parser.parse_args()

    print("Iniciando escaneamento dinamico e carregamento do Dataset...")
    dataset = DynamicHybridDataset(args.wider_label, args.wider_img_dir, args.fer_dir)
    print(f"Total de imagens disponiveis no indexer: {len(dataset)}")

    count_wider = 0
    count_fer = 0

    for idx in range(len(dataset)):
        # Condição de parada flexível
        if count_wider >= args.num_samples and count_fer >= args.num_samples:
            break
            
        source = dataset.img_info[idx]['source']
        
        if source == 'WIDER' and count_wider < args.num_samples:
            img, target = dataset.get_raw_data(idx)
            img_vis = draw_annotations(img, target)
            
            out_path = os.path.join(current_dir, f"debug_WIDER_{count_wider+1}.jpg")
            cv2.imwrite(out_path, img_vis)
            print(f"-> Salvo WIDER [{count_wider+1}/{args.num_samples}]: {out_path}")
            count_wider += 1
            
        elif source == 'FER' and count_fer < args.num_samples:
            img, target = dataset.get_raw_data(idx)
            img_vis = draw_annotations(img, target)
            
            out_path = os.path.join(current_dir, f"debug_FER_{count_fer+1}.jpg")
            cv2.imwrite(out_path, img_vis)
            print(f"-> Salvo FER [{count_fer+1}/{args.num_samples}]: {out_path}")
            count_fer += 1

    print("\nProcesso concluido! Verifique a pasta 'debuging' pelas imagens geradas.")

if __name__ == "__main__":
    main()
