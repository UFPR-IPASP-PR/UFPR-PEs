import os
import glob
import cv2
import argparse
import numpy as np
from math import cos, sin

def parse_args():
    parser = argparse.ArgumentParser(description='Visualizador de Anotações do Mosaic Augmentation')
    parser.add_argument('--input_dir', required=True, help='Pasta contendo as imagens e os .txt (ex: ../DATASET_CREATE/mosaicos_gerados/train/shard_001)')
    parser.add_argument('--output_dir', default='./', help='Pasta para salvar as imagens desenhadas')
    parser.add_argument('--num_images', type=int, default=30, help='Quantidade máxima de imagens para processar no teste')
    return parser.parse_args()

def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size=40):
    """Desenha os eixos de orientação da cabeça (RGB = XYZ)"""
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

    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0, 0, 255), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255, 0, 0), 2)
    return img

def draw_debug_info(img, txt_path):
    h_img, w_img = img.shape[:2]
    fer_labels = {0: "Raiva", 1: "Nojo", 2: "Medo", 3: "Alegria", 4: "Tristeza", 5: "Surpresa", 6: "Neutro"}
    lm_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

    if not os.path.exists(txt_path):
        return img

    with open(txt_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        parts = [float(x) for x in line.strip().split()]
        if len(parts) < 18: continue

        emo_id = int(parts[0])
        xc_norm, yc_norm, w_norm, h_norm = parts[1:5]
        
        w_px = int(w_norm * w_img)
        h_px = int(h_norm * h_img)
        x_min = int((xc_norm * w_img) - (w_px / 2))
        y_min = int((yc_norm * h_img) - (h_px / 2))
        x_max = x_min + w_px
        y_max = y_min + h_px

        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        nose_coords = None
        for i in range(5):
            lm_x_norm = parts[5 + (i * 2)]
            lm_y_norm = parts[6 + (i * 2)]
            
            if lm_x_norm > 0 and lm_y_norm > 0:
                lm_x = int(lm_x_norm * w_img)
                lm_y = int(lm_y_norm * h_img)
                cv2.circle(img, (lm_x, lm_y), 3, lm_colors[i], -1)
                # Salva o ponto do nariz (Índice 2) para ancorar o eixo 3D
                if i == 2: nose_coords = (lm_x, lm_y)

        # Headpose
        pitch, yaw, roll = parts[15:18]
        if pitch > -900 and yaw > -900 and roll > -900:
            anchor_x = nose_coords[0] if nose_coords else (x_min + x_max) // 2
            anchor_y = nose_coords[1] if nose_coords else (y_min + y_max) // 2
            draw_axis(img, yaw, pitch, roll, tdx=anchor_x, tdy=anchor_y, size=40)

        # Textos
        emo_name = fer_labels.get(emo_id, "Desconhecido")
        txt_y = max(y_min - 25, 20)
        cv2.rectangle(img, (x_min, txt_y - 15), (x_min + max(w_px, 150), txt_y + 20), (0, 0, 0), -1)
        cv2.putText(img, f"Emo: {emo_name}", (x_min + 5, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(img, f"P:{pitch:.1f} Y:{yaw:.1f} R:{roll:.1f}", (x_min + 5, txt_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return img

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    img_files = glob.glob(os.path.join(args.input_dir, '*.jpg'))[:args.num_images]
    
    for img_path in img_files:
        txt_path = os.path.splitext(img_path)[0] + '.txt'
        img = cv2.imread(img_path)
        if img is not None:
            debug_img = draw_debug_info(img, txt_path)
            cv2.imwrite(os.path.join(args.output_dir, f"debug_{os.path.basename(img_path)}"), debug_img)
            
    print(f"Salvo em: {os.path.abspath(args.output_dir)}")

if __name__ == '__main__':
    main()
