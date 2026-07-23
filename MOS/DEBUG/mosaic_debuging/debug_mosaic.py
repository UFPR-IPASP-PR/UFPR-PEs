import os
import sys
import argparse
import random
import math
import cv2
import numpy as np

# Adiciona o diretorio pai ao sys.path para importar os modulos da raiz
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import DynamicHybridDataset
from mosaic_augmentation import MosaicMOSEngine
from math import cos, sin

FER_MAP = {
    -1: "N/A",
    0: "Neutro",
    1: "Feliz",
    2: "Triste",
    3: "Surpresa",
    4: "Medo",
    5: "Nojo",
    6: "Raiva"
}

def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size=50):
    """Desenha os eixos da cabeca baseado nos angulos (pitch, yaw, roll)."""
    pitch = pitch * np.pi / 180
    yaw = -(yaw * np.pi / 180)
    roll = roll * np.pi / 180

    if tdx is None or tdy is None:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy
    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy
    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0, 0, 255), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255, 0, 0), 2)

    return img

def render_mosaic_debug(args):
    """Gera um mosaico de N imagens e desenha as anotacoes para validacao."""
    print(f"Iniciando Debug do Mosaico com {args.num_images} imagens...")
    
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = DynamicHybridDataset(
        wider_label_path=args.wider_label,
        wider_img_dir=args.wider_img_dir,
        fer_dir=args.fer_dir,
        preproc=None 
    )

    if len(dataset) == 0:
        print("[ERRO] O dataset esta vazio. Verifique os caminhos passados.")
        return

    # Inicia o motor de mosaico com o diretorio de imagens da natureza
    mosaic_engine = MosaicMOSEngine(bg_pool_dir=args.bg_pool)

    # Seleciona N indices aleatorios para compor o mosaico
    num_images = args.num_images
    indices = np.random.choice(len(dataset), num_images, replace=False)
    
    images = []
    targets = []
    
    for idx in indices:
        img, target = dataset.get_raw_data(idx)
        images.append(img)
        targets.append(target)

    # Calcula grid dinamicamente baseado em N (ex: 4 -> 2x2, 6 -> 2x3, 9 -> 3x3)
    cols = math.ceil(math.sqrt(num_images))
    rows = math.ceil(num_images / cols)
    
    # Aplica a construcao espacial via CPU (retorna numpy array HWC)
    canvas, final_targets = mosaic_engine.apply_mosaic_cpu(images, targets, grid_size=(rows, cols))
    
    print(f"Mosaico gerado! Grid: {rows}x{cols}. Desenhando anotacoes...")

    # Itera sobre cada rosto resultante na matriz final
    for i in range(final_targets.shape[0]):
        target = final_targets[i]
        
        x_min, y_min, x_max, y_max = target[0:4]
        
        # Filtra lixos de bounding boxes esmagadas (Width ou Height <= 0)
        if x_max <= x_min or y_max <= y_min:
            continue

        x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])
        
        cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        fer_id = int(target[18])
        emotion = FER_MAP.get(fer_id, "N/A")
        if fer_id != -1:
            cv2.putText(canvas, f"FER: {emotion}", (x_min, max(0, y_min - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            
        # Landmarks
        nose_coords = None
        for j in range(5):
            lm_x = target[4 + j*2]
            lm_y = target[5 + j*2]
            
            if lm_x > 0 and lm_y > 0:
                lx, ly = int(lm_x), int(lm_y)
                cv2.circle(canvas, (lx, ly), 2, (0, 0, 255), -1)
                if j == 2: # O terceiro ponto (index 2) e o nariz
                    nose_coords = (lx, ly)
                    
        # Head Pose
        pitch, yaw, roll = target[14:17]
        if pitch > -900 and yaw > -900 and roll > -900:
            if nose_coords:
                draw_axis(canvas, yaw, pitch, roll, tdx=nose_coords[0], tdy=nose_coords[1], size=40)
            else:
                draw_axis(canvas, yaw, pitch, roll, tdx=(x_min+x_max)/2, tdy=(y_min+y_max)/2, size=40)

    output_path = os.path.join(args.output_dir, f"mosaic_debug_N{num_images}.jpg")
    cv2.imwrite(output_path, canvas)
    print(f"Validacao salva com sucesso em: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Debug do Mosaic Engine - Inspecao visual')
    parser.add_argument('--wider_label', required=True, help='Path para o label do WIDER')
    parser.add_argument('--wider_img_dir', required=True, help='Path para as imagens do WIDER')
    parser.add_argument('--fer_dir', required=True, help='Path para o diretorio do dataset FER')
    parser.add_argument('--bg_pool', required=True, help='Path para o diretorio de nature backgrounds')
    parser.add_argument('-n', '--num_images', type=int, default=4, help='Quantidade de imagens para mesclar no mosaico')
    parser.add_argument('--output_dir', default='./notações', help='Diretorio para salvar a imagem final')
    
    args = parser.parse_args()
    render_mosaic_debug(args)
