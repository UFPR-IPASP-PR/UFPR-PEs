import os
import argparse
import cv2
import numpy as np
import random
from tqdm import tqdm
import time

from data_loader import FERDataset, filter_valid_faces
from mosaic_augmentation import MosaicMOSEngine

# argumentos passados
def parse_args():
    parser = argparse.ArgumentParser(description='Gerador Offline de Mosaic Augmentation por Shards (Apenas FER)')
    parser.add_argument('--fer_dir', required=True, help='Path base para os datasets FER (ex: pasta polo/)')
    parser.add_argument('--dataset_names', nargs='+', default=['AffectNet', 'BTFER7', 'FER2013', 'KDEF', 'RAF-DB'], 
                        help='Lista de datasets para incluir no mosaico')
    parser.add_argument('--split', required=True, choices=['train', 'validation'], help='Garante que apenas train ou validation sejam usados')
    parser.add_argument('--bg_pool', type=str, default=None, help='Pasta com backgrounds para Mosaico')
    parser.add_argument('--output_dir', required=True, help='Pasta principal de destino (ex: output_mosaics/train)')
    
    # Parâmetros de Shards (MODIFICADOS PARA 1000 IMAGENS TOTAIS)
    parser.add_argument('--num_shards', type=int, default=1, help='Quantidade de pastas (shards)')
    parser.add_argument('--images_per_shard', type=int, default=1000, help='Imagens por shard')
    
    parser.add_argument('--min_face_size', type=float, default=12.0, help='Tamanho mínimo em pixels')
    return parser.parse_args()


class TrackedMosaicEngine(MosaicMOSEngine):
    """Herda o engine original para rastrear os fundos usados sem modificar o arquivo base"""
    def __init__(self, bg_pool_dir=None):
        super().__init__(bg_pool_dir)
        self.bg_usage_stats = {}
        self.total_bg_calls = 0

    def get_background_cpu(self, size):
        self.total_bg_calls += 1
        if self.bg_pool:
            bg_path = random.choice(self.bg_pool)
            bg_name = os.path.basename(bg_path)
            self.bg_usage_stats[bg_name] = self.bg_usage_stats.get(bg_name, 0) + 1
            
            bg = cv2.imread(bg_path)
            if bg is not None:
                return cv2.resize(bg, (size, size))
        
        # Caso não haja background, conta como "Fundo_Solido_Cinza"
        self.bg_usage_stats["Fundo_Solido_Cinza"] = self.bg_usage_stats.get("Fundo_Solido_Cinza", 0) + 1
        return np.full((size, size, 3), 114, dtype=np.uint8)

class FERBucketSampler:
    """Responsável por indexar e amostrar imagens usando a técnica de buckets por emoção"""
    def __init__(self, dataset, min_face_size):
        self.dataset = dataset
        self.min_face_size = min_face_size
        self.buckets = {}
        self._build_buckets()

    def _build_buckets(self):
        print("\nConstruindo buckets de emoções para balanceamento")

        # Idealmente, use um método do seu dataset que retorne apenas as anotações (sem ler a imagem do disco)
        # para que este processo seja instantâneo. Ex: dataset.get_annotations(idx)
        for idx in tqdm(range(len(self.dataset)), desc="Indexando emoções"):
            img, tgt = self.dataset.get_raw_data(idx) 
            valid_faces = filter_valid_faces(tgt, self.min_face_size)
            
            if valid_faces.shape[0] > 0:
                # Usa a emoção do primeiro rosto válido na imagem para categorizar o bucket
                emo_id = int(valid_faces[0][18])
                if emo_id != -1:
                    if emo_id not in self.buckets:
                        self.buckets[emo_id] = []
                    self.buckets[emo_id].append(idx)
        
        print("\nBuckets feitos:")
        for emo_id, indices in sorted(self.buckets.items()):
            print(f"  -> Classe de Emoção {emo_id}: {len(indices)} imagens disponíveis")
            
        if not self.buckets:
            raise ValueError("Nenhuma imagem válida com emoção anotada foi encontrada para formar os buckets!")

    def sample_image(self):
        """Sorteia uma classe aleatória (balanceamento) e depois uma imagem aleatória dessa classe"""
        chosen_emo = random.choice(list(self.buckets.keys()))
        chosen_idx = random.choice(self.buckets[chosen_emo])
        return self.dataset.get_raw_data(chosen_idx)


def estimate_disk_space(dataset, mosaic_engine, min_face_size, total_images):
    print("\nEstimativa de uso de disco:")
    sizes = []
    
    for _ in range(10):
        num_images = random.randint(1, 9)
        img_list, tgt_list = [], []
        
        while len(img_list) < num_images:
            idx = random.randint(0, len(dataset) - 1)
            img, tgt = dataset.get_raw_data(idx)
            if filter_valid_faces(tgt, min_face_size).shape[0] > 0:
                img_list.append(img)
                tgt_list.append(tgt)

        cols = int(np.ceil(np.sqrt(num_images)))
        rows = int(np.ceil(num_images / cols))
        
        canvas, final_targets = mosaic_engine.apply_mosaic_cpu(img_list, tgt_list, grid_size=(rows, cols))
        final_targets = filter_valid_faces(final_targets, min_face_size=min_face_size)
        
        # Estima peso do JPG
        _, enc = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        img_size = len(enc)
        
        # Estima peso do TXT (Aprox 120 bytes por linha/rosto)
        txt_size = final_targets.shape[0] * 120 
        sizes.append(img_size + txt_size)

    avg_size_bytes = sum(sizes) / len(sizes)
    total_gb = (avg_size_bytes * total_images) / (1024**3)
    
    print(f"-> Tamanho médio estimado por amostra (JPG + TXT): {avg_size_bytes/1024:.2f} KB")
    print(f"-> Projeção de armazenamento para {total_images} imagens: {total_gb:.2f} GB")
    
    input("\nPressione ENTER para confirmar a geração do dataset ou CTRL+C para abortar...")


def save_fer_format(txt_path, targets, img_size=640.0):
    with open(txt_path, 'w') as f:
        for t in targets:
            x1, y1, x2, y2 = t[0:4]
            w = x2 - x1
            h = y2 - y1
            xc = x1 + w / 2.0
            yc = y1 + h / 2.0
            
            id_emocao = int(t[18])

            line = [f"{id_emocao}", f"{xc / img_size:.6f}", f"{yc / img_size:.6f}", 
                    f"{w / img_size:.6f}", f"{h / img_size:.6f}"]
            
            # Checagem de landmark
            valid_face = True
            for j in range(5):
                lx, ly = t[4 + (j * 2)], t[5 + (j * 2)]
                
                if lx <= 0 or ly <= 0:
                    valid_face = False
                    break
                
                line.extend([f"{lx / img_size:.6f}", f"{ly / img_size:.6f}"])

            if not valid_face:
                continue

            pose = t[14:17]
            line.extend([f"{pose[0]:.6f}", f"{pose[1]:.6f}", f"{pose[2]:.6f}"])
            f.write(" ".join(line) + "\n")


def check_bw_face(face_crop):
    if face_crop.size == 0: return False
    channels_mean = [np.mean(face_crop[:, :, c]) for c in range(3)]
    
    #imagens em preto e branco não tem variância alta
    return np.var(channels_mean) < 5.0

def main():
    args = parse_args()
    total_images_to_generate = args.num_shards * args.images_per_shard
    
    final_output_dir = os.path.join(args.output_dir, args.split)
    os.makedirs(final_output_dir, exist_ok=True)


    print(f"Carregando datasets FER ({args.split})") 
    
    #para ler o validation como o test que tem nos datasets
    leitura_split = 'test' if args.split == 'validation' else 'train'

    # instancia do dataset, com base no loader
    dataset = FERDataset(
        base_dir=args.fer_dir, 
        datasets=args.dataset_names, 
        split=leitura_split, 
        preproc=None
    )
    
    mosaic_engine = TrackedMosaicEngine(bg_pool_dir=args.bg_pool)

    # cria o bucket
    bucket_sampler = FERBucketSampler(dataset, args.min_face_size)

    estimate_disk_space(dataset, mosaic_engine, args.min_face_size, total_images_to_generate)

    stats = {
        "total_images": 0,
        "total_faces": 0,
        "faces_no_landmark": 0,
        "faces_no_fer": 0,
        "bw_faces": 0,
        "fer_distribution": {}
    }
    
    fer_labels = {0: "Raiva", 1: "Nojo", 2: "Medo", 3: "Alegria", 4: "Tristeza", 5: "Surpresa", 6: "Neutro"}

    t_start = time.time()
    for shard_id in range(1, args.num_shards + 1):
        shard_dir = os.path.join(final_output_dir, f"shard_{shard_id:03d}")
        os.makedirs(shard_dir, exist_ok=True)
        
        for i in tqdm(range(args.images_per_shard), desc=f"Gerando Shard {shard_id}/{args.num_shards}"):
            num_images = random.randint(1, 9)
            img_list, tgt_list = [], []
            
            while len(img_list) < num_images:
                # Utilizamos o sample_image via Bucket ao invés do random cru
                img, tgt = bucket_sampler.sample_image()
                
                if filter_valid_faces(tgt, args.min_face_size).shape[0] > 0:
                    img_list.append(img)
                    tgt_list.append(tgt)
                
            cols = int(np.ceil(np.sqrt(num_images)))
            rows = int(np.ceil(num_images / cols))
            
            canvas, final_targets = mosaic_engine.apply_mosaic_cpu(img_list, tgt_list, grid_size=(rows, cols))
            final_targets = filter_valid_faces(final_targets, min_face_size=args.min_face_size)
           
            #filtra rostos sem landmarks
            valid_targets = []
            for t in final_targets:
                has_landmarks = True
                for j in range(5):
                    if t[4 + (j * 2)] <= 0 or t[5 + (j * 2)] <= 0:
                        has_landmarks = False
                        break
                if has_landmarks:
                    valid_targets.append(t)

            final_targets = np.array(valid_targets) if valid_targets else np.zeros((0, 19))


            if final_targets.shape[0] == 0:
                continue
                
            base_filename = f"mos_{shard_id:03d}_{i:06d}"
            cv2.imwrite(os.path.join(shard_dir, f"{base_filename}.jpg"), canvas)
            save_fer_format(os.path.join(shard_dir, f"{base_filename}.txt"), final_targets)
            
            stats["total_images"] += 1
            stats["total_faces"] += final_targets.shape[0]
            
            for t in final_targets:
                if t[4] <= 0: stats["faces_no_landmark"] += 1
                
                id_emocao = int(t[18])
                if id_emocao == -1:
                    stats["faces_no_fer"] += 1
                else:
                    stats["fer_distribution"][id_emocao] = stats["fer_distribution"].get(id_emocao, 0) + 1
                    
                x1, y1, x2, y2 = map(int, t[0:4])
                face_crop = canvas[max(0, y1):y2, max(0, x1):x2]
                if check_bw_face(face_crop):
                    stats["bw_faces"] += 1

    t_elapsed = time.time() - t_start
    most_used_bg = max(mosaic_engine.bg_usage_stats, key=mosaic_engine.bg_usage_stats.get) if mosaic_engine.bg_usage_stats else "Nenhum"
    freq_most_used_bg = mosaic_engine.bg_usage_stats.get(most_used_bg, 0)

    print("\n" + "="*50)
    print(f" RELATÓRIO DE GERAÇÃO MOSAIC ({args.split.upper()}) ")
    print("="*50)
    print(f"Tempo Total de Execução : {t_elapsed/60:.2f} minutos")
    print(f"Imagens Mosaico Geradas : {stats['total_images']}")
    print(f"Total de Rostos Processados : {stats['total_faces']}")
    print(f"Rostos sem Landmark : {stats['faces_no_landmark']}")
    print(f"Rostos sem Emoção (FER) : {stats['faces_no_fer']}")
    print(f"Rostos em Preto e Branco : {stats['bw_faces']}")
    print("-" * 50)
    print("Distribuição das Emoções (Apenas rostos anotados):")
    for emo_id, count in sorted(stats["fer_distribution"].items()):
        nome = fer_labels.get(emo_id, f"Classe {emo_id}")
        print(f"  -> {nome}: {count} rostos")
    print("-" * 50)
    print(f"Fundos diferentes utilizados : {len(mosaic_engine.bg_usage_stats)}")
    print(f"Fundo mais utilizado : {most_used_bg} ({freq_most_used_bg} vezes)")
    print("="*50 + "\n")

if __name__ == '__main__':
    main()
