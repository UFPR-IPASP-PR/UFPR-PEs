"""
Dynamic Dataset Loader for MOS + FER training.

Scans the directories directly and automatically adapts to file formats:
- For WIDER: Auto-detects original WIDER format OR RetinaFace format in memory.
- For FER: Scans for .txt annotations and pairs them with corresponding .jpg/.png images.

Output tensor format per face (19 columns):
  [0:4]   -> bbox (x1, y1, x2, y2)
  [4:14]  -> 5 landmarks (x, y)
  [14:17] -> pose angles (pitch, yaw, roll)
  [17]    -> face class confidence (1.0)
  [18]    -> FER ID (-1 if not available)
"""

import os
import glob
import cv2
import numpy as np
import torch
import torch.utils.data as data
from pathlib import Path


class DynamicHybridDataset(data.Dataset):
    def __init__(self, wider_label_path, wider_img_dir, fer_dir, preproc=None):
        self.preproc = preproc
        self.wider_img_dir = wider_img_dir
        self.fer_dir = fer_dir
        
        self.img_info = [] 
        
        self._load_wider_index(wider_label_path)
        self._scan_fer_directory()

    def _load_wider_index(self, wider_label_path):
        """Carrega e armazena o WIDER, adaptando-se automaticamente ao formato."""
        if not os.path.exists(wider_label_path):
            print(f"[AVISO] Arquivo WIDER nao encontrado: {wider_label_path}")
            return

        with open(wider_label_path, 'r') as f:
            lines = f.readlines()

        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            if not line:
                idx += 1
                continue
                
            # 1. Formato RetinaFace/MOS (Inicia com #)
            if line.startswith('#'):
                img_path = line[2:].strip()
                idx += 1
                faces = []
                while idx < len(lines) and not lines[idx].strip().startswith('#') and not lines[idx].strip().endswith('.jpg'):
                    box_line = lines[idx].strip()
                    if len(box_line) > 0:
                        faces.append([float(x) for x in box_line.split()])
                    idx += 1
                
                self.img_info.append({
                    'source': 'WIDER',
                    'img_path': img_path,
                    'raw_annotations': faces
                })
                
            # 2. Formato WIDER Original (Termina em .jpg)
            elif line.endswith('.jpg'):
                img_path = line
                idx += 1
                try:
                    num_faces = int(lines[idx].strip())
                except ValueError:
                    num_faces = 0
                idx += 1
                
                faces = []
                # O WIDER original sempre possui uma linha de bbox, mesmo se num_faces for 0 (zeros dummy)
                lines_to_read = max(1, num_faces)
                for _ in range(lines_to_read):
                    box_line = lines[idx].strip()
                    if len(box_line) > 0:
                        faces.append([float(x) for x in box_line.split()])
                    idx += 1
                    
                if num_faces > 0:
                    self.img_info.append({
                        'source': 'WIDER',
                        'img_path': img_path,
                        'raw_annotations': faces
                    })
            else:
                idx += 1
                
        print(f"WIDER FACE mapeado: {len([x for x in self.img_info if x['source'] == 'WIDER'])} imagens válidas.")

    def _scan_fer_directory(self):
        """Varre o diretorio FER procurando por labels .txt."""
        if not os.path.exists(self.fer_dir):
            print(f"[AVISO] Diretorio FER nao encontrado: {self.fer_dir}")
            return

        txt_files = glob.glob(os.path.join(self.fer_dir, '**/*.txt'), recursive=True)
        count = 0
        
        for txt_path in txt_files:
            # Filtra text files que obviamente não são anotações
            if os.path.basename(txt_path) in ['classes.txt', 'readme.txt', 'README.txt']:
                continue
                
            base_path = os.path.splitext(txt_path)[0]
            img_path = None
            
            # 1. Tenta parear com a imagem de mesmo nome exato
            for ext in ['.jpg', '.jpeg', '.png']:
                if os.path.exists(base_path + ext):
                    img_path = base_path + ext
                    break
                    
            # 2. Fallback: se for legado e tiver o '_ouro' no .txt, procura a imagem sem ele
            if not img_path and base_path.endswith('_ouro'):
                base_path_clean = base_path[:-5]
                for ext in ['.jpg', '.jpeg', '.png']:
                    if os.path.exists(base_path_clean + ext):
                        img_path = base_path_clean + ext
                        break
                        
            if img_path:
                self.img_info.append({
                    'source': 'FER',
                    'img_path': img_path,
                    'txt_path': txt_path
                })
                count += 1
                
        print(f"Dataset FER mapeado: {count} imagens pareadas com anotações.")

    def __len__(self):
        return len(self.img_info)

    def _process_wider_annotation(self, face_data):
        """Traduz anotação bruta do WIDER (qualquer formato) para tensor MOS."""
        annotation = np.zeros((1, 19))
        
        annotation[0, 0] = face_data[0]                   
        annotation[0, 1] = face_data[1]                   
        annotation[0, 2] = face_data[0] + face_data[2]         
        annotation[0, 3] = face_data[1] + face_data[3]         

        # Landmarks: Se for formato original WIDER, ele não cairá no if e os LMs ficarão como 0 (inválidos)
        if len(face_data) >= 19: 
            for i in range(5):
                annotation[0, 4 + (i * 2)] = face_data[4 + (i * 3)]      
                annotation[0, 5 + (i * 2)] = face_data[5 + (i * 3)]  
        else:
            annotation[0, 4:14] = -1

        # Angulos de Pose
        if len(face_data) >= 23:
            annotation[0, 14:17] = face_data[20:23]  
        else:
            annotation[0, 14:17] = -999

        annotation[0, 17] = 1.0 
        annotation[0, 18] = -1  # Sem FER no WIDER

        return annotation

    def _process_fer_file(self, txt_path, img_w, img_h):
        """Abre o .txt do FER e traduz as coordenadas YOLO para o tensor MOS."""
        annotations_list = []
        
        with open(txt_path, 'r') as f:
            for line in f:
                face_data = [float(x) for x in line.strip().split()]
                if not face_data: continue
        
                tem_landmark = True
                tem_pose = True
                
                # checa Landmarks
                if len(face_data) >= 15:
                    for i in range(5):
                        if face_data[5 + (i * 2)] <= 0 or face_data[6 + (i * 2)] <= 0:
                            tem_landmark = False
                            break
                else:
                    tem_landmark = False
                    
                # checa Headpose
                if len(face_data) < 18:
                    tem_pose = False
                    
                # se faltar info ignora o rosto
                if not tem_landmark or not tem_pose:
                    continue


                annotation = np.zeros((1, 19))
                id_emocao = int(face_data[0])
                xc, yc, w_norm, h_norm = face_data[1:5]
                
                # Desnormalização YOLO
                w_px = w_norm * img_w
                h_px = h_norm * img_h
                x_min = (xc - w_norm/2) * img_w
                y_min = (yc - h_norm/2) * img_h
                
                annotation[0, 0] = x_min
                annotation[0, 1] = y_min
                annotation[0, 2] = x_min + w_px
                annotation[0, 3] = y_min + h_px

                if len(face_data) >= 15: 
                    for i in range(5):
                        lm_x = face_data[5 + (i * 2)]
                        lm_y = face_data[6 + (i * 2)]
                        
                        if lm_x > 0 and lm_y > 0: 
                            annotation[0, 4 + (i * 2)] = lm_x * img_w
                            annotation[0, 5 + (i * 2)] = lm_y * img_h
                        else:
                            annotation[0, 4 + (i * 2)] = -1
                            annotation[0, 5 + (i * 2)] = -1

                if len(face_data) >= 18:
                     annotation[0, 14] = face_data[-3]
                     annotation[0, 15] = face_data[-2]
                     annotation[0, 16] = face_data[-1]
                else:
                     annotation[0, 14:17] = -999
                     
                annotation[0, 17] = 1.0 
                annotation[0, 18] = id_emocao 

                if w_px > 5 and h_px > 5:
                    annotations_list.append(annotation)
                    
        if len(annotations_list) > 0:
            return np.vstack(annotations_list)
        return np.zeros((0, 19))

    def get_raw_data(self, index):
        info = self.img_info[index]
        source = info['source']
        
        if source == 'WIDER':
            img_path = os.path.join(self.wider_img_dir, info['img_path'])
        else:
            img_path = info['img_path'] 
            
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Falha ao carregar a imagem: {img_path}")
            
        h_img, w_img, _ = img.shape
        target_tensor = np.zeros((0, 19))

        if source == 'WIDER':
            for face_data in info['raw_annotations']:
                annotation = self._process_wider_annotation(face_data)
                w_box = annotation[0, 2] - annotation[0, 0]
                h_box = annotation[0, 3] - annotation[0, 1]
                if w_box > 5 and h_box > 5:
                    target_tensor = np.append(target_tensor, annotation, axis=0)
        else:
            target_tensor = self._process_fer_file(info['txt_path'], w_img, h_img)

        return img, target_tensor

    def __getitem__(self, index):
        img, annotations = self.get_raw_data(index)

        if annotations.shape[0] == 0:
            if self.preproc is not None:
                img, annotations = self.preproc(img, annotations)
            return torch.from_numpy(img), annotations, index

        if self.preproc is not None:
            img, annotations = self.preproc(img, annotations)

        return torch.from_numpy(img), annotations, index

def dynamic_collate(batch):
    targets = []
    imgs = []
    indices = []
    
    for sample in batch:
        img, annot, idx = sample
        imgs.append(img)
        targets.append(torch.from_numpy(annot).float() if isinstance(annot, np.ndarray) else annot.float())
        indices.append(idx)
        
    return torch.stack(imgs, 0), targets, indices

def filter_valid_faces(targets, min_face_size=10.0):
    """
    Filtra as bounding boxes que sao muito pequenas para a rede detectar.
    targets: array numpy com shape (N, 19)
    """
    if targets.shape[0] == 0:
        return targets

    # Calcula a largura e altura da bounding box
    width = targets[:, 2] - targets[:, 0]
    height = targets[:, 3] - targets[:, 1]

    # Cria uma mascara booleana para os rostos que passam no limite minimo
    valid_mask = (width >= min_face_size) & (height >= min_face_size)

    # Retorna apenas as linhas do tensor onde a mascara for verdadeira
    valid_targets = targets[valid_mask]

    return valid_targets

class OfflineMosaicDataset(data.Dataset):
    """
    Carrega o dataset de mosaicos offline gerados previamente.
    Lê os arquivos .txt em formato YOLO/FER e converte as coordenadas
    normalizadas de volta para pixels relativos ao tamanho da imagem.
    """
    def __init__(self, offline_dir, preproc=None):
        self.preproc = preproc
        self.offline_dir = offline_dir
        self.img_info = []
        self._scan_directory()

    def _scan_directory(self):
        import os
        
        # Expande o '~' para o diretório home absoluto do seu usuário
        resolved_dir = os.path.expanduser(self.offline_dir)
        base_dir = Path(resolved_dir)
        
        # Debugs para rastrear o caminho
        print(f"[DEBUG] Caminho recebido do YAML: {self.offline_dir}")
        print(f"[DEBUG] Caminho real expandido: {base_dir}")

        if not base_dir.exists():
            print(f"[ERRO] A pasta expandida nao existe: {base_dir}")
            return

        # Busca os txts recursivamente
        txt_files = list(base_dir.rglob("*.txt"))
        print(f"[DEBUG] Foram encontrados {len(txt_files)} arquivos .txt")

        count = 0
        for txt_path in txt_files:
            base_path = txt_path.with_suffix('')
            img_path = None

            for ext in ['.jpg', '.jpeg', '.png']:
                temp_img = base_path.with_suffix(ext)
                if temp_img.exists():
                    img_path = str(temp_img)
                    break

            if img_path:
                self.img_info.append({
                    'img_path': img_path,
                    'txt_path': str(txt_path)
                })
                count += 1
            else:
                # Caso ache um txt isolado sem jpg correspondente
                print(f"[DEBUG] Imagem orfã, nao encontrada para o txt: {txt_path}")

        print(f"[Dataset Offline] Mapeamento concluído: {count} mosaicos encontrados.")
    

    def __len__(self):
        return len(self.img_info)

    def _process_annotation(self, txt_path, img_w, img_h):
        annotations_list = []

        with open(txt_path, 'r') as f:
            for line in f:
                face_data = [float(x) for x in line.strip().split()]
                if not face_data: continue

                annotation = np.zeros((1, 19))
                id_emocao = int(face_data[0])
                xc, yc, w_norm, h_norm = face_data[1:5]

                # Desnormaliza as dimensões e coordenadas YOLO para pixels
                w_px = w_norm * img_w
                h_px = h_norm * img_h
                x_min = (xc - w_norm/2) * img_w
                y_min = (yc - h_norm/2) * img_h

                annotation[0, 0] = x_min
                annotation[0, 1] = y_min
                annotation[0, 2] = x_min + w_px
                annotation[0, 3] = y_min + h_px

                # Desnormaliza os Landmarks
                if len(face_data) >= 15:
                    for i in range(5):
                        lm_x = face_data[5 + (i * 2)]
                        lm_y = face_data[6 + (i * 2)]

                        if lm_x > 0 and lm_y > 0:
                            annotation[0, 4 + (i * 2)] = lm_x * img_w
                            annotation[0, 5 + (i * 2)] = lm_y * img_h
                        else:
                            annotation[0, 4 + (i * 2)] = -1
                            annotation[0, 5 + (i * 2)] = -1

                # Restaura os ângulos de Pose
                if len(face_data) >= 18:
                     annotation[0, 14] = face_data[-3]
                     annotation[0, 15] = face_data[-2]
                     annotation[0, 16] = face_data[-1]
                else:
                     annotation[0, 14:17] = -999

                annotation[0, 17] = 1.0
                annotation[0, 18] = id_emocao

                if w_px > 5 and h_px > 5:
                    annotations_list.append(annotation)

        if len(annotations_list) > 0:
            return np.vstack(annotations_list)
        return np.zeros((0, 19))

    def __getitem__(self, index):
        info = self.img_info[index]
        img = cv2.imread(info['img_path'])

        if img is None:
            raise ValueError(f"Falha ao carregar a imagem offline: {info['img_path']}")

        h_img, w_img, _ = img.shape
        annotations = self._process_annotation(info['txt_path'], w_img, h_img)

        if self.preproc is not None:
            img, annotations = self.preproc(img, annotations)

        return torch.from_numpy(img), annotations, index


class OFSHardDataset(data.Dataset):
    """
    Dataset exclusivo para o Online Feedback Sampling.
    Carrega apenas imagens cujo rosto original máximo esteja dentro
    do intervalo configurado (ex: entre 12 e 40 pixels).
    """
    def __init__(self, txt_path, img_dir, min_size=12.0, max_size=40.0, preproc=None):
        self.preproc = preproc
        self.img_dir = img_dir
        self.img_info = []

        print(f"[OFS] Carregando imagens com rostos entre {min_size}px e {max_size}px...")
        self._filter_hard_faces(txt_path, min_size, max_size)

    def _filter_hard_faces(self, txt_path, min_size, max_size):
        with open(txt_path, 'r') as f:
            lines = f.readlines()

        idx = 0
        while idx < len(lines):
            line = lines[idx].strip()
            if not line:
                idx += 1
                continue

            if line.endswith('.jpg'):
                img_path = line
                idx += 1
                try:
                    num_faces = int(lines[idx].strip())
                except ValueError:
                    num_faces = 0
                idx += 1

                faces = []
                max_face_dim = 0.0

                lines_to_read = max(1, num_faces)
                for _ in range(lines_to_read):
                    box_line = lines[idx].strip()
                    if len(box_line) > 0:
                        parts = [float(x) for x in box_line.split()]
                        faces.append(parts)
                        if num_faces > 0 and len(parts) >= 4:
                            w, h = parts[2], parts[3]
                            current_max = max(w, h)
                            if current_max > max_face_dim:
                                max_face_dim = current_max
                    idx += 1

                # O Pulo do Gato: Só adiciona no dataset se o maior rosto estiver no intervalo alvo
                if min_size <= max_face_dim <= max_size:
                    self.img_info.append({
                        'img_path': img_path,
                        'raw_annotations': faces
                    })
            else:
                idx += 1

        print(f"[OFS] Dataset engatilhado com {len(self.img_info)} imagens difíceis")

    def __len__(self):
        return len(self.img_info)

    def get_raw_data(self, index):
        info = self.img_info[index]
        img_path = os.path.join(self.img_dir, info['img_path'])

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Falha ao carregar a imagem do OFS: {img_path}")

        target_tensor = np.zeros((0, 19))

        for face_data in info['raw_annotations']:
            # Estrutura base de 19 colunas preenchida com -1/-999
            annotation = np.zeros((1, 19))
            annotation[0, 0] = face_data[0]
            annotation[0, 1] = face_data[1]
            annotation[0, 2] = face_data[0] + face_data[2]
            annotation[0, 3] = face_data[1] + face_data[3]
            annotation[0, 4:14] = -1
            annotation[0, 14:17] = -999
            annotation[0, 17] = 1.0
            annotation[0, 18] = -1  # WIDER não tem FER

            w_box = annotation[0, 2] - annotation[0, 0]
            h_box = annotation[0, 3] - annotation[0, 1]
            if w_box > 5 and h_box > 5:
                target_tensor = np.append(target_tensor, annotation, axis=0)

        return img, target_tensor


class FERDataset(data.Dataset):
    """Dataset isolado para carregar apenas as imagens FER (Polo), separando train/test e extraindo Labels das pastas."""
    def __init__(self, base_dir, datasets, split, preproc=None):
        self.base_dir = base_dir
        self.datasets = datasets
        self.split = split
        self.preproc = preproc
        self.img_info = []
        self._scan_fer_directory()

    def _get_emotion_from_folder(self, folder_name, ds_name):
        """Mapeia o nome da pasta para o ID da emoção do Polo"""
        folder_name = str(folder_name).lower().strip()
        
        # Mapeamento oficial do RAF-DB passado por você
        if ds_name == 'RAF-DB':
            raf_map = {'1': 5, '2': 2, '3': 1, '4': 3, '5': 4, '6': 0, '7': 6}
            return raf_map.get(folder_name, -1)

        # Mapeamento por texto para BTFER7, KDEF, FER2013, e possível AffectNet nomeado
        name_map = {
            'angry': 0, 'anger': 0, 'raiva': 0,
            'disgust': 1, 'nojo': 1,
            'fear': 2, 'medo': 2,
            'happy': 3, 'happiness': 3, 'alegria': 3,
            'sad': 4, 'sadness': 4, 'tristeza': 4,
            'surprise': 5, 'surpresa': 5,
            'neutral': 6, 'neutro': 6
        }
        
        for key, val in name_map.items():
            if key in folder_name:
                return val
                
        # Fallback caso o AffectNet esteja usando números padrão e não texto
        if ds_name == 'AffectNet' and folder_name.isdigit():
            # Numeração padrão comum do AffectNet: 0: Neutral, 1: Happy, 2: Sad, 3: Surprise, 4: Fear, 5: Disgust, 6: Anger
            aff_map = {'0': 6, '1': 3, '2': 4, '3': 5, '4': 2, '5': 1, '6': 0}
            return aff_map.get(folder_name, -1)
            
        return -1

    def _scan_fer_directory(self):
        print(f"[FERDataset] Mapeando imagens para o split: {self.split.upper()}")
        count = 0
        for ds_name in self.datasets:
            # Lógica especial para datasets que só possuem a pasta 'test'
            if ds_name in ['BTFER7', 'KDEF']:
                target_dir = os.path.join(self.base_dir, ds_name, 'test')
            else:
                target_dir = os.path.join(self.base_dir, ds_name, self.split)
                
            if not os.path.exists(target_dir):
                print(f"  -> [AVISO] Pasta não encontrada: {target_dir}")
                continue
            
            import glob
            # Pega todos os TXTs e ORDENA para garantir que o split (20/80) seja determinístico e igual toda vez
            raw_txt_files = sorted(glob.glob(os.path.join(target_dir, '**/*.txt'), recursive=True))
            
            # Filtra arquivos inuteis
            txt_files = [f for f in raw_txt_files if os.path.basename(f) not in ['classes.txt', 'readme.txt', 'README.txt']]

            # Lógica de Partição (20% Train / 80% Test) para BTFER7 e KDEF
            if ds_name in ['BTFER7', 'KDEF']:
                folder_groups = {}
                for txt_path in txt_files:
                    parent = os.path.basename(os.path.dirname(txt_path))
                    if parent not in folder_groups: folder_groups[parent] = []
                    folder_groups[parent].append(txt_path)
                
                filtered_txts = []
                for parent, files in folder_groups.items():
                    split_idx = int(len(files) * 0.2) # 20%
                    if self.split == 'train':
                        filtered_txts.extend(files[:split_idx])
                    else:
                        filtered_txts.extend(files[split_idx:])
                txt_files = filtered_txts
                print(f"  -> [{ds_name}] Split dinâmico aplicado. Imagens retidas para {self.split}: {len(txt_files)}")

            for txt_path in txt_files:
                base_path = os.path.splitext(txt_path)[0]
                img_path = None
                for ext in ['.jpg', '.jpeg', '.png']:
                    if os.path.exists(base_path + ext):
                        img_path = base_path + ext
                        break
                        
                if not img_path and base_path.endswith('_ouro'):
                    base_path_clean = base_path[:-5]
                    for ext in ['.jpg', '.jpeg', '.png']:
                        if os.path.exists(base_path_clean + ext):
                            img_path = base_path_clean + ext
                            break
                            
                if img_path:
                    # Extrai a emoção da pasta mãe do arquivo
                    parent_dir_name = os.path.basename(os.path.dirname(txt_path))
                    true_emotion_id = self._get_emotion_from_folder(parent_dir_name, ds_name)
                    
                    if true_emotion_id != -1:
                        self.img_info.append({
                            'img_path': img_path,
                            'txt_path': txt_path,
                            'true_emotion_id': true_emotion_id # Salva a emoção correta
                        })
                        count += 1
                        
        print(f"[FERDataset] Total de {count} imagens prontas e mapeadas corretamente.")

    def __len__(self):
        return len(self.img_info)

    def _process_fer_file(self, txt_path, img_w, img_h, true_emotion_id):
        annotations_list = []
        with open(txt_path, 'r') as f:
            for line in f:
                face_data = [float(x) for x in line.strip().split()]
                if not face_data: continue
                
                annotation = np.zeros((1, 19))
                # Ignoramos o face_data[0] (que é classe YOLO) e usamos a emoção da pasta
                xc, yc, w_norm, h_norm = face_data[1:5]
                
                w_px = w_norm * img_w
                h_px = h_norm * img_h
                x_min = (xc - w_norm/2) * img_w
                y_min = (yc - h_norm/2) * img_h
                
                annotation[0, 0] = x_min
                annotation[0, 1] = y_min
                annotation[0, 2] = x_min + w_px
                annotation[0, 3] = y_min + h_px

                if len(face_data) >= 15: 
                    for i in range(5):
                        lm_x = face_data[5 + (i * 2)]
                        lm_y = face_data[6 + (i * 2)]
                        if lm_x > 0 and lm_y > 0: 
                            annotation[0, 4 + (i * 2)] = lm_x * img_w
                            annotation[0, 5 + (i * 2)] = lm_y * img_h
                        else:
                            annotation[0, 4 + (i * 2)] = -1
                            annotation[0, 5 + (i * 2)] = -1

                if len(face_data) >= 18:
                     annotation[0, 14:17] = face_data[-3:]
                else:
                     annotation[0, 14:17] = -999
                     
                annotation[0, 17] = 1.0 
                annotation[0, 18] = true_emotion_id # Aplica a emoção extraída da pasta

                if w_px > 5 and h_px > 5:
                    annotations_list.append(annotation)
                    
        return np.vstack(annotations_list) if annotations_list else np.zeros((0, 19))

    def get_raw_data(self, index):
        info = self.img_info[index]
        img = cv2.imread(info['img_path'])
        if img is None:
            raise ValueError(f"Falha ao carregar a imagem: {info['img_path']}")
            
        h_img, w_img, _ = img.shape
        target_tensor = self._process_fer_file(info['txt_path'], w_img, h_img, info['true_emotion_id'])
        return img, target_tensor

