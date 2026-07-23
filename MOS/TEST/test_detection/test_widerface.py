from __future__ import print_function
import os
import sys
import yaml
import time
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import numpy as np
import math
import cv2
import torch.multiprocessing as mp

# --- INJEÇÃO DE CAMINHOS ---
base_dir = os.path.dirname(__file__)
models_src_path = os.path.abspath(os.path.join(base_dir, '..', '..', 'MODELS_SRC'))
mosaic_path = os.path.join(models_src_path, 'MOSAIC')

for p in [models_src_path, mosaic_path]:
    if p not in sys.path:
        sys.path.append(p)

import MOS_ORIGINAL
mos_real_path = list(MOS_ORIGINAL.__path__)[0] if hasattr(MOS_ORIGINAL, '__path__') else os.path.dirname(MOS_ORIGINAL.__file__)
if mos_real_path not in sys.path:
    sys.path.append(mos_real_path)

from MOS_ORIGINAL.config.config import cfg_mos_m, cfg_mos_s
from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
from MOS_ORIGINAL.models.MOS import MOS
from MOS_ORIGINAL.utils.box_utils import decode

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

class ConfigArgs:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, str) and value.startswith('~'):
                setattr(self, key, os.path.expanduser(value))
            else:
                setattr(self, key, value)

try:
    with open('config.yaml', 'r') as file:
        config_yaml = yaml.safe_load(file)
    args = ConfigArgs(config_yaml['test'])
except FileNotFoundError:
    print("[ERRO] Arquivo 'config.yaml' não encontrado! Certifique-se de criá-lo no diretório de execução.")
    sys.exit(1)
except KeyError:
    print("[ERRO] Chave 'test' não encontrada no 'config.yaml'. Adicione as configurações de teste nessa chave.")
    sys.exit(1)


def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    missing_keys = model_keys - ckpt_keys
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True

def remove_prefix(state_dict, prefix):
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}

def load_model(model, pretrained_path, device):
    pretrained_dict = torch.load(pretrained_path, map_location=device)
    
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    elif "model_state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['model_state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
        
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

def bbox_vote(det):
    order = det[:, 4].ravel().argsort()[::-1]
    det = det[order, :]
    dets = None
    
    while det.shape[0] > 0:
        area = (det[:, 2] - det[:, 0] + 1) * (det[:, 3] - det[:, 1] + 1)
        xx1 = np.maximum(det[0, 0], det[:, 0])
        yy1 = np.maximum(det[0, 1], det[:, 1])
        xx2 = np.minimum(det[0, 2], det[:, 2])
        yy2 = np.minimum(det[0, 3], det[:, 3])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        o = inter / (area[0] + area[:] - inter)

        merge_index = np.where(o >= 0.3)[0]
        det_accu = det[merge_index, :]
        det = np.delete(det, merge_index, 0)

        if merge_index.shape[0] <= 1:
            continue
            
        det_accu[:, 0:4] = det_accu[:, 0:4] * np.tile(det_accu[:, -1:], (1, 4))
        max_score = np.max(det_accu[:, 4])
        det_accu_sum = np.zeros((1, 5))
        det_accu_sum[:, 0:4] = np.sum(det_accu[:, 0:4], axis=0) / np.sum(det_accu[:, -1:])
        det_accu_sum[:, 4] = max_score
        
        if dets is None:
            dets = det_accu_sum
        else:
            dets = np.row_stack((dets, det_accu_sum))

    if dets is None:
        return np.empty((0, 5))
        
    dets = dets[0:750, :]
    return dets


def process_chunk(worker_id, image_list, args_dict, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() and not args_dict['cpu'] else "cpu")
    
    net = MOS(cfg=cfg, phase='test')
    net = load_model(net, args_dict['trained_model'], device)
    net.eval()
    cudnn.benchmark = True
    net = net.to(device)

    rgb_mean = torch.tensor([104.0, 117.0, 123.0], device=device).view(1, 3, 1, 1)
    flip_test = True
    num_images = len(image_list)

    print(f"[Worker {worker_id}] Iniciado. Processando {num_images} imagens...", flush=True)

    for i, img_name in enumerate(image_list):
        image_path = os.path.join(args_dict['dataset_folder'], img_name)
        img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_raw is None: 
            continue
        
        im_shape = img_raw.shape
        img_tensor = torch.from_numpy(img_raw).float().to(device)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
        img_tensor -= rgb_mean

        scale_list = [500, 800, 1100, 1400, 1700]
        target_size = 800
        max_size = 1200
        im_size_min, im_size_max = np.min(im_shape[0:2]), np.max(im_shape[0:2])
        im_scale = float(target_size) / float(im_size_min)
        if np.round(im_scale * im_size_max) > max_size:
            im_scale = float(max_size) / float(im_size_max)
        scales = [float(scale) / target_size * im_scale for scale in scale_list]
        
        list_all = []

        for resize in scales:
            img_resized = F.interpolate(img_tensor, scale_factor=resize, mode='bilinear', align_corners=False)
            im_height, im_width = img_resized.shape[2:]

            loc, conf, landms, head_cls_y, head_cls_p, head_cls_r = net(img_resized)
            
            priorbox = PriorBox(cfg, image_size=(im_height, im_width))
            priors = priorbox.forward().to(device)
            prior_data = priors.data
            scale = torch.Tensor([im_width, im_height, im_width, im_height]).to(device)

            boxes_orig = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
            boxes_orig = (boxes_orig * scale / resize).cpu().numpy()
            scores_orig = conf.squeeze(0).data.cpu().numpy()[:, 1]
            
            inds_orig = np.where(scores_orig > args_dict['confidence_threshold'])[0]
            if len(inds_orig) > 0:
                dets_orig = np.hstack((boxes_orig[inds_orig], scores_orig[inds_orig, np.newaxis])).astype(np.float32, copy=False)
                list_all.extend(dets_orig.tolist())

            if flip_test:
                img_flipped = torch.flip(img_resized, dims=[3])
                loc_f, conf_f, _, _, _, _ = net(img_flipped)
                
                boxes_flip = decode(loc_f.data.squeeze(0), prior_data, cfg['variance'])
                boxes_flip = boxes_flip * scale
                
                oldx1 = boxes_flip[:, 0].clone()
                oldx2 = boxes_flip[:, 2].clone()
                boxes_flip[:, 0] = im_width - oldx2 - 1
                boxes_flip[:, 2] = im_width - oldx1 - 1
                
                boxes_flip = (boxes_flip / resize).cpu().numpy()
                scores_flip = conf_f.squeeze(0).data.cpu().numpy()[:, 1]
                
                inds_flip = np.where(scores_flip > args_dict['confidence_threshold'])[0]
                if len(inds_flip) > 0:
                    dets_flip = np.hstack((boxes_flip[inds_flip], scores_flip[inds_flip, np.newaxis])).astype(np.float32, copy=False)
                    list_all.extend(dets_flip.tolist())

        dets = np.array(list_all)

        if dets.shape[0] > 1:
            order = dets[:, 4].argsort()[::-1]
            dets = dets[order]
            
            if dets.shape[0] > args_dict['top_k']:
                dets = dets[:args_dict['top_k']]

            dets = bbox_vote(dets)

        save_name = os.path.join(args_dict['save_folder'], img_name[:-4] + ".txt")
        dirname = os.path.dirname(save_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname, exist_ok=True) 
            
        with open(save_name, "w") as fd:
            fd.write(os.path.basename(save_name)[:-4] + "\n")
            fd.write(str(len(dets)) + "\n")
            for box in dets:
                x, y = int(box[0]), int(box[1])
                w, h = int(box[2]) - x, int(box[3]) - y
                fd.write(f"{x} {y} {w} {h} {box[4]:.4f} \n")

        if (i + 1) % 25 == 0 or (i + 1) == num_images:
            print(f"[Worker {worker_id}] Progresso: {i + 1}/{num_images} imagens concluídas.", flush=True)

    print(f"[Worker {worker_id}] FINALIZADO!", flush=True)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    
    torch.set_grad_enabled(False)
    cfg = cfg_mos_m if args.network == "cfg_mos_m" else cfg_mos_s

    dataset_dir = os.path.dirname(args.dataset_folder.rstrip('/'))
    testset_list = os.path.join(dataset_dir, "wider_val.txt")

    print("\n" + "="*60)
    print("INICIANDO AVALIAÇÃO MULTIPROCESSADA DO WIDER FACE")
    print(f"Workers configurados: {args.workers}")
    print("="*60 + "\n")

    if os.path.exists(testset_list):
        with open(testset_list, 'r') as fr:
            lines = fr.readlines()
            test_dataset = [line.strip() for line in lines if line.strip().endswith('.jpg')]
    else:
        test_dataset = []
        for root, _, files in os.walk(args.dataset_folder):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    rel_path = os.path.relpath(os.path.join(root, file), args.dataset_folder)
                    test_dataset.append(rel_path)
        test_dataset.sort()

    num_images = len(test_dataset)
    if num_images == 0:
        print("Nenhuma imagem encontrada. Encerrando.")
        exit()

    chunk_size = math.ceil(num_images / args.workers)
    chunks = [test_dataset[i:i + chunk_size] for i in range(0, num_images, chunk_size)]
    
    args_dict = vars(args) 

    processes = []
    for worker_id, chunk in enumerate(chunks):
        p = mp.Process(target=process_chunk, args=(worker_id, chunk, args_dict, cfg))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("\n" + "="*60)
    print("TODAS AS IMAGENS PROCESSADAS E SALVAS")
    print("="*60 + "\n")
