from __future__ import print_function
import os
import sys
import yaml
import argparse
import time
from math import cos, sin

import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

base_dir = os.path.dirname(__file__)
models_src_path = os.path.abspath(os.path.join(base_dir, '..', '..', 'MODELS_SRC'))
mosaic_path = os.path.join(models_src_path, 'MOSAIC')

for p in [models_src_path, mosaic_path]:
    if p not in sys.path:
        sys.path.append(p)


from MOS_ORIGINAL.config.config import cfg_mos_m, cfg_mos_s
from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms
from MOS_ORIGINAL.utils.box_utils import decode, decode_landm
from mosaic_utils.MOS import MOS

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

FER_MAP = {
    0: "Neutro",
    1: "Feliz",
    2: "Triste",
    3: "Surpresa",
    4: "Medo",
    5: "Nojo",
    6: "Raiva"
}

def parse_args():
    parser = argparse.ArgumentParser(description='Test MOSAIC Video')
    parser.add_argument('--config', type=str, default='config.yaml', help='Caminho para o arquivo yaml de configuracao')
    return parser.parse_args()

class ConfigArgs:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, str) and value.startswith('~'):
                setattr(self, key, os.path.expanduser(value))
            else:
                setattr(self, key, value)

def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print('Missing keys:{}'.format(len(missing_keys)))
    print('Unused checkpoint keys:{}'.format(len(unused_pretrained_keys)))
    print('Used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True

def remove_prefix(state_dict, prefix):
    print('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}

def load_model(model, pretrained_path, load_to_cpu):
    print('Loading pretrained model from {}'.format(pretrained_path))
    if load_to_cpu:
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
    else:
        device = torch.cuda.current_device()
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
    if "model_state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['model_state_dict'], 'module.')
    elif "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size = 100):
    pitch = pitch * np.pi / 180
    yaw = -(yaw * np.pi / 180)
    roll = roll * np.pi / 180

    if tdx != None and tdy != None:
        tdx = tdx
        tdy = tdy
    else:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy

    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy

    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    cv2.line(img, (int(tdx), int(tdy)), (int(x1),int(y1)),(0,0,255),3)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2),int(y2)),(0,255,0),3)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3),int(y3)),(255,0,0),4)

    return img


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    
    args_cli = parse_args()
    
    print(f"[Sistema] Lendo configurações de: {args_cli.config}")
    with open(args_cli.config, 'r') as file:
        config_yaml = yaml.safe_load(file)
        
    args = ConfigArgs(config_yaml['inference'])
    print(f"[Sistema] Modelo alvo do YAML: {args.trained_model}")
    print(f"[Sistema] Confiança mínima: {args.confidence_threshold}")

    cfg = None    
    net = None

    if args.network == "cfg_mos_m":
        cfg = cfg_mos_m
    elif args.network == "cfg_mos_s":
        cfg = cfg_mos_s

    net = MOS(cfg=cfg, phase='test')
    net = load_model(net, args.trained_model, args.cpu)
    net.eval()
    print('Finished loading model.')
    
    cudnn.benchmark = True
    device = torch.device("cpu" if args.cpu else "cuda")
    net = net.to(device)

    print(f"Lendo vídeo de: {args.input_video}")
    capture = cv2.VideoCapture(args.input_video)
    
    os.makedirs(os.path.dirname(args.output_video), exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    print(f"Salvando resultado em: {args.output_video}")
    out = cv2.VideoWriter(args.output_video, fourcc, 60.0, (int(capture.get(3)), int(capture.get(4))))

    while (True):
        ref, frame = capture.read()
        if not ref:
            break

        img_raw = frame
        img = np.float32(img_raw)
        im_height, im_width, _ = img.shape

        target_size = args.long_side
        max_size = args.long_side
        im_shape = img.shape
        im_size_min = np.min(im_shape[0:2])
        im_size_max = np.max(im_shape[0:2])
        resize = float(target_size) / float(im_size_min)
        if np.round(resize * im_size_max) > max_size:
            resize = float(max_size) / float(im_size_max)
        if args.origin_size:
            resize = 1

        if resize != 1:
            img = cv2.resize(img, None, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)

        img_rgb = img_raw.copy()

        scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
        img -= (104, 117, 123)
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).unsqueeze(0)
        img = img.to(device)
        scale = scale.to(device)

        tic = time.time()
        loc, conf, landms, head_cls_y, head_cls_p, head_cls_r, fer_preds = net(img) 
        tic1 = time.time() - tic

        head_cls_y = head_cls_y.squeeze(0)
        head_cls_p = head_cls_p.squeeze(0)
        head_cls_r = head_cls_r.squeeze(0)
        
        idx_tensor = [idx for idx in range(66)]
        idx_tensor = torch.FloatTensor(idx_tensor).to(device)

        head_cls_y = torch.sum(head_cls_y * idx_tensor, 1).to(device) * 3 - 99
        head_cls_p = torch.sum(head_cls_p * idx_tensor, 1).to(device) * 3 - 99
        head_cls_r = torch.sum(head_cls_r * idx_tensor, 1).to(device) * 3 - 99

        priorbox = PriorBox(cfg, image_size=(im_height, im_width))
        priors = priorbox.forward()
        priors = priors.to(device)
        prior_data = priors.data
        boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
        boxes = boxes * scale / resize
        boxes = boxes.cpu().numpy()
        
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, im_width)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, im_height)

        scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
        fer_preds = fer_preds.squeeze(0).data.cpu().numpy()

        inds = np.where(scores > args.confidence_threshold)[0]
        landms = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])

        head_cls_y = head_cls_y.cpu().numpy()
        head_cls_p = head_cls_p.cpu().numpy()
        head_cls_r = head_cls_r.cpu().numpy()

        scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                               img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                               img.shape[3], img.shape[2]])
        scale1 = scale1.to(device)
        landms = landms * scale1 / resize
        landms = landms.cpu().numpy()

        boxes = boxes[inds]
        landms = landms[inds]
        scores = scores[inds]
        head_cls_y = head_cls_y[inds]
        head_cls_p = head_cls_p[inds]
        head_cls_r = head_cls_r[inds]
        fer_preds = fer_preds[inds]

        order = scores.argsort()[::-1][:args.top_k]
        boxes = boxes[order]
        landms = landms[order]
        scores = scores[order]
        head_cls_y = head_cls_y[order]
        head_cls_p = head_cls_p[order]
        head_cls_r = head_cls_r[order]
        fer_preds = fer_preds[order]

        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = py_cpu_nms(dets, args.nms_threshold)
        dets = dets[keep, :]
        landms = landms[keep]
        yaw_predicted = head_cls_y[keep]
        pitch_predicted = head_cls_p[keep]
        roll_predicted = head_cls_r[keep]
        fer_predicted = fer_preds[keep]

        dets = dets[:args.keep_top_k, :]
        landms = landms[:args.keep_top_k, :]
        yaw_predicted = yaw_predicted[:args.keep_top_k]
        pitch_predicted = pitch_predicted[:args.keep_top_k]
        roll_predicted = roll_predicted[:args.keep_top_k]
        fer_predicted = fer_predicted[:args.keep_top_k]

        dets = np.concatenate((dets, landms), axis=1)
        
        if len(fer_predicted) > 0:
            best_fer_ids = np.argmax(fer_predicted, axis=1)
        else:
            best_fer_ids = []

        for i in range(len(dets)):
            b = dets[i]
            if b[4] < args.vis_thres:
                continue
            
            if not np.isfinite(b).all():
                print("Termo Infinito ignorado.")
                continue

            x1 = max(0, min(im_width, int(b[0])))
            y1 = max(0, min(im_height, int(b[1])))
            x2 = max(0, min(im_width, int(b[2])))
            y2 = max(0, min(im_height, int(b[3])))

            cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            text_pose = "yaw:" + str(int(yaw_predicted[i])) 
            cv2.putText(img_rgb, text_pose, (x1 - 10, y1 - 25),
                        cv2.FONT_HERSHEY_TRIPLEX, 0.6, (255, 0, 255))
            
            emotion_name = FER_MAP.get(best_fer_ids[i], "Unknown")
            cv2.putText(img_rgb, f"{emotion_name}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 255, 255), 2)

            fps_text = "FPS: " + str(int(1 / tic1))
            cv2.putText(img_rgb, fps_text, (20, 40),
                        cv2.FONT_HERSHEY_TRIPLEX, 0.6, (0, 255, 0))

            lms = []
            for j in range(5):
                lx = max(0, min(im_width, int(b[5 + j*2])))
                ly = max(0, min(im_height, int(b[6 + j*2])))
                lms.append((lx, ly))

            cv2.circle(img_rgb, lms[0], 1, (0, 0, 255), 4)
            cv2.circle(img_rgb, lms[1], 1, (0, 255, 255), 4)
            cv2.circle(img_rgb, lms[2], 1, (255, 0, 255), 4)
            cv2.circle(img_rgb, lms[3], 1, (0, 255, 0), 4)
            cv2.circle(img_rgb, lms[4], 1, (255, 0, 0), 4)
            
            draw_axis(img_rgb, int(yaw_predicted[i]), int(pitch_predicted[i]), int(roll_predicted[i]), 
                      tdx=lms[2][0], tdy=lms[2][1], size=30)

        out.write(img_rgb)
        
    capture.release()
    out.release()
    print("Processamento concluído")
