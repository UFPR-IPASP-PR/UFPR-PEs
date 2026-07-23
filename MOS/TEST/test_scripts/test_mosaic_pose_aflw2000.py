from __future__ import print_function
import os
import sys
import scipy.io as sio
import argparse
import torch
import torch.backends.cudnn as cudnn
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
models_src_path = os.path.abspath(os.path.join(current_dir, "../../MODELS_SRC"))
mosaic_path = os.path.join(models_src_path, "MOSAIC")

if models_src_path not in sys.path:
    sys.path.append(models_src_path)
if mosaic_path not in sys.path:
    sys.path.append(mosaic_path)

# importei as configs do MOS original
# from data import cfg_mnet, cfg_re50,cfg_mobilenetv2
from MOS_ORIGINAL.config.config import cfg_mos_s, cfg_mos_m

from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms

import cv2

# importei a classe do mosaic
# from models.retinaface_mbv2 import RetinaFace
from mosaic_utils.MOS import MOS

import math
from math import cos, sin

from MOS_ORIGINAL.utils.box_utils import decode, decode_landm
from MOS_ORIGINAL.utils.timer import Timer

import torch.nn.functional as F
import matplotlib.cm
import copy

# from utils_render.renderer import Renderer
# from utils_render.image_operations import expand_bbox_rectangle
# from utils_render.pose_operations import get_pose
# from scipy.spatial.transform import Rotation
# from matplotlib import pyplot as plt
# import utils1

parser = argparse.ArgumentParser(description='Test')
####/home/lyp/paper_experiments/pre_data/train_300wlp/加入全部数据/1/Resnet50_epoch_22.pth  300wlp
####/home/lyp/paper_experiments/pre_data/train_300wlp/train_aflw/Resnet50_epoch_46.pth
parser.add_argument('-m', '--trained_model',
                    default='../../MODELS_SRC/MOSAIC/weights/MOSAIC6/MOS_mos_s_latest.pth',
                    type=str, help='Trained state_dict file path to open')
parser.add_argument('--network', default='shuffle_0.5', help='Backbone network mobile0.25 or slim or RFB')
parser.add_argument('--origin_size', default=True, type=str, help='Whether use origin image size to evaluate')
parser.add_argument('--long_side', default=840, help='when origin_size is false, long_side is scaled size(320 or 640 for long side)')
parser.add_argument('--save_folder', default='./widerface_evaluate/widerface_txt/', type=str, help='Dir to save txt results')
parser.add_argument('--cpu', action="store_true", default=True, help='Use cpu inference')
parser.add_argument('--confidence_threshold', default=0.4, type=float, help='confidence_threshold')
parser.add_argument('--top_k', default=5000, type=int, help='top_k')
parser.add_argument('--nms_threshold', default=0.4, type=float, help='nms_threshold')
parser.add_argument('--keep_top_k', default=750, type=int, help='keep_top_k')
parser.add_argument('--save_image', action="store_true", default=True, help='show detection results')
parser.add_argument('--vis_thres', default=0.2, type=float, help='visualization_threshold')
args = parser.parse_args()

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
    ''' Old style model is stored with all names of parameters sharing common prefix 'module.' '''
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
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model

def get_ypr_from_mat(mat_path):
    
    mat_contents = sio.loadmat(mat_path)
    pose_para = mat_contents['Pose_Para'][0]

    return pose_para[:3]

def get_landmarks_from_mat(mat_path):
    """
    Extrai e converte os landmarks para o formato de 5 pontos (x, y).
    Prioriza 'pt3d_68' no AFLW2000 para evitar pontos inconsistentes no 'pt2d'.
    """
    mat_contents = sio.loadmat(mat_path)
    
    # Priorizamos 'pt3d_68' pois os pontos 'pt2d' nativos do AFLW2000 
    # são conhecidos por terem tamanhos inconsistentes (ex: 23 pontos).
    if 'pt3d_68' in mat_contents:
        # Pega apenas as duas primeiras linhas (x e y), ignorando o eixo z
        pt = mat_contents['pt3d_68'][:2, :] 
    elif 'pt2d' in mat_contents:
        pt = mat_contents['pt2d']
    else:
        raise KeyError(f"Nenhuma chave de landmark válida foi encontrada no arquivo: {mat_path}")
    
    # Garante que o shape final seja (2, N)
    if pt.shape[0] != 2:
        pt = pt.T
        
    num_points = pt.shape[1]
    
    if num_points == 68:
        # Formato 68 pontos (AFLW2000 / 300W)
        le = np.mean(pt[:, 36:42], axis=1)  # Média dos pontos do olho esquerdo
        re = np.mean(pt[:, 42:48], axis=1)  # Média dos pontos do olho direito
        nose = pt[:, 33]                    # Ponta do nariz
        lm = pt[:, 48]                      # Canto esquerdo da boca
        rm = pt[:, 54]                      # Canto direito da boca
        
    elif num_points == 21:
        # Formato 21 pontos padrão do AFLW
        le = pt[:, 7]   # Centro do olho esquerdo
        re = pt[:, 10]  # Centro do olho direito
        nose = pt[:, 14] # Centro do nariz
        lm = pt[:, 17]  # Canto esquerdo da boca
        rm = pt[:, 19]  # Canto direito da boca
        
    else:
        # Se cair aqui, a imagem não tem 'pt3d_68' e o 'pt2d' está quebrado.
        raise ValueError(f"Formato inconsistente: {num_points} pontos no arquivo {mat_path}.")
    
    # Retorna os 5 landmarks extraídos
    return np.array([le, re, nose, lm, rm])

def calculate_nme(pred_landmarks, gt_landmarks, box):
    """
    Calcula o Normalized Mean Error (NME) geral e por ponto.
    """
    pred = pred_landmarks.reshape(5, 2)
    
    w = box[2] - box[0]
    h = box[3] - box[1]
    norm_factor = np.sqrt(w * h)
    
    # Calcula a distância Euclidiana para cada um dos 5 pontos
    distances = np.linalg.norm(pred - gt_landmarks, axis=1)
    
    # NME isolado de cada ponto
    nme_points = distances / norm_factor
    
    # NME médio total
    nme_overall = np.mean(nme_points)
    
    return nme_overall, nme_points

if __name__ == '__main__':
    ## 1 reneder init


    torch.set_grad_enabled(False)

    cfg = cfg_mos_s
    net = MOS(cfg=cfg, phase='test')

    # cfg = cfg_mobilenetv2
    # net = RetinaFace(cfg=cfg, phase='test')

    ##################################################
    # 1 read the pose test model
    home_dir = os.path.expanduser("~")
    base_aflw_dir = os.path.join(home_dir, "face_rec_pep/sibgrapi2026/shared_face_rec_pep/AFLW2000")
        

    picture_path = os.listdir(base_aflw_dir)
    model_testings = [args.trained_model]
    f_pose = open("./pose_result.txt", "a+")
    f_land = open("./landmark_result.txt", "a+")
    f_undetected_pose = open("./undetected_pose.txt", "a+")
    f_undetected_land = open("./undetected_landmark.txt", "a+")
    for pose_model_path in model_testings:
        ## load the model
        model_name = os.path.basename(pose_model_path)
        net = load_model(net, pose_model_path, args.cpu)
        net.eval()
        print('Finished loading model!')
        # print(net)
        cudnn.benchmark = True
        # device = torch.device("cpu" if args.cpu else "cuda")
        device = torch.device("cuda")
        net = net.to(device)
        flag = True
        padding=False
        ## read the image
        image_list=[300,350,400,450,500,550,600,640,800]
        for index in range(len(image_list)):
            resize_width=image_list[index]
            if image_list[index]==800:
                padding=True
            # initial parameter
            all_pitch_error = 0
            all_yaw_error = 0
            all_roll_error = 0
            all_nme = 0
            all_nme_le = 0  # Olho esquerdo
            all_nme_re = 0  # Olho direito
            all_nme_nose = 0 # Nariz
            all_nme_lm = 0  # Boca esquerda
            all_nme_rm = 0  # Boca direita
            real_p = 0
            real_y = 0
            real_r = 0
            real_number = 0
            zero_detect=0
            for img_idx in range(len(picture_path)):
                picture_name = picture_path[img_idx]
                
                if not picture_name.endswith('.jpg'):
                    continue

                image_path = os.path.join(base_aflw_dir, picture_name)

                img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
                matname = picture_name.split('.')[0] + ".mat"
                # show image
                mat_path = os.path.join(base_aflw_dir, matname)

                img = np.float32(img_raw)
                # testing scale
                target_size = args.long_side
                max_size = args.long_side
                im_shape = img.shape
                im_size_min = np.min(im_shape[0:2])
                im_size_max = np.max(im_shape[0:2])


                # prevent bigger axis from being more than max_size:
                # if np.round(resize * im_size_max) > max_size:
                #     resize = float(max_size) / float(im_size_max)
                # if args.origin_size:
                #     resize = 1
                #
                # if resize != 1:
                #     img = cv2.resize(img, None, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
                if padding==False:
                    img = cv2.resize(img, (resize_width,resize_width))
                    resize = float(resize_width) / float(im_size_min)
                else:
                    mask1 = np.zeros((640, 640,3), dtype=np.float32) ## get a black mask
                    mask1[95:95+450,95:95+450]=img
                    img=mask1
                    resize = 1
                #cv2.imwrite("./the_black_image.jpg",img)
                img_rgb=img.copy()
                im_height, im_width, _ = img.shape
                #print(im_height,im_width)

                scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
                img -= (104, 117, 123)
                img = img.transpose(2, 0, 1)
                img = torch.from_numpy(img).unsqueeze(0)
                img = img.to(device)
                scale = scale.to(device)


                loc, conf, landms, head_cls_y, head_cls_p, head_cls_r, _ = net(img)  # forward pass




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
                scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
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

                if padding == True:
                    # Subtrai o offset de 95px das Bounding Boxes (x_min, y_min, x_max, y_max)
                    boxes[:, [0, 2]] -= 95
                    boxes[:, [1, 3]] -= 95
                    
                    # Subtrai o offset de 95px de todos os 5 Landmarks (x, y)
                    landms[:, 0::2] -= 95 # Todas as coordenadas X
                    landms[:, 1::2] -= 95 # Todas as coordenadas Y

                # ignore low scores
                inds = np.where(scores > args.confidence_threshold)[0]
                boxes = boxes[inds]
                landms = landms[inds]
                scores = scores[inds]
                head_cls_y = head_cls_y[inds]
                head_cls_p = head_cls_p[inds]
                head_cls_r = head_cls_r[inds]

                # keep top-K before NMS
                order = scores.argsort()[::-1][:args.top_k]
                boxes = boxes[order]
                landms = landms[order]
                scores = scores[order]
                head_cls_y = head_cls_y[order]
                head_cls_p = head_cls_p[order]
                head_cls_r = head_cls_r[order]
                idx_tensor = [idx for idx in range(66)]
                idx_tensor = np.array(idx_tensor)

                # do NMS
                dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
                keep = py_cpu_nms(dets, args.nms_threshold)
                # keep = nms(dets, args.nms_threshold,force_cpu=args.cpu)
                dets = dets[keep, :]
                landms = landms[keep]
                yaw_predicted = head_cls_y[keep]
                pitch_predicted = head_cls_p[keep]
                roll_predicted = head_cls_r[keep]

                dets = dets[:args.keep_top_k, :]
                landms = landms[:args.keep_top_k, :]
                yaw_predicted = yaw_predicted[:args.keep_top_k]
                pitch_predicted = pitch_predicted[:args.keep_top_k]
                roll_predicted = roll_predicted[:args.keep_top_k]

                dets = np.concatenate((dets, landms), axis=1)


                ## show the pose
                # We get the pose in radians
                pose = get_ypr_from_mat(mat_path)
                # And convert to degrees.
                pitch = pose[0] * 180 / np.pi
                yaw = pose[1] * 180 / np.pi
                roll = pose[2] * 180 / np.pi
                cont_labels = np.array([yaw, pitch, roll])

                gt_landmarks = get_landmarks_from_mat(mat_path)

                if np.max(cont_labels) > 99.0 or np.min(cont_labels) < -99.0:
                    zero_detect += 1
                    f_undetected_pose.write(image_path + "\n")
                    continue
                real_i=0
                sss=0
                ss_id=0
                if (len(dets)==0):
                    zero_detect+=1
                    print("img is not detect",image_path)
                    f_undetected_pose.write(image_path + "\n")
                    f_undetected_land.write(image_path + "\n")
                    continue

                # if len(dets)!=1:
                #     continue

                for ii in range(len(dets)):
                    b = dets[ii]
                    w=b[2]-b[0]
                    h=b[3]-b[1]
                    s_temp=w*h
                    if (s_temp>sss):
                        sss=s_temp
                        ss_id=ii




                real_i=ss_id
                # if len(dets)!=1:
                #     continue

                best_pred_landmarks = dets[real_i][5:15]
                best_box = dets[real_i][0:4]
                
                nme, nme_points = calculate_nme(best_pred_landmarks, gt_landmarks, best_box)
                all_nme += nme
                all_nme_le += nme_points[0]
                all_nme_re += nme_points[1]
                all_nme_nose += nme_points[2]
                all_nme_lm += nme_points[3]
                all_nme_rm += nme_points[4]

                yaw_p=yaw_predicted[real_i]
                pitch_p=pitch_predicted[real_i]
                roll_p=roll_predicted[real_i]

                pitch_error = 0
                yaw_error = 0
                roll_error = 0

                pitch_error = np.abs(pitch - pitch_p)
                all_pitch_error += pitch_error
                real_p += 1

                yaw_error = np.abs(yaw - yaw_p)
                all_yaw_error += yaw_error

                roll_error = np.abs(roll -roll_p)
                all_roll_error += roll_error


            if real_p > 0:
                avg_nme = (all_nme / real_p) * 100
                avg_le = (all_nme_le / real_p) * 100
                avg_re = (all_nme_re / real_p) * 100
                avg_nose = (all_nme_nose / real_p) * 100
                avg_lm = (all_nme_lm / real_p) * 100
                avg_rm = (all_nme_rm / real_p) * 100
                mae_pose = (all_pitch_error/real_p + all_yaw_error/real_p + all_roll_error/real_p) / 3

                print(model_name, resize_width, index, real_p, 
                      "MAE Pose:", mae_pose, 
                      "NME Geral(%):", avg_nme)
                print("zero detect:", zero_detect)

                # Gravar arquivo de Headpose
                f_line_pose = (f"{model_name} {resize_width}  "
                               f"p: {all_pitch_error/real_p:.4f}  "
                               f"y: {all_yaw_error/real_p:.4f}  "
                               f"r: {all_roll_error/real_p:.4f}  "
                               f"mae: {mae_pose:.4f}\n")
                f_pose.writelines(f_line_pose)

                # Gravar arquivo de Landmarks
                f_line_land = (f"{model_name} {resize_width}  "
                               f"NME_Total: {avg_nme:.4f}  "
                               f"LE: {avg_le:.4f}  "
                               f"RE: {avg_re:.4f}  "
                               f"Nose: {avg_nose:.4f}  "
                               f"LM: {avg_lm:.4f}  "
                               f"RM: {avg_rm:.4f}\n")
                f_land.writelines(f_line_land)
            else:
                print(f"{model_name} {resize_width}: Nenhum rosto detectado válido.")

    f_pose.close()
    f_land.close()
    f_undetected_pose.close()
    f_undetected_land.close()
