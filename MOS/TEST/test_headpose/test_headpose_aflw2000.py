from __future__ import print_function
import os
import sys
import scipy.io as sio
import argparse
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import cv2

parser = argparse.ArgumentParser(description='Test Headpose AFLW2000')

# 1. Adicionada a opção MOS_RETRAIN
parser.add_argument('--model_type', default='MOS_ORIGINAL', choices=['MOS_ORIGINAL', 'MOSAIC', 'MOS_RETRAIN'], 
                    help='Escolha a arquitetura do modelo: MOS_ORIGINAL, MOSAIC ou MOS_RETRAIN')

parser.add_argument('-m', '--trained_model',
                    default='/nobackup3/face_rec_pep/sibgrapi2026/MOS/TEST/test_weights/MOS-S.pth',
                    type=str, help='Trained state_dict file path to open')
parser.add_argument('--cpu', action="store_true", default=False, help='Use cpu inference')
parser.add_argument('--confidence_threshold', default=0.4, type=float, help='confidence_threshold')
parser.add_argument('--top_k', default=5000, type=int, help='top_k')
parser.add_argument('--nms_threshold', default=0.4, type=float, help='nms_threshold')
parser.add_argument('--keep_top_k', default=750, type=int, help='keep_top_k')

args = parser.parse_args()

current_dir = os.path.dirname(os.path.abspath(__file__))
models_src_path = os.path.abspath(os.path.join(current_dir, "../../MODELS_SRC"))

if models_src_path not in sys.path:
    sys.path.append(models_src_path)

if args.model_type == 'MOSAIC':
    mosaic_path = os.path.join(models_src_path, "MOSAIC")
    if mosaic_path not in sys.path:
        sys.path.append(mosaic_path)
    
    from mosaic_utils.MOS import MOS 
    
    from MOS_ORIGINAL.config.config import cfg_mos_s
    from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
    from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms
    from MOS_ORIGINAL.utils.box_utils import decode

elif args.model_type == 'MOS_RETRAIN':
    retrain_path = os.path.join(models_src_path, "MOS_RETRAIN")
    if retrain_path not in sys.path:
        sys.path.append(retrain_path)
    mos_original_path = os.path.join(models_src_path, "MOS_ORIGINAL")
    if mos_original_path not in sys.path:
        sys.path.append(mos_original_path)
        
    from MOS_ORIGINAL.models.MOS import MOS  
    from MOS_ORIGINAL.config.config import cfg_mos_s
    from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
    from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms
    from MOS_ORIGINAL.utils.box_utils import decode

elif args.model_type == 'MOS_ORIGINAL':
    mos_original_path = os.path.join(models_src_path, "MOS_ORIGINAL")
    if mos_original_path not in sys.path:
        sys.path.append(mos_original_path)
        
    from MOS_ORIGINAL.models.MOS import MOS 
    from MOS_ORIGINAL.config.config import cfg_mos_s
    from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
    from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms
    from MOS_ORIGINAL.utils.box_utils import decode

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

if __name__ == '__main__':
    torch.set_grad_enabled(False)

    # 1. Configuração de diretórios baseados na localização deste script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.abspath(os.path.join(current_dir, "../TEST_RESULTS/test_headpose"))
    os.makedirs(results_dir, exist_ok=True)

    # Inicialização do modelo
    if args.model_type == 'MOSAIC':
        cfg = cfg_mos_s
        net = MOS(cfg=cfg, phase='test')
    else:
        cfg = cfg_mos_s
        net = MOS(cfg=cfg, phase='test')

    home_dir = os.path.expanduser("~")
    base_aflw_dir = os.path.join(home_dir, "face_rec_pep/sibgrapi2026/shared_face_rec_pep/AFLW2000")
        
    picture_path = os.listdir(base_aflw_dir)
    model_testings = [args.trained_model]
    
    # 2. Extrai o nome do modelo e a época (ex: MOS_mos_s_epoch_21)
    # args.trained_model = /caminho/.../MOS_mos_s_epoch_21.pth
    trained_model_filename = os.path.basename(args.trained_model) # Retorna: MOS_mos_s_epoch_21.pth
    model_epoch_name, _ = os.path.splitext(trained_model_filename) # Retorna: MOS_mos_s_epoch_21
    
    # 3. Monta o nome dinâmico do arquivo TXT
    # Exemplo: pose_result_MOSAIC_MOS_mos_s_epoch_21.txt
    pose_filename = f"pose_result_{args.model_type}_{model_epoch_name}.txt"
    undetected_filename = f"undetected_pose_{args.model_type}_{model_epoch_name}.txt"
    
    # 4. Salva os resultados dinamicamente na pasta correta
    pose_txt_path = os.path.join(results_dir, pose_filename)
    undetected_txt_path = os.path.join(results_dir, undetected_filename)
    
    f_pose = open(pose_txt_path, "w+")
    f_undetected_pose = open(undetected_txt_path, "w+")
    
    for pose_model_path in model_testings:
        model_name = os.path.basename(pose_model_path)
        net = load_model(net, pose_model_path, args.cpu)
        net.eval()
        print('Finished loading model!')
        
        cudnn.benchmark = True
        device = torch.device("cpu" if args.cpu else "cuda")
        net = net.to(device)
            
        all_pitch_error = 0
        all_yaw_error = 0
        all_roll_error = 0
        real_p = 0
        zero_detect = 0
        
        for img_idx in range(len(picture_path)):
            picture_name = picture_path[img_idx]
            
            if not picture_name.endswith('.jpg'):
                continue

            image_path = os.path.join(base_aflw_dir, picture_name)
            img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
            matname = picture_name.split('.')[0] + ".mat"
            mat_path = os.path.join(base_aflw_dir, matname)

            img = np.float32(img_raw)
            im_height, im_width, _ = img.shape
            
            resize = 1.0 

            scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
            
            img -= (104, 117, 123)
            img = img.transpose(2, 0, 1)
            img = torch.from_numpy(img).unsqueeze(0).to(device)
            scale = scale.to(device)

            # Ignorando as saidas de landmarks (_)
            if args.model_type == 'MOSAIC':
                loc, conf, _, head_cls_y, head_cls_p, head_cls_r, _ = net(img)
            else:
                loc, conf, _, head_cls_y, head_cls_p, head_cls_r = net(img)

            head_cls_y = head_cls_y.squeeze(0)
            head_cls_p = head_cls_p.squeeze(0)
            head_cls_r = head_cls_r.squeeze(0)

            idx_tensor = [idx for idx in range(66)]
            idx_tensor = torch.FloatTensor(idx_tensor).to(device)

            head_cls_y = torch.sum(head_cls_y * (idx_tensor + 0.5), 1).to(device) * 3 - 99
            head_cls_p = torch.sum(head_cls_p * (idx_tensor + 0.5), 1).to(device) * 3 - 99
            head_cls_r = torch.sum(head_cls_r * (idx_tensor + 0.5), 1).to(device) * 3 - 99

            priorbox = PriorBox(cfg, image_size=(im_height, im_width))
            priors = priorbox.forward().to(device)
            prior_data = priors.data
            
            boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
            boxes = boxes * scale / resize
            boxes = boxes.cpu().numpy()
            scores = conf.squeeze(0).data.cpu().numpy()[:, 1]

            head_cls_y = head_cls_y.cpu().numpy()
            head_cls_p = head_cls_p.cpu().numpy()
            head_cls_r = head_cls_r.cpu().numpy()

            inds = np.where(scores > args.confidence_threshold)[0]
            boxes = boxes[inds]
            scores = scores[inds]
            head_cls_y = head_cls_y[inds]
            head_cls_p = head_cls_p[inds]
            head_cls_r = head_cls_r[inds]

            order = scores.argsort()[::-1][:args.top_k]
            boxes = boxes[order]
            scores = scores[order]
            head_cls_y = head_cls_y[order]
            head_cls_p = head_cls_p[order]
            head_cls_r = head_cls_r[order]

            dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
            keep = py_cpu_nms(dets, args.nms_threshold)
            
            dets = dets[keep, :]
            yaw_predicted = head_cls_y[keep]
            pitch_predicted = head_cls_p[keep]
            roll_predicted = head_cls_r[keep]

            dets = dets[:args.keep_top_k, :]
            yaw_predicted = yaw_predicted[:args.keep_top_k]
            pitch_predicted = pitch_predicted[:args.keep_top_k]
            roll_predicted = roll_predicted[:args.keep_top_k]

            pose = get_ypr_from_mat(mat_path)
            pitch = pose[0] * 180 / np.pi
            yaw = pose[1] * 180 / np.pi
            roll = pose[2] * 180 / np.pi
            cont_labels = np.array([yaw, pitch, roll])

            if np.max(cont_labels) > 99.0 or np.min(cont_labels) < -99.0:
                zero_detect += 1
                f_undetected_pose.write(image_path + "\n")
                continue
                
            if (len(dets) == 0):
                zero_detect += 1
                print("img is not detect", image_path)
                f_undetected_pose.write(image_path + "\n")
                continue

            real_i = 0
            sss = 0
            ss_id = 0
                
            for ii in range(len(dets)):
                b = dets[ii]
                w = b[2] - b[0]
                h = b[3] - b[1]
                s_temp = w * h
                if (s_temp > sss):
                    sss = s_temp
                    ss_id = ii

            real_i = ss_id
                
            yaw_p = yaw_predicted[real_i]
            pitch_p = pitch_predicted[real_i]
            roll_p = roll_predicted[real_i]

            pitch_error = np.abs(pitch - pitch_p)
            yaw_error = np.abs(yaw - yaw_p)
            roll_error = np.abs(roll - roll_p)
                
            all_pitch_error += pitch_error
            all_yaw_error += yaw_error
            all_roll_error += roll_error
            real_p += 1

        if real_p > 0:
            mae_pose = (all_pitch_error/real_p + all_yaw_error/real_p + all_roll_error/real_p) / 3
            print(f"{model_name} Original_Size - Válidos: {real_p} - MAE Pose: {mae_pose:.4f}")
            print(f"Zero detect: {zero_detect}")

            f_line_pose = (f"{model_name} Original_Size "
                        f"p: {all_pitch_error/real_p:.4f}  "
                        f"y: {all_yaw_error/real_p:.4f}  "
                        f"r: {all_roll_error/real_p:.4f}  "
                        f"mae: {mae_pose:.4f}\n")
            f_pose.writelines(f_line_pose)
        else:
            print(f"{model_name} Original_Size: Nenhum rosto detectado válido.")

    f_pose.close()
    f_undetected_pose.close()