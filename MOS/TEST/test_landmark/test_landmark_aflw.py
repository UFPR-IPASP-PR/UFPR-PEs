from __future__ import print_function
import os
import sys
import argparse
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import cv2

parser = argparse.ArgumentParser(description='Test Landmark AFLW')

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
parser.add_argument('--iou_threshold', default=0.3, type=float,
                    help='IoU minimo para considerar que uma deteccao corresponde ao GT')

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
    from MOS_ORIGINAL.utils.box_utils import decode, decode_landm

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
    from MOS_ORIGINAL.utils.box_utils import decode, decode_landm

elif args.model_type == 'MOS_ORIGINAL':
    mos_original_path = os.path.join(models_src_path, "MOS_ORIGINAL")
    if mos_original_path not in sys.path:
        sys.path.append(mos_original_path)

    from MOS_ORIGINAL.models.MOS import MOS
    from MOS_ORIGINAL.config.config import cfg_mos_s
    from MOS_ORIGINAL.utils.functions.prior_box import PriorBox
    from MOS_ORIGINAL.utils.nms.py_cpu_nms import py_cpu_nms
    from MOS_ORIGINAL.utils.box_utils import decode, decode_landm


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
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model


def parse_gt_line(line):
    """Le uma linha do aflw_test.txt (sem rect) e retorna nome, pontos21 e pose."""
    parts = line.strip().split()
    name = parts[0]
    rest = parts[1:]
    coords = [float(x) for x in rest[:84]]      # 42 pares (x, y)
    pose = [float(x) for x in rest[84:87]]      # roll, pitch, yaw
    pairs = np.array(coords).reshape(42, 2)
    pts21 = pairs[1:22]                          # descarta slot 0 (dummy)
    return name, pts21, pose


def reduce_21_to_5(pts21):
    """Mapeamento confirmado via FeatureCoordTypes do aflw.sqlite:
       feature_id 8=LeftEyeCenter, 11=RightEyeCenter, 15=NoseCenter,
       18=MouthLeftCorner, 20=MouthRightCorner -> indice = feature_id - 1"""
    le   = pts21[7]
    re   = pts21[10]
    nose = pts21[14]
    lm   = pts21[17]
    rm   = pts21[19]
    return np.array([le, re, nose, lm, rm])


def calculate_nme(pred_landmarks, gt_landmarks, box):
    pred = pred_landmarks.reshape(5, 2)
    w = box[2] - box[0]
    h = box[3] - box[1]
    norm_factor = np.sqrt(w * h)
    distances = np.linalg.norm(pred - gt_landmarks, axis=1)
    nme_points = distances / norm_factor
    return np.mean(nme_points), nme_points


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def build_rect_lookup(rect_file_path):
    """Monta {(nome, pose_arredondada): (x,y,w,h)} a partir do aflw_label_with_rect.txt"""
    lookup = {}
    with open(rect_file_path) as f:
        f.readline()  # header
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            name = parts[0]
            rest = parts[1:]                                          # remove o nome primeiro
            pose = tuple(round(float(p), 6) for p in rest[84:87])
            rx, ry, rw, rh = map(float, rest[87:91])
            lookup[(name, pose)] = (rx, ry, rw, rh)
    return lookup


def run_detection(net, cfg, device, img_raw, args, model_type):
    """Roda o forward completo + NMS numa imagem e retorna `dets` (bbox+score+landmarks)."""
    img = np.float32(img_raw)
    im_height, im_width, _ = img.shape
    resize = 1.0

    scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0).to(device)
    scale = scale.to(device)

    if model_type == 'MOSAIC':
        loc, conf, landms, head_cls_y, head_cls_p, head_cls_r, _ = net(img)
    else:
        loc, conf, landms, head_cls_y, head_cls_p, head_cls_r = net(img)

    priorbox = PriorBox(cfg, image_size=(im_height, im_width))
    priors = priorbox.forward().to(device)
    prior_data = priors.data

    boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
    boxes = boxes * scale / resize
    boxes = boxes.cpu().numpy()
    scores = conf.squeeze(0).data.cpu().numpy()[:, 1]

    landms = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])
    scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                           img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                           img.shape[3], img.shape[2]])
    scale1 = scale1.to(device)
    landms = landms * scale1 / resize
    landms = landms.cpu().numpy()

    inds = np.where(scores > args.confidence_threshold)[0]
    boxes = boxes[inds]
    landms = landms[inds]
    scores = scores[inds]

    order = scores.argsort()[::-1][:args.top_k]
    boxes = boxes[order]
    landms = landms[order]
    scores = scores[order]

    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
    keep = py_cpu_nms(dets, args.nms_threshold)
    dets = dets[keep, :]
    landms = landms[keep]

    dets = dets[:args.keep_top_k, :]
    landms = landms[:args.keep_top_k, :]
    dets = np.concatenate((dets, landms), axis=1)
    return dets


if __name__ == '__main__':
    torch.set_grad_enabled(False)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.abspath(os.path.join(current_dir, "../TEST_RESULTS/test_landmark"))
    os.makedirs(results_dir, exist_ok=True)

    cfg = cfg_mos_s
    net = MOS(cfg=cfg, phase='test')

    home_dir = os.path.expanduser("~")
    base_flickr_dir = os.path.join(home_dir, "face_rec_pep/sibgrapi2026/shared_face_rec_pep/AFLW/data/flickr")
    aflw_test_path = os.path.join(base_flickr_dir, "aflw_test.txt")
    rect_file_path = os.path.join(home_dir, "face_rec_pep/sibgrapi2026/shared_face_rec_pep/AFLW_extracted/aflw_label_with_rect.txt")

    print("Montando lookup de bounding boxes...")
    rect_lookup = build_rect_lookup(rect_file_path)
    print(f"Lookup montado com {len(rect_lookup)} rostos.")

    model_testings = [args.trained_model]

    trained_model_filename = os.path.basename(args.trained_model)
    model_epoch_name, _ = os.path.splitext(trained_model_filename)

    landmark_filename = f"landmark_result_{args.model_type}_{model_epoch_name}.txt"
    undetected_filename = f"undetected_landmark_{args.model_type}_{model_epoch_name}.txt"

    landmark_txt_path = os.path.join(results_dir, landmark_filename)
    undetected_txt_path = os.path.join(results_dir, undetected_filename)

    f_land = open(landmark_txt_path, "w+")
    f_undetected_land = open(undetected_txt_path, "w+")

    for model_path in model_testings:
        model_name = os.path.basename(model_path)
        net = load_model(net, model_path, args.cpu)
        net.eval()
        print('Finished loading model!')

        cudnn.benchmark = True
        device = torch.device("cpu" if args.cpu else "cuda")
        net = net.to(device)

        all_nme = 0
        all_nme_le = 0
        all_nme_re = 0
        all_nme_nose = 0
        all_nme_lm = 0
        all_nme_rm = 0
        real_p = 0
        zero_detect = 0
        no_rect_match = 0
        no_gt_visible = 0
        no_iou_match = 0

        detection_cache = {}  # nome da imagem -> dets (evita reprocessar imagens com varios rostos)

        with open(aflw_test_path) as f:
            f.readline()  # header
            for line in f:
                if not line.strip():
                    continue
                name, pts21, pose = parse_gt_line(line)

                pose_key = tuple(round(p, 6) for p in pose)
                if (name, pose_key) not in rect_lookup:
                    no_rect_match += 1
                    continue
                rx, ry, rw, rh = rect_lookup[(name, pose_key)]

                gt5 = reduce_21_to_5(pts21)
                if np.any(gt5 == -1):
                    no_gt_visible += 1
                    continue

                gt5_px = gt5.copy()
                gt5_px[:, 0] = gt5[:, 0] * rw + rx
                gt5_px[:, 1] = gt5[:, 1] * rh + ry

                # roda (ou reaproveita) a deteccao na imagem
                if name not in detection_cache:
                    image_path = os.path.join(base_flickr_dir, name)
                    img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
                    if img_raw is None:
                        zero_detect += 1
                        f_undetected_land.write(image_path + " (falha ao ler imagem)\n")
                        detection_cache[name] = np.zeros((0, 15), dtype=np.float32)
                        continue
                    dets = run_detection(net, cfg, device, img_raw, args, args.model_type)
                    detection_cache[name] = dets
                else:
                    dets = detection_cache[name]

                if len(dets) == 0:
                    zero_detect += 1
                    continue

                # casa a deteccao com o GT desta linha por IoU (nao pela maior area)
                gt_box = [rx, ry, rx + rw, ry + rh]
                best_iou = 0.0
                real_i = -1
                for ii in range(len(dets)):
                    pred_box = dets[ii][0:4]
                    iou = compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        real_i = ii

                if best_iou < args.iou_threshold:
                    no_iou_match += 1
                    continue

                best_pred_landmarks = dets[real_i][5:15]
                best_box = dets[real_i][0:4]

                nme, nme_points = calculate_nme(best_pred_landmarks, gt5_px, best_box)
                all_nme += nme
                all_nme_le += nme_points[0]
                all_nme_re += nme_points[1]
                all_nme_nose += nme_points[2]
                all_nme_lm += nme_points[3]
                all_nme_rm += nme_points[4]
                real_p += 1

        print(f"Zero detect: {zero_detect}  Sem rect match: {no_rect_match}  "
              f"Sem GT visivel: {no_gt_visible}  Sem match de IoU: {no_iou_match}  Validos: {real_p}")

        if real_p > 0:
            avg_nme = (all_nme / real_p) * 100
            avg_le = (all_nme_le / real_p) * 100
            avg_re = (all_nme_re / real_p) * 100
            avg_nose = (all_nme_nose / real_p) * 100
            avg_lm = (all_nme_lm / real_p) * 100
            avg_rm = (all_nme_rm / real_p) * 100

            print(f"{model_name} Original_Size - Validos: {real_p} - NME Geral(%): {avg_nme:.4f}")

            f_line_land = (f"{model_name} Original_Size  "
                           f"NME_Total: {avg_nme:.4f}  "
                           f"LE: {avg_le:.4f}  "
                           f"RE: {avg_re:.4f}  "
                           f"Nose: {avg_nose:.4f}  "
                           f"LM: {avg_lm:.4f}  "
                           f"RM: {avg_rm:.4f}\n")
            f_land.writelines(f_line_land)
        else:
            print(f"{model_name} Original_Size: Nenhum rosto detectado valido.")

    f_land.close()
    f_undetected_land.close()