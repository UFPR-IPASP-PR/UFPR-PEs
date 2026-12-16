import os
import re
import csv
import json
import time
import argparse
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np


CFG = {}
DETS = []


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--frames-root', type=str, default='/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/dataset_v1')
    p.add_argument('--output-frames', type=str, default='/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/dataset_v1_BLURRED_FACES')
    p.add_argument('--wechat-models', type=str, default='')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--margin', type=float, default=0.15)
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def natural_sort(items):
    def key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]
    return sorted(items, key=key)


def build_wechat(model_dir):
    ns = getattr(cv2, 'wechat_qrcode', None)
    ctor = getattr(ns, 'WeChatQRCode', None) if ns is not None else None
    if ctor is None:
        ctor = getattr(cv2, 'wechat_qrcode_WeChatQRCode', None)
    if ctor is None:
        return None, 'unavailable'
    if model_dir:
        f = [os.path.join(model_dir, n) for n in ('detect.prototxt', 'detect.caffemodel', 'sr.prototxt', 'sr.caffemodel')]
        missing = [x for x in f if not os.path.isfile(x)]
        if missing:
            return None, f'missing model files: {missing}'
        for args, label in ((f, 'wechat_cnn_sr'), (f[:2], 'wechat_cnn')):
            try:
                return ctor(*args), label
            except Exception:
                continue
    try:
        return ctor(), 'wechat_no_models'
    except Exception:
        return None, 'failed'


def make_detectors(model_dir):
    dets = []
    det, label = build_wechat(model_dir)
    if det is not None:
        dets.append(('wechat', det))
    dets.append(('opencv', cv2.QRCodeDetector()))
    return dets, label


def detect_qr_boxes(img, detectors):
    boxes = []
    for kind, det in detectors:
        try:
            if kind == 'wechat':
                _, points = det.detectAndDecode(img)
                pts_list = list(points) if points is not None else []
            else:
                ok, points = det.detectMulti(img)
                pts_list = list(points) if ok and points is not None else []
        except cv2.error:
            continue
        for pts in pts_list:
            pts = np.asarray(pts, dtype=float).reshape(-1, 2)
            if len(pts):
                boxes.append((float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())))
    return boxes


def still_decodable(img, detectors):
    for kind, det in detectors:
        try:
            if kind == 'wechat':
                res, _ = det.detectAndDecode(img)
                if any(res):
                    return True
            else:
                ok, decoded, _, _ = det.detectAndDecodeMulti(img)
                if ok and any(decoded):
                    return True
        except cv2.error:
            continue
    return False


def pixelate_inplace(out, boxes, margin):
    H, W = out.shape[:2]
    applied = []
    for bx1, by1, bx2, by2 in boxes:
        pad = margin * max(1.0, by2 - by1)
        x1, y1 = max(0, int(bx1 - pad)), max(0, int(by1 - pad))
        x2, y2 = min(W, int(np.ceil(bx2 + pad))), min(H, int(np.ceil(by2 + pad)))
        if x2 <= x1 or y2 <= y1:
            continue
        block = max(4, min(x2 - x1, y2 - y1) // 3)
        small = cv2.resize(out[y1:y2, x1:x2], (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)), interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        applied.append((x1, y1, x2, y2))
    return applied


def target_boxes(rec, W, H):
    boxes = []
    for f in rec.get('faces', []):
        if f.get('role') != 'target':
            continue
        x1, y1, x2, y2 = f['bbox_xyxy']
        boxes.append((max(0, int(round(x1))), max(0, int(round(y1))), min(W, int(round(x2))), min(H, int(round(y2)))))
    return boxes


def restore_boxes(out, original, keep_boxes, changed_boxes):
    restored = False
    for tx1, ty1, tx2, ty2 in keep_boxes:
        if tx2 <= tx1 or ty2 <= ty1:
            continue
        if any(b[0] < tx2 and b[2] > tx1 and b[1] < ty2 and b[3] > ty1 for b in changed_boxes):
            out[ty1:ty2, tx1:tx2] = original[ty1:ty2, tx1:tx2]
            restored = True
    return restored


def write_json_atomic(path, data):
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def write_png_atomic(path, img):
    tmp = f'{os.path.splitext(path)[0]}.tmp.png'
    if not cv2.imwrite(tmp, img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise IOError(f"cv2.imwrite failed: '{path}'")
    os.replace(tmp, path)


def init_worker(cfg):
    global CFG, DETS
    CFG = cfg
    cv2.setNumThreads(1)
    DETS, _ = make_detectors(cfg['wechat_models'])


def process_video(job):
    pid, vid = job
    st, issues = Counter(), []
    out_dir = os.path.join(CFG['out'], pid, vid)
    ann_path = os.path.join(out_dir, 'annotations.json')
    with open(ann_path, encoding='utf-8') as f:
        ann = json.load(f)
    if ann.get('qr_detection') and not CFG['overwrite']:
        st['videos_skipped_done'] += 1
        return st, issues

    for frame_file, rec in ann['frames'].items():
        if rec.get('status') != 'ok':
            continue
        raw = cv2.imread(os.path.join(CFG['frames'], pid, vid, frame_file))
        if raw is None:
            issues.append({'type': 'unreadable_raw', 'pid': pid, 'video': vid, 'frame': frame_file})
            rec['qr_regions'] = None
            continue
        boxes = detect_qr_boxes(raw, DETS)
        rec['qr_regions'] = [[round(v, 1) for v in b] for b in boxes]
        st['frames_checked'] += 1
        if not boxes:
            continue

        png_path = os.path.join(out_dir, f'{os.path.splitext(frame_file)[0]}.png')
        out = cv2.imread(png_path)
        if out is None:
            issues.append({'type': 'unreadable_png', 'pid': pid, 'video': vid, 'frame': frame_file})
            continue
        H, W = out.shape[:2]
        applied = pixelate_inplace(out, boxes, CFG['margin'])
        if restore_boxes(out, raw, target_boxes(rec, W, H), applied):
            rec['target_overlap_restored'] = True
            st['frames_qr_target_restored'] += 1
        if still_decodable(out, DETS):
            issues.append({'type': 'qr_still_decodable', 'pid': pid, 'video': vid, 'frame': frame_file})
        write_png_atomic(png_path, out)
        st['frames_with_qr'] += 1
        st['qr_regions'] += len(boxes)

    ann['qr_detection'] = True
    ann['qr_detectors'] = [k for k, _ in DETS]
    write_json_atomic(ann_path, ann)
    st['videos_done'] += 1
    return st, issues


def main():
    args = parse_args()
    jobs = []
    for pid in natural_sort(os.listdir(args.output_frames)):
        pid_dir = os.path.join(args.output_frames, pid)
        if not os.path.isdir(pid_dir):
            continue
        for vid in natural_sort(os.listdir(pid_dir)):
            if os.path.isfile(os.path.join(pid_dir, vid, 'annotations.json')):
                jobs.append((pid, vid))

    probe, label = make_detectors(args.wechat_models)
    print(f'videos: {len(jobs)}    workers: {args.workers}    detectors: {[k for k, _ in probe]}    wechat: {label}    opencv {cv2.__version__}', flush=True)

    cfg = {'frames': args.frames_root, 'out': args.output_frames, 'wechat_models': args.wechat_models, 'margin': args.margin, 'overwrite': args.overwrite}
    stats, issues = Counter(), []
    t0 = time.time()
    with Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        for n, (st, iss) in enumerate(pool.imap_unordered(process_video, jobs, chunksize=4), 1):
            stats.update(st)
            issues.extend(iss)
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                eta = (len(jobs) - n) * el / n / 3600
                print(f'[{n}/{len(jobs)}]  frames_checked {stats["frames_checked"]}  frames_with_qr {stats["frames_with_qr"]}  still_decodable {sum(1 for i in issues if i["type"] == "qr_still_decodable")}  ETA {eta:.2f} h', flush=True)

    if issues:
        path = os.path.abspath('qr_issues.csv')
        with open(path, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['type', 'pid', 'video', 'frame'], lineterminator='\n')
            w.writeheader()
            w.writerows(issues)
        print(f"issues written to '{path}'")

    print('\n======== SUMMARY ========')
    for k, v in sorted(stats.items()):
        print(f'{k}: {v}')
    for k, v in sorted(Counter(i['type'] for i in issues).items()):
        print(f'issue.{k}: {v}')
    print('\nFinished!\n', flush=True)


if __name__ == '__main__':
    main()