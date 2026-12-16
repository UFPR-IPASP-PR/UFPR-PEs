import os
import re
import csv
import json
import time
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


IMG_EXTS = ('.jpg', '.jpeg', '.png')
LMK_KEYS = [('REYE_X', 'REYE_Y'), ('LEYE_X', 'LEYE_Y'), ('NOSE_X', 'NOSE_Y'), ('RMOUTH_X', 'RMOUTH_Y'), ('LMOUTH_X', 'LMOUTH_Y')]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--frames-root', type=str, default='/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/dataset_v1')
    p.add_argument('--txt-root', type=str, default='/experiments/adsouza/raw_frames_pre_selected_DETECTED_FACES_RETINAFACE_scales=[0.5]_thresh=0.5_nms=0.4/txt')
    p.add_argument('--manifest', type=str, default=os.path.expanduser('~/pipelineV2/construction/dataset_v1_manifest_clean.csv'))
    p.add_argument('--output-frames', type=str, default='')
    p.add_argument('--blur-margin', type=float, default=0.2)
    p.add_argument('--no-text', action='store_true')
    p.add_argument('--text-min-size', type=int, default=8)
    p.add_argument('--text-threshold', type=float, default=0.5)
    p.add_argument('--text-low', type=float, default=0.3)
    p.add_argument('--text-link', type=float, default=0.4)
    p.add_argument('--text-canvas', type=int, default=1920)
    p.add_argument('--text-margin', type=float, default=0.15)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--png-level', type=int, default=1)
    p.add_argument('--io-workers', type=int, default=2)
    p.add_argument('--write-workers', type=int, default=2)
    p.add_argument('--max-pending-writes', type=int, default=16)
    p.add_argument('--torch-threads', type=int, default=1)
    p.add_argument('--cv2-threads', type=int, default=1)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--pid-begin', type=str, default='')
    p.add_argument('--pid-end', type=str, default='')
    return p.parse_args()


def natural_sort(items):
    def key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(s))]
    return sorted(items, key=key)


def load_manifest(path):
    data = {}
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter=';'):
            pid = r['PID'].strip()
            entry = data.setdefault(pid, {'id_csv': set(), 'videos': {}})
            entry['id_csv'].add(r['ID_CSV'].strip())
            frames = entry['videos'].setdefault(r['VIDEO_ID'].strip(), {})
            frames.setdefault(r['FRAME'].strip(), []).append(int(r['BBOX_IDX']))
    return data


def load_faces_txt(path):
    faces = []
    with open(path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [c.strip() for c in reader.fieldnames] if reader.fieldnames else None
        for row in reader:
            rec = {}
            for k, v in row.items():
                v = v.strip()
                try:
                    rec[k] = float(v) if '.' in v else int(v)
                except ValueError:
                    rec[k] = v
            faces.append(rec)
    return faces


def write_json_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def face_xywh(face):
    return float(face['BB_X']), float(face['BB_Y']), float(face['BB_WIDTH']), float(face['BB_HEIGHT'])


def expanded_box(face, margin, W, H):
    x, y, w, h = face_xywh(face)
    x1 = max(0, int(round(x - margin * w)))
    y1 = max(0, int(round(y - margin * h)))
    x2 = min(W, int(round(x + w + margin * w)))
    y2 = min(H, int(round(y + h + margin * h)))
    return x1, y1, x2, y2


def blur_faces_inplace(out, faces, margin):
    H, W = out.shape[:2]
    boxes = []
    for f in faces:
        x1, y1, x2, y2 = expanded_box(f, margin, W, H)
        if x2 <= x1 or y2 <= y1:
            continue
        kw = max(15, int((x2 - x1) * 0.4) | 1)
        kh = max(15, int((y2 - y1) * 0.4) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (kw, kh), sigmaX=30, sigmaY=30)
        boxes.append((x1, y1, x2, y2))
    return boxes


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


def restore_boxes(out, original, keep_boxes, changed_boxes):
    restored = False
    for tx1, ty1, tx2, ty2 in keep_boxes:
        if tx2 <= tx1 or ty2 <= ty1:
            continue
        if any(b[0] < tx2 and b[2] > tx1 and b[1] < ty2 and b[3] > ty1 for b in changed_boxes):
            out[ty1:ty2, tx1:tx2] = original[ty1:ty2, tx1:tx2]
            restored = True
    return restored


def make_text_reader(use_gpu):
    import easyocr
    return easyocr.Reader(['en'], gpu=use_gpu, recognizer=False, verbose=False)


def detect_text_boxes(reader, img, args):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    horizontal, free = reader.detect(rgb, min_size=args.text_min_size, text_threshold=args.text_threshold, low_text=args.text_low, link_threshold=args.text_link, canvas_size=args.text_canvas, mag_ratio=1.0)
    boxes = []
    for x1, x2, y1, y2 in (horizontal[0] if horizontal else []):
        boxes.append((float(x1), float(y1), float(x2), float(y2)))
    for poly in (free[0] if free else []):
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        boxes.append((float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())))
    return boxes


def load_frame(vid_dir, txt_dir, txt_names, frame_file, target_idx):
    txt_file = f'{os.path.splitext(frame_file)[0]}.txt'
    if txt_file not in txt_names:
        return {'status': 'review', 'reason': 'missing_txt', 'detail': os.path.join(txt_dir, txt_file)}
    faces = load_faces_txt(os.path.join(txt_dir, txt_file))
    bad = sorted(k for k in target_idx if k < 0 or k >= len(faces))
    if bad:
        return {'status': 'review', 'reason': 'index_out_of_range', 'detail': f'idx={bad} n_faces={len(faces)}'}
    img = cv2.imread(os.path.join(vid_dir, frame_file))
    if img is None:
        return {'status': 'review', 'reason': 'unreadable_frame', 'detail': ''}
    return {'status': 'ok', 'faces': faces, 'img': img}


def render_and_write(img, faces, target_idx, text_boxes, blur_margin, text_margin, out_path, png_params):
    H, W = img.shape[:2]
    out = img.copy()
    face_changed = blur_faces_inplace(out, [f for k, f in enumerate(faces) if k not in target_idx], blur_margin)
    region_changed = pixelate_inplace(out, text_boxes, text_margin)
    keep = [expanded_box(faces[k], 0.0, W, H) for k in sorted(target_idx)]
    restored = restore_boxes(out, img, keep, face_changed + region_changed)
    if not cv2.imwrite(out_path, out, png_params):
        raise IOError(f"cv2.imwrite failed: '{out_path}'")
    return restored


def face_record(face, idx, role, extra=None):
    x, y, w, h = face_xywh(face)
    rec = {
        'idx': idx,
        # 'det_score': float(face['DETECTION_SCORE']),
        'det_score': float(face['DETECTION_SCORE']) if 'DETECTION_SCORE' in face else None,
        'bbox_xyxy': [round(x, 2), round(y, 2), round(x + w, 2), round(y + h, 2)],
        'landmarks': [[float(face[kx]), float(face[ky])] for kx, ky in LMK_KEYS if kx in face and ky in face],
        'role': role,
    }
    if extra:
        rec.update(extra)
    return rec


def log_issue(issues, kind, pid, id_csv='', video='', frame='', detail=''):
    issues.append({'type': kind, 'pid': pid, 'id_csv': id_csv, 'video': video, 'frame': frame, 'detail': detail})
    print(f'    ISSUE [{kind}] pid={pid} id_csv={id_csv} {video}/{frame} {detail}', flush=True)


def build_tasks(manifest, pids, begin, end, args, issues, stats):
    tasks = []
    for i in range(begin, end + 1):
        pid = pids[i]
        entry = manifest[pid]
        if len(entry['id_csv']) != 1:
            log_issue(issues, 'multiple_id_csv', pid, detail=str(sorted(entry['id_csv'])))
            continue
        id_csv = next(iter(entry['id_csv']))
        for vid in natural_sort(entry['videos'].keys()):
            if os.path.isfile(os.path.join(args.output_frames, pid, vid, 'annotations.json')) and not args.overwrite:
                stats['videos_skipped_done'] += 1
                continue
            tasks.append((i, pid, id_csv, vid, len(entry['videos'][vid])))
    return tasks


def submit_video(task, loader, manifest, args, issues):
    i, pid, id_csv, vid, _ = task
    vid_dir = os.path.join(args.frames_root, pid, vid)
    if not os.path.isdir(vid_dir):
        log_issue(issues, 'missing_video_dir', pid, id_csv, vid, detail=vid_dir)
        return None
    manifest_frames = manifest[pid]['videos'][vid]
    on_disk = {n for n in os.listdir(vid_dir) if os.path.splitext(n)[1].lower() in IMG_EXTS}
    for extra in natural_sort(on_disk - set(manifest_frames)):
        log_issue(issues, 'frame_not_in_manifest', pid, id_csv, vid, extra)
    txt_dir = os.path.join(args.txt_root, id_csv, vid)
    try:
        txt_names = set(os.listdir(txt_dir))
    except FileNotFoundError:
        txt_names = set()
    frames = []
    for frame_file in natural_sort(manifest_frames.keys()):
        target_idx = frozenset(manifest_frames[frame_file])
        fut = loader.submit(load_frame, vid_dir, txt_dir, txt_names, frame_file, target_idx) if frame_file in on_disk else None
        frames.append((frame_file, target_idx, fut))
    return {'task': task, 'frames': frames}


def process_video(job, reader, writer, args, png_params, issues, stats):
    i, pid, id_csv, vid, _ = job['task']
    out_dir = os.path.join(args.output_frames, pid, vid)
    os.makedirs(out_dir, exist_ok=True)
    frames_ann = {}
    pending, inflight = [], deque()
    t = Counter()
    t_start = time.time()

    for frame_file, target_idx, fut in job['frames']:
        if fut is None:
            log_issue(issues, 'missing_frame', pid, id_csv, vid, frame_file)
            frames_ann[frame_file] = {'status': 'review', 'reason': 'missing_frame'}
            stats['frames_review'] += 1
            continue

        ts = time.time()
        res = fut.result()
        t['load_wait'] += time.time() - ts
        if res['status'] != 'ok':
            log_issue(issues, res['reason'], pid, id_csv, vid, frame_file, res['detail'])
            frames_ann[frame_file] = {'status': 'review', 'reason': res['reason']}
            stats['frames_review'] += 1
            continue
        img, faces = res['img'], res['faces']

        ts = time.time()
        try:
            text_boxes = detect_text_boxes(reader, img, args) if reader is not None else []
        except Exception as e:
            t['detect'] += time.time() - ts
            log_issue(issues, 'text_detect_error', pid, id_csv, vid, frame_file, repr(e))
            frames_ann[frame_file] = {'status': 'review', 'reason': 'text_detect_error'}
            stats['frames_review'] += 1
            continue
        t['detect'] += time.time() - ts

        out_path = os.path.join(out_dir, f'{os.path.splitext(frame_file)[0]}.png')
        wf = writer.submit(render_and_write, img, faces, target_idx, text_boxes, args.blur_margin, args.text_margin, out_path, png_params)
        record = {
            'status': 'ok',
            'n_targets': len(target_idx),
            'multi_target': len(target_idx) > 1,
            'target_overlap_restored': False,
            'faces': [face_record(f, k, 'target', {'pid': pid}) if k in target_idx else face_record(f, k, 'blur') for k, f in enumerate(faces)],
            'text_regions': [[round(v, 1) for v in b] for b in text_boxes],
        }
        pending.append((frame_file, wf, record))
        inflight.append(wf)
        while len(inflight) > args.max_pending_writes:
            ts = time.time()
            inflight.popleft().result()
            t['write_wait'] += time.time() - ts

        stats['frames_ok'] += 1
        stats['faces_blurred'] += len(faces) - len(target_idx)
        stats['text_regions'] += len(text_boxes)
        stats['frames_with_text'] += int(bool(text_boxes))
        stats['frames_multi_target'] += int(len(target_idx) > 1)

    ts = time.time()
    for frame_file, wf, record in pending:
        record['target_overlap_restored'] = wf.result()
        stats['frames_target_restored'] += int(record['target_overlap_restored'])
        frames_ann[frame_file] = record
    t['write_wait'] += time.time() - ts

    video_ann = {
        'pid': pid,
        'video_id': vid,
        'blur_margin': args.blur_margin,
        'text_detection': reader is not None,
        'qr_detection': False,
        'frames': {k: frames_ann[k] for k in natural_sort(frames_ann.keys())},
    }
    write_json_atomic(os.path.join(out_dir, 'annotations.json'), video_ann)
    stats['videos_done'] += 1
    return len(pending), time.time() - t_start, t


def main():
    args = parse_args()

    if not args.output_frames:
        args.output_frames = f'{args.frames_root.rstrip("/")}_BLURRED_FACES'

    for d in (args.frames_root, args.txt_root):
        assert os.path.isdir(d), f"path not found: '{d}'"
    assert os.path.isfile(args.manifest), f"manifest not found: '{args.manifest}'"

    cv2.setNumThreads(args.cv2_threads)
    reader = None if args.no_text else make_text_reader(not args.cpu)
    if reader is not None:
        import torch
        torch.set_num_threads(args.torch_threads)
    print(f"text detection: {'off' if reader is None else 'easyocr/craft'}    io_workers={args.io_workers}    write_workers={args.write_workers}    png_level={args.png_level}", flush=True)

    manifest = load_manifest(args.manifest)
    pids = natural_sort(manifest.keys())
    begin = pids.index(args.pid_begin) if args.pid_begin else 0
    end = pids.index(args.pid_end) if args.pid_end else len(pids) - 1

    png_params = [cv2.IMWRITE_PNG_COMPRESSION, args.png_level]
    issues, stats = [], Counter()

    tasks = build_tasks(manifest, pids, begin, end, args, issues, stats)
    total_frames = sum(t[4] for t in tasks)
    print(f'PIDs [{begin}..{end}] = {pids[begin]}..{pids[end]}    videos already done: {stats["videos_skipped_done"]}    videos to process: {len(tasks)}    frames to process: {total_frames}', flush=True)

    done_frames, t_run = 0, time.time()
    with ThreadPoolExecutor(args.io_workers) as loader, ThreadPoolExecutor(args.write_workers) as writer:
        nxt = submit_video(tasks[0], loader, manifest, args, issues) if tasks else None
        for n, task in enumerate(tasks):
            job = nxt
            nxt = submit_video(tasks[n + 1], loader, manifest, args, issues) if n + 1 < len(tasks) else None
            done_frames += task[4]
            if job is None:
                continue
            n_ok, dt, t = process_video(job, reader, writer, args, png_params, issues, stats)
            elapsed = time.time() - t_run
            rate = done_frames / elapsed if elapsed > 0 else 0.0
            eta_h = (total_frames - done_frames) / rate / 3600 if rate > 0 else float('inf')
            print(f'[{n + 1}/{len(tasks)}] {task[0]}/{len(pids)} PID {task[1]} {task[3]}  {n_ok} fr  {n_ok / dt if dt > 0 else 0:.2f} fps  load_wait {t["load_wait"]:.1f}s  detect {t["detect"]:.1f}s  write_wait {t["write_wait"]:.1f}s  |  avg {rate:.2f} fps  ETA {eta_h:.1f} h', flush=True)

    if issues:
        issues_path = os.path.abspath(f'blur_issues_{pids[begin]}_{pids[end]}.csv')
        with open(issues_path, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['type', 'pid', 'id_csv', 'video', 'frame', 'detail'], lineterminator='\n')
            w.writeheader()
            w.writerows(issues)

    print('\n======== SUMMARY ========')
    for k, v in sorted(stats.items()):
        print(f'{k}: {v}')
    for k, v in sorted(Counter(x['type'] for x in issues).items()):
        print(f'issue.{k}: {v}')
    print(f"issues written to '{issues_path}'" if issues else 'no issues')
    print('\nFinished!\n', flush=True)


if __name__ == '__main__':
    main()