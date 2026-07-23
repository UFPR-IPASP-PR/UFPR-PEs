import sys
import os
import argparse

import cv2
import numpy as np

from pathlib import Path
import re
import glob
import json
import copy
import csv
from typing import List, Dict, Any



def parse_args():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--probe-extracted-frames',            type=str, default='/experiments/adsouza/raw_frames_pre_selected')
    parser.add_argument('--probe-selected-dicarded-faces',     type=str, default='/experiments/adsouza/raw_frames_pre_selected_DETECTED_FACES_RETINAFACE_scales=[0.5]_thresh=0.5_nms=0.4/imgs_112x112_SELECTED_DISCARDED_FACES_SELECTION_2_thresh-to-gallery=0.2_thresh-to-selected=0.25')
    parser.add_argument('--probe-selected-dicarded-faces-txt', type=str, default='')    # /experiments/adsouza/raw_frames_pre_selected_DETECTED_FACES_RETINAFACE_scales=[0.5]_thresh=0.5_nms=0.4/txt
    parser.add_argument('--visual-check-annotations',          type=str, default='/nobackup3/face_rec_pep/UFPR_PEs/frame_validator/annotations')
    parser.add_argument('--output-frames-blured-faces',        type=str, default='')
    parser.add_argument('--draw-bbox-lmks',                    action='store_true')

    parser.add_argument('--str_begin',   default='', type=str, help='Substring to find and start processing')
    parser.add_argument('--str_end',     default='', type=str, help='Substring to find and stop processing')

    args = parser.parse_args()
    return args


def natural_sort(path_list):
    def convert(text):
        return int(text) if text.isdigit() else text.lower()
    def alphanum_key(path_obj):
        return [convert(c) for c in re.split(r"(\d+)", str(path_obj))]
    return sorted(path_list, key=alphanum_key)


def get_immediate_subdirs(path):
    base_path = Path(path)
    if not base_path.is_dir():
        raise ValueError(f"The path '{path}' is not a valid directory.")
    subdirs = [str(entry) for entry in base_path.iterdir() if entry.is_dir()]
    return natural_sort(subdirs)


def get_all_files_paths(dirpath, ext=['.jpg', '.png'], pattern=''):
    file_paths = []
    ext_lower = [e.lower() for e in ext]
    for root, _, files in os.walk(dirpath):
        for file in files:
            if pattern in file:
                _, file_ext = os.path.splitext(file)
                if file_ext.lower() in ext_lower:
                    full_path = os.path.join(root, file)
                    file_paths.append(full_path)                
    return natural_sort(file_paths)


def save_dict_to_json(data: dict, filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_dict_from_json(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_detected_faces_data(detected_faces: List[Dict[str, Any]], path_data: str) -> None:
    if not detected_faces:
        print("Warning: The provided list is empty. No file was written.")
        return
    headers = list(detected_faces[0].keys())
    with open(path_data, mode='w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers, lineterminator='\n')
        writer.writeheader()
        writer.writerows(detected_faces)


def load_detected_faces_data(path_data: str) -> List[Dict[str, Any]]:
    detected_faces = []
    with open(path_data, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [field.strip() for field in reader.fieldnames] if reader.fieldnames else None
        for row in reader:
            processed_row = {}
            for key, value in row.items():
                val_stripped = value.strip()
                try:
                    if '.' in val_stripped:
                        processed_row[key] = float(val_stripped)
                    else:
                        processed_row[key] = int(val_stripped)
                except ValueError:
                    processed_row[key] = val_stripped
            detected_faces.append(processed_row)
    return detected_faces


def load_video_visual_check_annotations_errors(path_annotations, video_name, frame_name):
    dict_annotations = load_dict_from_json(path_annotations)
    # print('    dict_annotations:', dict_annotations)
    list_errors = copy.deepcopy(dict_annotations['errors'])
    # print('    list_errors:', list_errors)
    indices_to_remove = []
    for idx_error, error in enumerate(list_errors):
        if not video_name in error['path'] or not frame_name in os.path.basename(error['path']):
            indices_to_remove.append(idx_error)
    for index in sorted(indices_to_remove, reverse=True):
        del list_errors[index]
    return list_errors


def remove_faces_by_index(all_detected_faces_frame_txt, selected_faces_imgs_paths):
    all_detected_faces_frame_txt_copy = copy.deepcopy(all_detected_faces_frame_txt)
    indices_to_remove = []
    for idx_path_face, path_face in enumerate(selected_faces_imgs_paths):
        file_name_face = os.path.splitext(os.path.basename(path_face))[0]    # 00000001_bbox01_conf0.9990367889404297
        bbox_idx = int(file_name_face.split('_')[1].lstrip('bbox'))
        # print('        file_name_face:', file_name_face, '    bbox_idx:', bbox_idx)
        indices_to_remove.append(bbox_idx)
    for index in sorted(indices_to_remove, reverse=True):
        del all_detected_faces_frame_txt_copy[index]
    return all_detected_faces_frame_txt_copy


def get_error_index(faces_imgs_paths, error_path):
    for idx_img_path, img_path in enumerate(faces_imgs_paths):
        if error_path in img_path:
            return idx_img_path
    return -1


def draw_face_bbox_lmks(frame: np.ndarray, all_faces_frame_txt: List[Dict[str, Any]], bbox_color=(0,0,255), bbox_title='discarded') -> np.ndarray:
    visual_frame = frame.copy()
    landmark_keys = [
        ('REYE_X', 'REYE_Y', (0, 255, 255)),    # Right Eye   - Yellow
        ('LEYE_X', 'LEYE_Y', (255, 255, 0)),    # Left Eye    - Cyan
        ('NOSE_X', 'NOSE_Y', (0, 255, 0)),      # Nose        - Green
        ('RMOUTH_X', 'RMOUTH_Y', (0, 0, 255)),  # Right Mouth - Red
        ('LMOUTH_X', 'LMOUTH_Y', (255, 0, 0))   # Left Mouth  - Blue
    ]
    
    for idx, face in enumerate(all_faces_frame_txt):
        x = int(round(face['BB_X']))
        y = int(round(face['BB_Y']))
        w = int(round(face['BB_WIDTH']))
        h = int(round(face['BB_HEIGHT']))
        score = face.get('DETECTION_SCORE', 0.0)
        cv2.rectangle(visual_frame, (x, y), (x + w, y + h), bbox_color, 4)
        label = f"{bbox_title} {idx}: {score:.3f}"
        cv2.putText(visual_frame, label, (x, max(y - 7, 15)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, bbox_color, 2, cv2.LINE_AA)
        for x_key, y_key, color in landmark_keys:
            if x_key in face and y_key in face:
                lmk_x = int(round(face[x_key]))
                lmk_y = int(round(face[y_key]))
                cv2.circle(visual_frame, (lmk_x, lmk_y), radius=4, color=color, thickness=-1)
    return visual_frame


def blur_faces_in_frame(frame: np.ndarray, all_discarded_faces_frame_txt: List[Dict[str, Any]]) -> np.ndarray:
    anonymized_frame = frame.copy()
    img_h, img_w = frame.shape[:2]
    
    for face in all_discarded_faces_frame_txt:
        x = int(round(face['BB_X']))
        y = int(round(face['BB_Y']))
        w = int(round(face['BB_WIDTH']))
        h = int(round(face['BB_HEIGHT']))
        
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        
        if (x2 - x1) <= 0 or (y2 - y1) <= 0:
            continue
            
        face_roi = anonymized_frame[y1:y2, x1:x2]
        
        k_w = int(w * 0.4) | 1
        k_h = int(h * 0.4) | 1
        k_w = max(15, k_w)  # Ensure a minimum strong blur floor
        k_h = max(15, k_h)
        
        blurred_face = cv2.GaussianBlur(face_roi, (k_w, k_h), sigmaX=30, sigmaY=30)
        anonymized_frame[y1:y2, x1:x2] = blurred_face
    return anonymized_frame




if __name__ == "__main__":
    args = parse_args()

    assert os.path.isdir(args.probe_selected_dicarded_faces), f"Error, path not found: \'{args.probe_selected_dicarded_faces}\'"

    if not args.probe_selected_dicarded_faces_txt:
        args.probe_selected_dicarded_faces_txt = os.path.join(os.path.dirname(args.probe_selected_dicarded_faces), 'txt')
    assert os.path.isdir(args.probe_selected_dicarded_faces_txt), f"Error, path not found: \'{args.probe_selected_dicarded_faces_txt}\'"

    if not args.output_frames_blured_faces:
        args.output_frames_blured_faces = f'{args.probe_extracted_frames}_BLURED_FACES'



    # load frames
    print(f'Loading probe extracted frames: \'{args.probe_extracted_frames}\'')
    all_probe_extracted_frames_subjs_dirs = get_immediate_subdirs(args.probe_extracted_frames)
    print(f'    Found subj dirs: {len(all_probe_extracted_frames_subjs_dirs)}')
    
    begin_index_str = 0
    end_index_str = len(all_probe_extracted_frames_subjs_dirs)
    
    if args.str_begin != '':
        print('\nSearching str_begin \'' + args.str_begin + '\' ...  ')
        for i, probe_subj_dir in enumerate(all_probe_extracted_frames_subjs_dirs):
            # print('str(probe_subj_dir):', str(probe_subj_dir))
            if args.str_begin in str(probe_subj_dir):
                begin_index_str = i
                print('    found at', begin_index_str)
                break

    if args.str_end != '':
        print('\nSearching str_end \'' + args.str_end + '\' ...  ')
        for i, probe_subj_dir in enumerate(all_probe_extracted_frames_subjs_dirs):
            # print('str(probe_subj_dir):', str(probe_subj_dir))
            if args.str_end in str(probe_subj_dir):
                end_index_str = i
                print('    found at', end_index_str)
                break
    
    print('\n------------------------')
    print('begin_index_str:', begin_index_str)
    print('end_index_str:',   end_index_str)
    print('------------------------\n')
    # sys.exit(0)


    # each subj
    for idx_probe_extracted_frames_subj_dir, probe_extracted_frames_subj_dir in enumerate(all_probe_extracted_frames_subjs_dirs):
        print("-----------------------")
        subj_name = os.path.basename(probe_extracted_frames_subj_dir)
        print(f"{idx_probe_extracted_frames_subj_dir}/{len(all_probe_extracted_frames_subjs_dirs)}    Subj \'{subj_name}\'    '{probe_extracted_frames_subj_dir}'")

        if idx_probe_extracted_frames_subj_dir >= begin_index_str and idx_probe_extracted_frames_subj_dir <= end_index_str:
            all_probe_subj_videos_dirs = get_immediate_subdirs(probe_extracted_frames_subj_dir)    # ['/path/6/elQqvUdVUSY', '/path/6/fpLzFTDdbBE', '/path/6/iRvIB9u01YA']
            # print('    all_probe_subj_videos_dirs:', all_probe_subj_videos_dirs)
            print('    len(all_probe_subj_videos_dirs):', len(all_probe_subj_videos_dirs))

            if len(all_probe_subj_videos_dirs) > 0:
                # each video
                for idx_probe_subj_video_dir, probe_subj_video_dir in enumerate(all_probe_subj_videos_dirs):    # '/path/6/elQqvUdVUSY'
                    video_name = os.path.basename(probe_subj_video_dir)
                    print("    ---")
                    print(f"    video \'{video_name}\'")
                    all_frames_probe_subj_video  = get_all_files_paths(probe_subj_video_dir, ext=['.jpg','.png'], pattern='')     # ['/path/6/elQqvUdVUSY/00000001.jpg', '/path/6/elQqvUdVUSY/00000002.jpg']
                    print(f'    len(all_frames_probe_subj_video): {len(all_frames_probe_subj_video)}')

                    if len(all_frames_probe_subj_video) > 0:
                        path_dir_selected_faces  = os.path.join(args.probe_selected_dicarded_faces, subj_name, video_name, 'selected')
                        path_dir_discarded_faces = os.path.join(args.probe_selected_dicarded_faces, subj_name, video_name, 'discarded')
                        print('    path_dir_selected_faces:', path_dir_selected_faces, '    isdir:', os.path.isdir(path_dir_selected_faces))
                        print('    path_dir_discarded_faces:', path_dir_discarded_faces, '    isdir:', os.path.isdir(path_dir_discarded_faces))
                        
                        if os.path.isdir(path_dir_selected_faces) and os.path.isdir(path_dir_discarded_faces):
                            
                            for idx_path_frame_probe_video, path_frame_probe_video in enumerate(all_frames_probe_subj_video):
                                print(f'    Loading frame \'{path_frame_probe_video}\'')
                                probe_frame = cv2.imread(path_frame_probe_video)
                                
                                frame_name, frame_ext = os.path.splitext(os.path.basename(path_frame_probe_video))    # 00000001, .jpg
                                print(f'    frame_name: {frame_name}    frame_ext: {frame_ext}')
                                
                                selected_faces_imgs_paths  = get_all_files_paths(path_dir_selected_faces, ext=['.jpg','.png'], pattern=f'{frame_name}_')     # ['/path/6/elQqvUdVUSY/selected/00000001_bbox00_conf0.999523401260376.png', '/path/6/elQqvUdVUSY/selected/00000001_bbox04_conf0.9958096742630005.png']
                                discarded_faces_imgs_paths = get_all_files_paths(path_dir_discarded_faces, ext=['.jpg','.png'], pattern=f'{frame_name}_')    # ['/path/6/elQqvUdVUSY/discarded/00000001_bbox01_conf0.9990367889404297.png', '/path/6/elQqvUdVUSY/discarded/00000001_bbox02_conf0.9982497096061707.png']
                                # print('    selected_faces_imgs_paths:', selected_faces_imgs_paths)
                                print(f'        len(selected_faces_imgs_paths): {len(selected_faces_imgs_paths)}')
                                # print('    discarded_faces_imgs_paths:', discarded_faces_imgs_paths)
                                print(f'        len(discarded_faces_imgs_paths): {len(discarded_faces_imgs_paths)}')


                                # load and apply human manual check annotations, if they exist
                                path_subj_visual_check_annotations = os.path.join(args.visual_check_annotations, f'{subj_name}.json')
                                if os.path.isfile(path_subj_visual_check_annotations):
                                    video_visual_check_annotations_errors = load_video_visual_check_annotations_errors(path_subj_visual_check_annotations, video_name, frame_name)
                                    print('    video_visual_check_annotations_errors:', video_visual_check_annotations_errors)
                                    print('    len(video_visual_check_annotations_errors):', len(video_visual_check_annotations_errors))
                                    if len(video_visual_check_annotations_errors) > 0:
                                        for idx_error, error in enumerate(video_visual_check_annotations_errors):
                                            if error['folder'] == 'selected' and error['type'] == 'false_positive':
                                                # move face path to discarded
                                                idx_error_selected_faces = get_error_index(selected_faces_imgs_paths, error['path'])
                                                print('    idx_error_selected_faces:', idx_error_selected_faces)
                                                assert idx_error_selected_faces > -1, f"Error: path \'{error['path']}\' ({error['type']}) not found in folder \'{error['folder']}\'.    selected_faces_imgs_paths: {selected_faces_imgs_paths}"
                                                discarded_faces_imgs_paths.append(selected_faces_imgs_paths.pop(idx_error_selected_faces))
                                                discarded_faces_imgs_paths = natural_sort(discarded_faces_imgs_paths)

                                            elif error['folder'] == 'discarded' and error['type'] == 'false_negative':
                                                # move face path to selected
                                                idx_error_discarded_faces = get_error_index(discarded_faces_imgs_paths, error['path'])
                                                print('    idx_error_discarded_faces:', idx_error_discarded_faces)
                                                assert idx_error_discarded_faces > -1, f"Error: path \'{error['path']}\' ({error['type']}) not found in folder \'{error['folder']}\'.    discarded_faces_imgs_paths: {discarded_faces_imgs_paths}"
                                                selected_faces_imgs_paths.append(discarded_faces_imgs_paths.pop(idx_error_discarded_faces))
                                                selected_faces_imgs_paths = natural_sort(selected_faces_imgs_paths)


                                probe_frame_bbox_lmks = None
                                if len(selected_faces_imgs_paths) > 0:
                                    path_all_detected_faces_frame_txt = os.path.join(args.probe_selected_dicarded_faces_txt, subj_name, video_name, f'{frame_name}.txt')
                                    assert os.path.isfile(path_all_detected_faces_frame_txt), f'Error: no such file \'{path_all_detected_faces_frame_txt}\''
                                    all_detected_faces_frame_txt = load_detected_faces_data(path_all_detected_faces_frame_txt)
                                    print('        all_detected_faces_frame_txt:', all_detected_faces_frame_txt)

                                    all_selected_faces_frame_txt  = remove_faces_by_index(all_detected_faces_frame_txt, discarded_faces_imgs_paths)
                                    if args.draw_bbox_lmks:
                                        print('        Drawing selected bbox and landmarks...')
                                        probe_frame_bbox_lmks = draw_face_bbox_lmks(probe_frame, all_selected_faces_frame_txt, bbox_color=(0,255,0), bbox_title='Selected')    # JUST FOR VISUAL CHECK

                                    if len(discarded_faces_imgs_paths) > 0:
                                        # load bboxes and landmarks
                                        # all_selected_faces_frame_txt  = remove_faces_by_index(all_detected_faces_frame_txt, discarded_faces_imgs_paths)
                                        all_discarded_faces_frame_txt = remove_faces_by_index(all_detected_faces_frame_txt, selected_faces_imgs_paths)

                                        if args.draw_bbox_lmks:
                                            print('        Drawing discarded bbox and landmarks...')
                                            probe_frame_bbox_lmks = draw_face_bbox_lmks(probe_frame_bbox_lmks, all_discarded_faces_frame_txt, bbox_color=(0,0,255), bbox_title='Discarded')    # JUST FOR VISUAL CHECK

                                        # blur discarded faces
                                        print('        Blurring discarded faces...')
                                        probe_frame = blur_faces_in_frame(probe_frame, all_discarded_faces_frame_txt)
                                    
                                    # save output frame with blurred faces
                                    path_output_frame_blurred_faces = os.path.join(args.output_frames_blured_faces, subj_name, video_name, os.path.basename(path_frame_probe_video))
                                    os.makedirs(os.path.dirname(path_output_frame_blurred_faces), exist_ok=True)
                                    print(f'        Saving output frame: \'{path_output_frame_blurred_faces}\'')
                                    cv2.imwrite(path_output_frame_blurred_faces, probe_frame)
                                    path_output_frame_selected_faces_txt = f"{os.path.splitext(path_output_frame_blurred_faces)[0]}.txt"
                                    print(f'        Saving output frame selected faces TXT: \'{path_output_frame_selected_faces_txt}\'')
                                    save_detected_faces_data(all_selected_faces_frame_txt, path_output_frame_selected_faces_txt)

                                    # save output frame with bbox and landmarks
                                    if args.draw_bbox_lmks and not probe_frame_bbox_lmks is None:
                                        path_output_frame_faces_bbox_lmks = os.path.join(f'{args.output_frames_blured_faces}_BBOX_LMK', subj_name, video_name, os.path.basename(path_frame_probe_video))
                                        os.makedirs(os.path.dirname(path_output_frame_faces_bbox_lmks), exist_ok=True)
                                        print(f'        Saving output frame with bbox and lmks: \'{path_output_frame_faces_bbox_lmks}\'')
                                        cv2.imwrite(path_output_frame_faces_bbox_lmks, probe_frame_bbox_lmks)

                                # sys.exit(0)    # frame

        else:
            print("    ---")
            print(f"    Skipping subj \'{subj_name}\' due to index constraints (begin_index_str: {begin_index_str}, end_index_str: {end_index_str})")

        # sys.exit(0)
        # if subj_name == '6': sys.exit(0)
        # if subj_name == '170': sys.exit(0)
        # if idx_probe_extracted_frames_subj_dir == 99: sys.exit(0)
        # if idx_probe_extracted_frames_subj_dir == 9999: sys.exit(0)

    print('\nFinished!\n')
