# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import os
import os.path as osp
import pickle
from collections import defaultdict

import numpy as np

NUM_JOINTS = 26
JOINTS_DIM = NUM_JOINTS * 2
LEFT_HIP_IDX = 11
RIGHT_HIP_IDX = 12

root_path = './'
stat_path = osp.join(root_path, 'statistics')
camera_file = osp.join(stat_path, 'camera.txt')
performer_file = osp.join(stat_path, 'performer.txt')
label_file = osp.join(stat_path, 'label.txt')
skes_name_file = osp.join(stat_path, 'skes_available_name.txt')
 
denoised_path = osp.join(root_path, 'denoised_data')
raw_skes_joints_pkl = osp.join(denoised_path, 'raw_denoised_joints_2d.pkl')
raw_skes_confidence_pkl = osp.join(denoised_path, 'raw_denoised_confidence_2d.pkl')
frames_file = osp.join(denoised_path, 'frames_cnt_2d.txt')

save_path = './'


if not osp.exists(save_path):
    os.mkdir(save_path)


def num_bodies_from_joints_dim(joints_dim):
    return max(1, joints_dim // JOINTS_DIM)


def infer_max_bodies(skes_joints):
    return max(num_bodies_from_joints_dim(ske_joints.shape[1]) for ske_joints in skes_joints)


def seq_translation(skes_joints):
    # Keep the raw frame tensors here; hip-centering now happens per person/frame
    # after the body split so each subject is normalized around its own hip center.
    global_origins = np.zeros((len(skes_joints), 2), dtype=np.float32)
    return skes_joints, global_origins


def fill_missing_joints(body_joints, body_conf):
    num_frames = body_joints.shape[0]
    joints = body_joints.reshape(num_frames, NUM_JOINTS, 2)
    conf = body_conf.reshape(num_frames, NUM_JOINTS)

    for frame_idx in range(num_frames):
        for j in range(NUM_JOINTS):
            if conf[frame_idx, j] > 0 and np.any(joints[frame_idx, j] != 0):
                continue

            if frame_idx > 0:
                prev = joints[frame_idx - 1, j]
                prev_c = conf[frame_idx - 1, j]
                if prev_c > 0 and np.any(prev != 0):
                    joints[frame_idx, j] = prev
                    conf[frame_idx, j] = prev_c
                    continue

            left_conf = conf[frame_idx, LEFT_HIP_IDX]
            right_conf = conf[frame_idx, RIGHT_HIP_IDX]
            if left_conf > 0 and right_conf > 0:
                hip_center = (joints[frame_idx, LEFT_HIP_IDX] + joints[frame_idx, RIGHT_HIP_IDX]) / 2.0
            elif left_conf > 0:
                hip_center = joints[frame_idx, LEFT_HIP_IDX]
            elif right_conf > 0:
                hip_center = joints[frame_idx, RIGHT_HIP_IDX]
            elif frame_idx > 0:
                pl = joints[frame_idx - 1, LEFT_HIP_IDX]
                pr = joints[frame_idx - 1, RIGHT_HIP_IDX]
                plc = conf[frame_idx - 1, LEFT_HIP_IDX]
                prc = conf[frame_idx - 1, RIGHT_HIP_IDX]
                if plc > 0 and prc > 0:
                    hip_center = (pl + pr) / 2.0
                elif plc > 0:
                    hip_center = pl
                elif prc > 0:
                    hip_center = pr
                else:
                    continue
            else:
                continue

            joints[frame_idx, j] = hip_center
            conf[frame_idx, j] = 1.0

    return joints.reshape(num_frames, NUM_JOINTS * 2), conf.reshape(num_frames, NUM_JOINTS, 1)


def normalize_body_to_hip_center(body_joints, body_conf):
    normalized_joints = body_joints.copy()
    num_frames = normalized_joints.shape[0]
    hip_origins = np.zeros((num_frames, 2), dtype=np.float32)
    last_origin = None

    for frame_idx in range(num_frames):
        frame = normalized_joints[frame_idx].reshape(NUM_JOINTS, 2)
        frame_conf = body_conf[frame_idx].reshape(NUM_JOINTS)

        left_valid = frame_conf[LEFT_HIP_IDX] > 0 and np.any(frame[LEFT_HIP_IDX] != 0)
        right_valid = frame_conf[RIGHT_HIP_IDX] > 0 and np.any(frame[RIGHT_HIP_IDX] != 0)

        if left_valid and right_valid:
            origin = (frame[LEFT_HIP_IDX] + frame[RIGHT_HIP_IDX]) / 2.0
        elif left_valid:
            origin = frame[LEFT_HIP_IDX].copy()
        elif right_valid:
            origin = frame[RIGHT_HIP_IDX].copy()
        elif last_origin is not None:
            origin = last_origin.copy()
        else:
            valid_joints = frame_conf > 0
            if np.any(valid_joints):
                origin = frame[valid_joints].mean(axis=0)
            else:
                origin = np.zeros(2, dtype=np.float32)

        frame -= origin
        normalized_joints[frame_idx] = frame.reshape(JOINTS_DIM)
        hip_origins[frame_idx] = origin.astype(np.float32)
        last_origin = origin.astype(np.float32)

    return normalized_joints, hip_origins


def align_frames(skes_joints, frames_cnt):
    num_skes = len(skes_joints)
    max_num_frames = frames_cnt.max()
    max_joints_dim = max(ske_joints.shape[1] for ske_joints in skes_joints)
    aligned_skes_joints = np.zeros(
        (num_skes, max_num_frames, max_joints_dim), dtype=np.float32
    )

    for idx, ske_joints in enumerate(skes_joints):
        num_frames = ske_joints.shape[0]
        joints_dim = ske_joints.shape[1]
        aligned_skes_joints[idx, :num_frames, :joints_dim] = ske_joints

    return aligned_skes_joints


def align_confidence(skes_confidence, frames_cnt, max_bodies):
    num_skes = len(skes_confidence)
    max_num_frames = frames_cnt.max()
    aligned_confidence = np.zeros(
        (num_skes, max_num_frames, max_bodies, NUM_JOINTS, 1), dtype=np.float32
    )

    for idx, confidence in enumerate(skes_confidence):
        num_frames = confidence.shape[0]
        num_bodies = 1 if confidence.ndim == 3 else min(confidence.shape[1], max_bodies)
        if num_bodies == 1:
            aligned_confidence[idx, :num_frames, 0] = confidence
        else:
            aligned_confidence[idx, :num_frames, :num_bodies] = confidence[:, :num_bodies]

    return aligned_confidence


def build_person_level_samples(skes_joints, skes_confidence, frames_cnt, skes_name, label):
    person_joints = []
    person_confidence = []
    person_frames = []
    person_names = []
    person_labels = []
    per_video = defaultdict(list)

    for video_idx, (video_joints, video_conf, video_name, video_label) in enumerate(
        zip(skes_joints, skes_confidence, skes_name, label)
    ):
        total_frames = int(frames_cnt[video_idx])
        total_frames = min(total_frames, video_joints.shape[0])
        if total_frames <= 0:
            continue

        body_slots_from_joints = num_bodies_from_joints_dim(video_joints.shape[1])
        body_slots_from_conf = 1 if video_conf.ndim == 3 else video_conf.shape[1]
        num_bodies = min(body_slots_from_joints, body_slots_from_conf)

        for body_idx in range(num_bodies):
            col_start = body_idx * JOINTS_DIM
            col_end = col_start + JOINTS_DIM
            body_joints = video_joints[:total_frames, col_start:col_end].astype(np.float32)
            if body_joints.shape[1] != JOINTS_DIM:
                continue

            if video_conf.ndim == 3:
                body_conf = video_conf[:total_frames].astype(np.float32)
            else:
                body_conf = video_conf[:total_frames, body_idx].astype(np.float32)
            body_conf = body_conf.reshape(total_frames, NUM_JOINTS, 1)

            valid_mask = np.logical_or(
                np.any(body_joints != 0, axis=1),
                np.any(body_conf != 0, axis=(1, 2)),
            )
            if not np.any(valid_mask):
                continue

            valid_ratio = np.sum(valid_mask) / total_frames
            if valid_ratio < 0.3:
                continue

            # Trim to only frames with valid data
            body_joints = body_joints[valid_mask]
            body_conf = body_conf[valid_mask]
            total_frames = len(body_joints)

            body_joints, body_conf = fill_missing_joints(body_joints, body_conf)
            body_joints, _ = normalize_body_to_hip_center(body_joints, body_conf)

            sample_name = f"{video_name}__p{body_idx:02d}"
            sample = {
                "joints": body_joints,
                "confidence": body_conf,
                "frames_cnt": total_frames,
                "name": sample_name,
                "label": int(video_label),
            }
            per_video[str(video_name)].append(sample)
            person_joints.append(body_joints)
            person_confidence.append(body_conf)
            person_frames.append(total_frames)
            person_names.append(sample_name)
            person_labels.append(int(video_label))

    return (
        person_joints,
        person_confidence,
        np.asarray(person_labels, dtype=int),
        np.asarray(person_frames, dtype=int),
        person_names,
        per_video,
    )


def one_hot_vector(labels):
    num_skes = len(labels)
    num_classes = int(labels.max()) + 1
    labels_vector = np.zeros((num_skes, num_classes), dtype=np.float32)
    for idx, label in enumerate(labels):
        labels_vector[idx, label] = 1

    return labels_vector


def sync_processed_samples(skes_name, label, raw_skes_data):
    kept_names = []
    kept_labels = []
    raw_idx = 0

    for name, sample_label in zip(skes_name, label):
        if raw_idx >= len(raw_skes_data):
            break

        basename = osp.basename(name.replace('\\', '/'))
        if basename == raw_skes_data[raw_idx]['name']:
            kept_names.append(name)
            kept_labels.append(sample_label)
            raw_idx += 1

    if raw_idx != len(raw_skes_data):
        raise ValueError('Khong dong bo duoc statistics voi raw_skes_data_2d.pkl.')

    return kept_names, np.asarray(kept_labels, dtype=int)


def load_labels_and_names(raw_skes_data):
    has_label_file = osp.exists(label_file)
    has_skes_name_file = osp.exists(skes_name_file)

    if has_label_file and has_skes_name_file:
        label = np.loadtxt(label_file, dtype=int)
        if label.ndim == 0:
            label = np.array([label])

        with open(skes_name_file, 'r', encoding='utf-8') as fr:
            skes_name = [line.strip() for line in fr if line.strip()]

        return sync_processed_samples(skes_name, label, raw_skes_data)

    # Fallback for unlabeled datasets: keep raw sequence order and assign class 0.
    fallback_names = [sample['name'] for sample in raw_skes_data]
    fallback_labels = np.zeros(len(raw_skes_data), dtype=int)
    print(
        'Statistics labels/names not found. '
        'Using default metadata from raw_skes_data_2d.pkl with label=0.'
    )
    return fallback_names, fallback_labels


def save_dataset(skes_joints, skes_confidence, label, frames_cnt, skes_name, save_name):
    labels_vector = one_hot_vector(label)
    np.savez(
        save_name,
        x=skes_joints,
        y=labels_vector,
        label=label,
        confidence=skes_confidence,
        frames_cnt=frames_cnt,
        names=np.array(skes_name, dtype=str),
    )


def align_person_samples(person_joints, person_confidence, person_frames):
    if len(person_joints) == 0:
        raise ValueError("Khong co person nao duoc trich xuat de luu NPZ.")

    num_samples = len(person_joints)
    max_frames = int(person_frames.max())
    aligned_joints = np.zeros((num_samples, max_frames, JOINTS_DIM), dtype=np.float32)
    aligned_conf = np.zeros((num_samples, max_frames, 1, NUM_JOINTS, 1), dtype=np.float32)

    for idx, (joints, conf, n_frames) in enumerate(zip(person_joints, person_confidence, person_frames)):
        aligned_joints[idx, :n_frames] = joints[:n_frames]
        aligned_conf[idx, :n_frames, 0] = conf[:n_frames]

    return aligned_joints, aligned_conf


def save_per_person_npz(per_video_samples, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for _, samples in per_video_samples.items():
        for sample in samples:
            frames = np.asarray([sample["frames_cnt"]], dtype=int)
            labels = np.asarray([sample["label"]], dtype=int)
            names = [sample["name"]]
            x, confidence = align_person_samples([sample["joints"]], [sample["confidence"]], frames)
            save_dataset(
                x,
                confidence,
                labels,
                frames,
                names,
                osp.join(output_dir, f"{sample['name']}.npz"),
            )


if __name__ == '__main__':
    with open(raw_skes_joints_pkl, 'rb') as fr:
        skes_joints = pickle.load(fr)

    with open(raw_skes_confidence_pkl, 'rb') as fr:
        skes_confidence = pickle.load(fr)

    with open(osp.join(root_path, 'raw_data', 'raw_skes_data_2d.pkl'), 'rb') as fr:
        raw_skes_data = pickle.load(fr)

    frames_cnt = np.loadtxt(frames_file, dtype=int)
    if frames_cnt.ndim == 0:
        frames_cnt = np.array([frames_cnt])

    skes_name, label = load_labels_and_names(raw_skes_data)

    if len(frames_cnt) != len(raw_skes_data):
        raise ValueError('frames_cnt_2d.txt khong khop voi raw_skes_data_2d.pkl.')
    skes_joints, _ = seq_translation(skes_joints)
    if not (len(label) == len(frames_cnt) == len(skes_name) == len(skes_joints) == len(skes_confidence)):
        raise ValueError('So luong mau trong label/skes_name/frames/joints/confidence khong khop nhau.')

    (
        person_joints,
        person_confidence,
        person_labels,
        person_frames,
        person_names,
        per_video_samples,
    ) = build_person_level_samples(skes_joints, skes_confidence, frames_cnt, skes_name, label)
    aligned_person_joints, aligned_person_confidence = align_person_samples(
        person_joints, person_confidence, person_frames
    )

    save_dataset(
        aligned_person_joints,
        aligned_person_confidence,
        person_labels,
        person_frames,
        person_names,
        'dataset_2d_full.npz',
    )
    save_per_person_npz(per_video_samples, osp.join(save_path, 'dataset_per_person'))
