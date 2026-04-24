# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import os
import os.path as osp
import pickle

import numpy as np

NUM_JOINTS = 26
JOINTS_DIM = NUM_JOINTS * 2
MAX_BODIES = 2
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


def seq_translation(skes_joints):
    global_origins = np.zeros((len(skes_joints), 2), dtype=np.float32)
    for idx, ske_joints in enumerate(skes_joints):
        num_frames = ske_joints.shape[0]
        num_bodies = num_bodies_from_joints_dim(ske_joints.shape[1])
        if num_bodies == 2:
            missing_frames_1 = np.where(ske_joints[:, :JOINTS_DIM].sum(axis=1) == 0)[0]
            missing_frames_2 = np.where(ske_joints[:, JOINTS_DIM:].sum(axis=1) == 0)[0]
            cnt1 = len(missing_frames_1)
            cnt2 = len(missing_frames_2)

        i = 0
        while i < num_frames:
            if np.any(ske_joints[i] != 0):
                break
            i += 1

        if i == num_frames:
            continue

        if num_bodies == 1:
            body_offset = 0
        else:
            body_offset = None
            for offset in (0, JOINTS_DIM):
                left_hip = ske_joints[i, offset + LEFT_HIP_IDX * 2: offset + (LEFT_HIP_IDX + 1) * 2]
                right_hip = ske_joints[i, offset + RIGHT_HIP_IDX * 2: offset + (RIGHT_HIP_IDX + 1) * 2]
                if np.any(left_hip != 0) or np.any(right_hip != 0):
                    body_offset = offset
                    break
            if body_offset is None:
                body_offset = 0

        left_hip = ske_joints[i, body_offset + LEFT_HIP_IDX * 2: body_offset + (LEFT_HIP_IDX + 1) * 2]
        right_hip = ske_joints[i, body_offset + RIGHT_HIP_IDX * 2: body_offset + (RIGHT_HIP_IDX + 1) * 2]

        # Use the midpoint between the two hips as the new 2D origin.
        if np.any(left_hip != 0) and np.any(right_hip != 0):
            origin = np.copy((left_hip + right_hip) / 2.0)
        elif np.any(left_hip != 0):
            origin = np.copy(left_hip)
        elif np.any(right_hip != 0):
            origin = np.copy(right_hip)
        else:
            origin = np.copy(ske_joints[i, body_offset: body_offset + 2])
        global_origins[idx] = origin.astype(np.float32)

        for f in range(num_frames):
            if num_bodies == 1:
                ske_joints[f] -= np.tile(origin, NUM_JOINTS)
            else:
                ske_joints[f] -= np.tile(origin, NUM_JOINTS * MAX_BODIES)

        if (num_bodies == 2) and (cnt1 > 0):
            ske_joints[missing_frames_1, :JOINTS_DIM] = np.zeros((cnt1, JOINTS_DIM), dtype=np.float32)

        if (num_bodies == 2) and (cnt2 > 0):
            ske_joints[missing_frames_2, JOINTS_DIM:] = np.zeros((cnt2, JOINTS_DIM), dtype=np.float32)

        skes_joints[idx] = ske_joints

    return skes_joints, global_origins


def align_frames(skes_joints, frames_cnt):
    num_skes = len(skes_joints)
    max_num_frames = frames_cnt.max()
    aligned_skes_joints = np.zeros(
        (num_skes, max_num_frames, JOINTS_DIM * MAX_BODIES), dtype=np.float32
    )

    for idx, ske_joints in enumerate(skes_joints):
        num_frames = ske_joints.shape[0]
        num_bodies = num_bodies_from_joints_dim(ske_joints.shape[1])
        if num_bodies == 1:
            aligned_skes_joints[idx, :num_frames] = np.hstack(
                (ske_joints, np.zeros_like(ske_joints))
            )
        else:
            aligned_skes_joints[idx, :num_frames] = ske_joints

    return aligned_skes_joints


def align_confidence(skes_confidence, frames_cnt):
    num_skes = len(skes_confidence)
    max_num_frames = frames_cnt.max()
    aligned_confidence = np.zeros(
        (num_skes, max_num_frames, MAX_BODIES, NUM_JOINTS, 1), dtype=np.float32
    )

    for idx, confidence in enumerate(skes_confidence):
        num_frames = confidence.shape[0]
        num_bodies = 1 if confidence.ndim == 3 else 2
        if num_bodies == 1:
            aligned_confidence[idx, :num_frames, 0] = confidence
        else:
            aligned_confidence[idx, :num_frames] = confidence

    return aligned_confidence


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


def save_dataset(skes_joints, skes_confidence, label, frames_cnt, skes_name, global_origin_xy, save_name):
    labels_vector = one_hot_vector(label)
    np.savez(
        save_name,
        x=skes_joints,
        y=labels_vector,
        label=label,
        confidence=skes_confidence,
        frames_cnt=frames_cnt,
        names=np.array(skes_name, dtype=str),
        global_origin_xy=global_origin_xy.astype(np.float32),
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
    skes_joints, global_origin_xy = seq_translation(skes_joints)
    skes_joints = align_frames(skes_joints, frames_cnt)
    skes_confidence = align_confidence(skes_confidence, frames_cnt)

    if not (len(label) == len(frames_cnt) == len(skes_name) == len(skes_joints) == len(skes_confidence)):
        raise ValueError('So luong mau trong label/skes_name/frames/joints/confidence khong khop nhau.')

    save_dataset(
        skes_joints,
        skes_confidence,
        label,
        frames_cnt,
        skes_name,
        global_origin_xy,
        'dataset_2d_full.npz',
    )
