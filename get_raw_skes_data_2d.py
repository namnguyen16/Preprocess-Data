# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import logging
import os
import os.path as osp
import pickle
from glob import glob

import numpy as np


def build_skeleton_index(skes_path):
    pattern = osp.join(skes_path, '**', '*.skeleton')
    skeleton_files = sorted(glob(pattern, recursive=True))
    relative_index = {}
    basename_index = {}

    for path in skeleton_files:
        rel_path = osp.relpath(path, skes_path)
        rel_no_ext = osp.splitext(rel_path)[0].replace('\\', '/')
        base_no_ext = osp.splitext(osp.basename(path))[0]

        relative_index[rel_no_ext] = path
        basename_index.setdefault(base_no_ext, []).append(path)

    return relative_index, basename_index


def resolve_skeleton_file(skes_path, ske_name, relative_index, basename_index):
    normalized = ske_name.replace('\\', '/')
    if normalized.endswith('.skeleton'):
        normalized = osp.splitext(normalized)[0].replace('\\', '/')

    if normalized in relative_index:
        return relative_index[normalized], osp.basename(normalized)

    matches = basename_index.get(osp.basename(normalized), [])
    if len(matches) == 1:
        path = matches[0]
        return path, osp.splitext(osp.basename(path))[0]

    if len(matches) > 1:
        raise ValueError(
            "Nhieu file .skeleton cung ten '%s'. Hay ghi ro thu muc trong skes_available_name.txt."
            % osp.basename(normalized)
        )

    raise FileNotFoundError("Khong tim thay skeleton cho '%s' trong %s" % (ske_name, skes_path))


def get_raw_bodies_data_2d(
    skes_path, ske_name, relative_index, basename_index, frames_drop_skes, frames_drop_logger
):
    """
    Get raw 2D bodies data from a skeleton sequence.

    Expected .skeleton layout:
      line 1: num_frames
      for each frame:
        line: num_bodies
        for each body:
          line: body_track_id
          line: num_joints
          next num_joints lines: "x y conf"

    Return:
      a dict for a skeleton sequence with 3 key-value pairs:
        - name: the skeleton filename.
        - data: a dict which stores raw data of each body.
        - num_frames: the number of valid frames.
    """
    ske_file, seq_name = resolve_skeleton_file(skes_path, ske_name, relative_index, basename_index)
    print('Reading data from %s' % ske_file[-29:])

    with open(ske_file, 'r') as fr:
        str_data = fr.readlines()

    num_frames = int(str_data[0].strip('\r\n'))
    frames_drop = []
    bodies_data = {}
    valid_frames = -1
    current_line = 1

    for f in range(num_frames):
        num_bodies = int(str_data[current_line].strip('\r\n'))
        current_line += 1

        if num_bodies == 0:
            frames_drop.append(f)
            continue

        valid_frames += 1

        for b in range(num_bodies):
            body_id = str_data[current_line].strip('\r\n').split()[0]
            current_line += 1

            num_joints = int(str_data[current_line].strip('\r\n'))
            current_line += 1

            joints = np.zeros((num_joints, 2), dtype=np.float32)
            confidence = np.zeros((num_joints, 1), dtype=np.float32)

            for j in range(num_joints):
                temp_str = str_data[current_line].strip('\r\n').split()
                if len(temp_str) < 2:
                    raise ValueError(
                        'Invalid joint line in %s at frame %d, body %d, joint %d'
                        % (seq_name, f, b, j)
                    )

                joints[j, :] = np.array(temp_str[:2], dtype=np.float32)
                if len(temp_str) >= 3:
                    confidence[j, 0] = np.float32(temp_str[2])
                current_line += 1

            if body_id not in bodies_data:
                body_data = {
                    'joints': joints,
                    'confidence': confidence,
                    'interval': [valid_frames],
                    'track_id': body_id,
                }
            else:
                body_data = bodies_data[body_id]
                body_data['joints'] = np.vstack((body_data['joints'], joints))
                body_data['confidence'] = np.vstack((body_data['confidence'], confidence))
                pre_frame_idx = body_data['interval'][-1]
                body_data['interval'].append(pre_frame_idx + 1)

            bodies_data[body_id] = body_data

    num_frames_drop = len(frames_drop)
    if num_frames_drop >= num_frames:
        frames_drop_logger.warning(
            'Skipping %s: all %d frames are missing or lost.\n', seq_name, num_frames
        )
        return None

    if num_frames_drop > 0:
        frames_drop_skes[seq_name] = np.array(frames_drop, dtype=int)
        frames_drop_logger.info(
            '{}: {} frames missed: {}\n'.format(seq_name, num_frames_drop, frames_drop)
        )

    if len(bodies_data) > 1:
        for body_data in bodies_data.values():
            body_data['motion'] = np.sum(np.var(body_data['joints'], axis=0))

    return {'name': seq_name, 'data': bodies_data, 'num_frames': num_frames - num_frames_drop}


def get_raw_skes_data_2d():
    relative_index, basename_index = build_skeleton_index(skes_path)

    if osp.exists(skes_name_file):
        with open(skes_name_file, 'r', encoding='utf-8') as fr:
            skes_name = np.array([line.strip() for line in fr if line.strip()], dtype=str)
    else:
        skes_name = np.array(
            sorted(relative_index.keys()),
            dtype=str,
        )
        print('skes_available_name.txt not found, scanning skeleton folder recursively.')

    num_files = skes_name.size
    print('Found %d available skeleton files.' % num_files)

    raw_skes_data = []
    frames_cnt = np.zeros(num_files, dtype=int)
    valid_idx = 0

    for (idx, ske_name) in enumerate(skes_name):
        bodies_data = get_raw_bodies_data_2d(
            skes_path,
            ske_name,
            relative_index,
            basename_index,
            frames_drop_skes,
            frames_drop_logger,
        )
        if bodies_data is None:
            continue

        raw_skes_data.append(bodies_data)
        frames_cnt[valid_idx] = bodies_data['num_frames']
        valid_idx += 1
        if (idx + 1) % 1000 == 0:
            print(
                'Processed: %.2f%% (%d / %d)'
                % (100.0 * (idx + 1) / num_files, idx + 1, num_files)
            )

    frames_cnt = frames_cnt[:valid_idx]

    with open(save_data_pkl, 'wb') as fw:
        pickle.dump(raw_skes_data, fw, pickle.HIGHEST_PROTOCOL)
    np.savetxt(osp.join(save_path, 'raw_data', 'frames_cnt.txt'), frames_cnt, fmt='%d')

    print('Saved raw 2D bodies data into %s' % save_data_pkl)
    print('Total frames: %d' % np.sum(frames_cnt))

    with open(frames_drop_pkl, 'wb') as fw:
        pickle.dump(frames_drop_skes, fw, pickle.HIGHEST_PROTOCOL)


if __name__ == '__main__':
    save_path = './'

    skes_path = r"C:\Projects\preprocessing\skeletons"
    stat_path = osp.join(save_path, 'statistics')
    if not osp.exists('./raw_data'):
        os.makedirs('./raw_data')

    skes_name_file = osp.join(stat_path, 'skes_available_name.txt')
    save_data_pkl = osp.join(save_path, 'raw_data', 'raw_skes_data_2d.pkl')
    frames_drop_pkl = osp.join(save_path, 'raw_data', 'frames_drop_skes_2d.pkl')

    frames_drop_logger = logging.getLogger('frames_drop_2d')
    frames_drop_logger.setLevel(logging.INFO)
    frames_drop_logger.addHandler(
        logging.FileHandler(osp.join(save_path, 'raw_data', 'frames_drop_2d.log'))
    )
    frames_drop_skes = {}

    get_raw_skes_data_2d()
