# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
import os
import os.path as osp
import pickle
import logging

import numpy as np

NUM_JOINTS = 26
JOINTS_DIM = NUM_JOINTS * 2


root_path = './'
raw_data_file = osp.join(root_path, 'raw_data', 'raw_skes_data_2d.pkl')
save_path = osp.join(root_path, 'denoised_data')

if not osp.exists(save_path):
    os.mkdir(save_path)

actors_info_dir = osp.join(save_path, 'actors_info_2d')
if not osp.exists(actors_info_dir):
    os.mkdir(actors_info_dir)

missing_count = 0
noise_len_thres = 11
noise_spr_thres1 = 0.8
noise_spr_thres2 = 0.69754

noise_len_logger = logging.getLogger('noise_length_2d')
noise_len_logger.setLevel(logging.INFO)
noise_len_logger.addHandler(logging.FileHandler(osp.join(save_path, 'noise_length_2d.log')))
noise_len_logger.info('{:^20}\t{:^17}\t{:^8}\t{}'.format('Skeleton', 'bodyID', 'Motion', 'Length'))

noise_spr_logger = logging.getLogger('noise_spread_2d')
noise_spr_logger.setLevel(logging.INFO)
noise_spr_logger.addHandler(logging.FileHandler(osp.join(save_path, 'noise_spread_2d.log')))
noise_spr_logger.info('{:^20}\t{:^17}\t{:^8}\t{:^8}'.format('Skeleton', 'bodyID', 'Motion', 'Rate'))

fail_logger_1 = logging.getLogger('noise_outliers_1_2d')
fail_logger_1.setLevel(logging.INFO)
fail_logger_1.addHandler(logging.FileHandler(osp.join(save_path, 'denoised_failed_1_2d.log')))

fail_logger_2 = logging.getLogger('noise_outliers_2_2d')
fail_logger_2.setLevel(logging.INFO)
fail_logger_2.addHandler(logging.FileHandler(osp.join(save_path, 'denoised_failed_2_2d.log')))

missing_skes_logger = logging.getLogger('missing_frames_2d')
missing_skes_logger.setLevel(logging.INFO)
missing_skes_logger.addHandler(logging.FileHandler(osp.join(save_path, 'missing_skes_2d.log')))
missing_skes_logger.info('{:^20}\t{}\t{}'.format('Skeleton', 'num_frames', 'num_missing'))


def denoising_by_length(ske_name, bodies_data):
    noise_info = str()
    new_bodies_data = bodies_data.copy()
    for (body_id, body_data) in new_bodies_data.items():
        length = len(body_data['interval'])
        motion = body_data.get('motion', 0.0)
        if length <= noise_len_thres:
            noise_info += 'Filter out: %s, %d (length).\n' % (body_id, length)
            noise_len_logger.info(
                '{}\t{}\t{:.6f}\t{:^6d}'.format(ske_name, body_id, motion, length)
            )
            del bodies_data[body_id]
    if noise_info != '':
        noise_info += '\n'

    return bodies_data, noise_info


def get_valid_frames_by_spread(points):
    num_frames = points.shape[0]
    valid_frames = []
    for i in range(num_frames):
        x = points[i, :, 0]
        y = points[i, :, 1]
        if (y.max() - y.min()) == 0:
            valid_frames.append(i)
            continue
        if (x.max() - x.min()) <= noise_spr_thres1 * (y.max() - y.min()):
            valid_frames.append(i)
    return valid_frames


def denoising_by_spread(ske_name, bodies_data):
    noise_info = str()

    new_bodies_data = bodies_data.copy()
    for (body_id, body_data) in new_bodies_data.items():
        if len(bodies_data) == 1:
            break

        valid_frames = get_valid_frames_by_spread(body_data['joints'].reshape(-1, NUM_JOINTS, 2))
        num_frames = len(body_data['interval'])
        num_noise = num_frames - len(valid_frames)
        if num_noise == 0:
            continue

        ratio = num_noise / float(num_frames)
        motion = body_data.get('motion', 0.0)
        if ratio >= noise_spr_thres2:
            del bodies_data[body_id]
            noise_info += 'Filter out: %s (spread rate >= %.2f).\n' % (body_id, noise_spr_thres2)
            noise_spr_logger.info('%s\t%s\t%.6f\t%.6f' % (ske_name, body_id, motion, ratio))
        else:
            joints = body_data['joints'].reshape(-1, NUM_JOINTS, 2)[valid_frames]
            body_data['motion'] = min(motion, np.sum(np.var(joints.reshape(-1, 2), axis=0)))
            noise_info += '%s: motion %.6f -> %.6f\n' % (body_id, motion, body_data['motion'])

    if noise_info != '':
        noise_info += '\n'

    return bodies_data, noise_info


def denoising_bodies_data(bodies_data):
    ske_name = bodies_data['name']
    bodies_data = bodies_data['data']

    bodies_data, noise_info_len = denoising_by_length(ske_name, bodies_data)

    if len(bodies_data) == 1:
        return list(bodies_data.items()), noise_info_len

    bodies_data, noise_info_spr = denoising_by_spread(ske_name, bodies_data)

    if len(bodies_data) == 1:
        return list(bodies_data.items()), noise_info_len + noise_info_spr

    bodies_motion = []
    for (body_id, body_data) in bodies_data.items():
        bodies_motion.append((body_id, body_data.get('motion', 0.0)))
    bodies_motion = sorted(bodies_motion, key=lambda x: x[1], reverse=True)

    denoised_bodies_data = []
    for (body_id, _) in bodies_motion:
        denoised_bodies_data.append((body_id, bodies_data[body_id]))

    return denoised_bodies_data, noise_info_len + noise_info_spr


def get_one_actor_points(body_data, num_frames):
    joints = np.zeros((num_frames, JOINTS_DIM), dtype=np.float32)
    confidence = np.zeros((num_frames, NUM_JOINTS, 1), dtype=np.float32)
    start, end = body_data['interval'][0], body_data['interval'][-1]
    joints[start:end + 1] = body_data['joints'].reshape(-1, JOINTS_DIM)
    confidence[start:end + 1] = body_data['confidence'].reshape(-1, NUM_JOINTS, 1)

    return joints, confidence


def remove_missing_frames(ske_name, joints, confidence):
    num_frames = joints.shape[0]

    valid_mask = np.logical_or(joints.sum(axis=1) != 0, confidence.reshape(num_frames, -1).sum(axis=1) != 0)
    valid_indices = np.where(valid_mask)[0]
    missing_indices = np.where(~valid_mask)[0]
    num_missing = len(missing_indices)

    if num_missing > 0:
        joints = joints[valid_indices]
        confidence = confidence[valid_indices]
        global missing_count
        missing_count += 1
        missing_skes_logger.info('{}\t{:^10d}\t{:^11d}'.format(ske_name, num_frames, num_missing))

    return joints, confidence


def get_bodies_info(bodies_data):
    bodies_info = '{:^17}\t{}\t{:^8}\n'.format('bodyID', 'Interval', 'Motion')
    for (body_id, body_data) in bodies_data.items():
        start, end = body_data['interval'][0], body_data['interval'][-1]
        motion = body_data.get('motion', 0.0)
        bodies_info += '{}\t{:^8}\t{:f}\n'.format(body_id, str([start, end]), motion)

    return bodies_info + '\n'


def get_two_actors_points(bodies_data):
    ske_name = bodies_data['name']
    num_frames = bodies_data['num_frames']
    bodies_info = get_bodies_info(bodies_data['data'])

    bodies_data, noise_info = denoising_bodies_data(bodies_data)
    bodies_info += noise_info

    if len(bodies_data) == 0:
        fail_logger_1.info('%s\tall bodies removed after denoising', ske_name)
        joints = np.zeros((num_frames, JOINTS_DIM * 2), dtype=np.float32)
        confidence = np.zeros((num_frames, 2, NUM_JOINTS, 1), dtype=np.float32)
        bodies_info += 'All bodies were removed after denoising.'
        with open(osp.join(actors_info_dir, ske_name + '.txt'), 'w') as fw:
            fw.write(bodies_info + '\n')
        return joints, confidence

    if len(bodies_data) == 1:
        body_id, body_data = bodies_data[0]
        joints, confidence = get_one_actor_points(body_data, num_frames)
        bodies_info += 'Main actor: %s' % body_id
    else:
        joints = np.zeros((num_frames, JOINTS_DIM * 2), dtype=np.float32)
        confidence = np.zeros((num_frames, 2, NUM_JOINTS, 1), dtype=np.float32)

        body_id, actor1 = bodies_data[0]
        start1, end1 = actor1['interval'][0], actor1['interval'][-1]
        joints[start1:end1 + 1, :JOINTS_DIM] = actor1['joints'].reshape(-1, JOINTS_DIM)
        confidence[start1:end1 + 1, 0] = actor1['confidence'].reshape(-1, NUM_JOINTS, 1)
        actor1_info = '{:^17}\t{}\t{:^8}\n'.format('Actor1', 'Interval', 'Motion') + \
                      '{}\t{:^8}\t{:f}\n'.format(body_id, str([start1, end1]), actor1['motion'])
        del bodies_data[0]

        actor2_info = '{:^17}\t{}\t{:^8}\n'.format('Actor2', 'Interval', 'Motion')
        start2, end2 = [0, 0]

        while len(bodies_data) > 0:
            body_id, actor = bodies_data[0]
            start, end = actor['interval'][0], actor['interval'][-1]
            if min(end1, end) - max(start1, start) <= 0:
                joints[start:end + 1, :JOINTS_DIM] = actor['joints'].reshape(-1, JOINTS_DIM)
                confidence[start:end + 1, 0] = actor['confidence'].reshape(-1, NUM_JOINTS, 1)
                actor1_info += '{}\t{:^8}\t{:f}\n'.format(body_id, str([start, end]), actor['motion'])
                start1 = min(start, start1)
                end1 = max(end, end1)
            elif min(end2, end) - max(start2, start) <= 0:
                joints[start:end + 1, JOINTS_DIM:] = actor['joints'].reshape(-1, JOINTS_DIM)
                confidence[start:end + 1, 1] = actor['confidence'].reshape(-1, NUM_JOINTS, 1)
                actor2_info += '{}\t{:^8}\t{:f}\n'.format(body_id, str([start, end]), actor['motion'])
                start2 = min(start, start2)
                end2 = max(end, end2)
            del bodies_data[0]

        bodies_info += ('\n' + actor1_info + '\n' + actor2_info)

    with open(osp.join(actors_info_dir, ske_name + '.txt'), 'w') as fw:
        fw.write(bodies_info + '\n')

    return joints, confidence


def get_raw_denoised_data_2d():
    with open(raw_data_file, 'rb') as fr:
        raw_skes_data = pickle.load(fr)

    num_skes = len(raw_skes_data)
    print('Found %d available skeleton sequences.' % num_skes)

    raw_denoised_joints = []
    raw_denoised_confidence = []
    frames_cnt = []

    for (idx, bodies_data) in enumerate(raw_skes_data):
        ske_name = bodies_data['name']
        print('Processing %s' % ske_name)
        num_bodies = len(bodies_data['data'])

        if num_bodies == 1:
            num_frames = bodies_data['num_frames']
            body_data = list(bodies_data['data'].values())[0]
            joints, confidence = get_one_actor_points(body_data, num_frames)
        else:
            joints, confidence = get_two_actors_points(bodies_data)
            joints, confidence = remove_missing_frames(ske_name, joints, confidence)
            num_frames = joints.shape[0]

        raw_denoised_joints.append(joints)
        raw_denoised_confidence.append(confidence)
        frames_cnt.append(num_frames)

        if (idx + 1) % 1000 == 0:
            print(
                'Processed: %.2f%% (%d / %d), Missing count: %d'
                % (100.0 * (idx + 1) / num_skes, idx + 1, num_skes, missing_count)
            )

    raw_skes_joints_pkl = osp.join(save_path, 'raw_denoised_joints_2d.pkl')
    with open(raw_skes_joints_pkl, 'wb') as f:
        pickle.dump(raw_denoised_joints, f, pickle.HIGHEST_PROTOCOL)

    raw_skes_confidence_pkl = osp.join(save_path, 'raw_denoised_confidence_2d.pkl')
    with open(raw_skes_confidence_pkl, 'wb') as f:
        pickle.dump(raw_denoised_confidence, f, pickle.HIGHEST_PROTOCOL)

    frames_cnt = np.array(frames_cnt, dtype=int)
    np.savetxt(osp.join(save_path, 'frames_cnt_2d.txt'), frames_cnt, fmt='%d')

    print('Saved raw denoised 2D positions of {} frames into {}'.format(np.sum(frames_cnt),
                                                                        raw_skes_joints_pkl))
    print('Found %d files that have missing data' % missing_count)


if __name__ == '__main__':
    get_raw_denoised_data_2d()
