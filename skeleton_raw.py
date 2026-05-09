import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
from pathlib import Path

INPUT_ROOT = Path("./data")
OUTPUT_ROOT = Path("./skeletons")
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}

MIN_VALID_JOINTS = 15
MAX_PERSON = 6
NUM_JOINT = 26

TARGET_FPS = 30.0
DETECT_CONF_THRES = 0.6
CONF_THRES = 0.6
REASSOC_MAX_GAP = 60
REASSOC_MAX_CENTER_DIST = 500.0
REASSOC_MAX_POSE_DIST = 0.5
MIN_BBOX_AREA_PX = 0.0
MIN_BBOX_AREA_RATIO = 0.00
MIN_BBOX_ASPECT_RATIO = 0.05
MAX_BBOX_ASPECT_RATIO = 20.0

INPUT_W = 192
INPUT_H = 256
SIMCC_SPLIT_RATIO = 2.0

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

BASE_DIR = Path(__file__).resolve().parent
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"
RTMPOSE_MODEL_PATH = BASE_DIR / "models" / "rtmpose_s.onnx"
TRACKER_CONFIG = str(BASE_DIR / "configs" / "bytetrack_strong.yaml")

pose_session = ort.InferenceSession(
    str(RTMPOSE_MODEL_PATH),
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
pose_input_name = pose_session.get_inputs()[0].name


def preprocess_pose_input(img):
    img = img.astype(np.float32)
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)
    return np.expand_dims(img, 0)


def decode_simcc(simcc_x, simcc_y):
    simcc_x = simcc_x[0]
    simcc_y = simcc_y[0]
    k = min(NUM_JOINT, simcc_x.shape[0], simcc_y.shape[0])

    joints = np.zeros((NUM_JOINT, 3), dtype=float)
    for i in range(k):
        px = int(np.argmax(simcc_x[i]))
        py = int(np.argmax(simcc_y[i]))
        x = px / SIMCC_SPLIT_RATIO
        y = py / SIMCC_SPLIT_RATIO
        score = max(simcc_x[i][px], simcc_y[i][py])
        joints[i] = [float(x), float(y),score]

    return joints


def bbox_xyxy_to_center_scale(x1, y1, x2, y2):
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    w = x2 - x1
    h = y2 - y1

    aspect_ratio = INPUT_W / INPUT_H
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    else:
        w = h * aspect_ratio

    scale = np.array([w, h]) * 1.25
    center = np.array([cx, cy])
    return center, scale


def is_valid_bbox(x1, y1, x2, y2, frame_shape):
    w = max(float(x2 - x1), 0.0)
    h = max(float(y2 - y1), 0.0)
    if w <= 0.0 or h <= 0.0:
        return False

    area = w * h
    frame_h, frame_w = frame_shape[:2]
    min_area = max(MIN_BBOX_AREA_PX, float(frame_h * frame_w) * MIN_BBOX_AREA_RATIO)
    if area < min_area:
        return False

    aspect_ratio = w / h
    if aspect_ratio < MIN_BBOX_ASPECT_RATIO or aspect_ratio > MAX_BBOX_ASPECT_RATIO:
        return False

    return True


def get_affine_transform(center, scale):
    src_w = scale[0]
    dst_w = INPUT_W
    dst_h = INPUT_H

    src_dir = np.array([0, src_w * -0.5])
    dst_dir = np.array([0, dst_w * -0.5])

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)

    src[0] = center
    src[1] = center + src_dir
    src[2] = [center[0] + scale[0] * 0.5, center[1]]

    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + dst_dir
    dst[2] = [dst_w, dst_h * 0.5]

    return cv2.getAffineTransform(src, dst)


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-10)


def filter_overlapping_detections(boxes, scores, track_ids, iou_thresh=0.5):
    n = len(boxes)
    if n <= 1:
        return boxes, track_ids
    keep = [True] * n
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1, n):
            if not keep[j]:
                continue
            iou = compute_iou(boxes[i], boxes[j])
            if iou > iou_thresh:
                if scores[i] >= scores[j]:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
    indices = [i for i in range(n) if keep[i]]
    return boxes[indices], track_ids[indices]


def bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


def normalized_pose_xy(joints, bbox):
    valid = joints[:, 2] > 0
    if not np.any(valid):
        return None, valid

    x1, y1, x2, y2 = bbox
    scale = max(float(x2 - x1), float(y2 - y1), 1.0)
    center = bbox_center(bbox)
    pose_xy = np.zeros((NUM_JOINT, 2), dtype=np.float32)
    pose_xy[valid] = (joints[valid, :2] - center) / scale
    return pose_xy, valid


def compute_pose_distance(joints_a, bbox_a, joints_b, bbox_b):
    pose_a, valid_a = normalized_pose_xy(joints_a, bbox_a)
    pose_b, valid_b = normalized_pose_xy(joints_b, bbox_b)
    if pose_a is None or pose_b is None:
        return float("inf")

    valid = valid_a & valid_b
    if not np.any(valid):
        return float("inf")

    diff = pose_a[valid] - pose_b[valid]
    return float(np.linalg.norm(diff, axis=1).mean())


def smooth_and_fill_joints(curr_joints, prev_joints, frame_gap):
    filled_joints = curr_joints.copy()
    valid_count = int(np.sum(filled_joints[:, 2] > 0))
    if prev_joints is None or frame_gap != 1:
        return filled_joints

    if valid_count < MIN_VALID_JOINTS or valid_count >= NUM_JOINT:
        return filled_joints

    prev_valid = prev_joints[:, 2] > 0
    missing_mask = filled_joints[:, 2] <= 0
    fill_mask = missing_mask & prev_valid
    if np.any(fill_mask):
        filled_joints[fill_mask] = prev_joints[fill_mask]

    return filled_joints


def pick_canonical_track(
    raw_track_id,
    joints,
    bbox,
    frame_idx,
    raw_to_canonical,
    canonical_tracks,
    used_canonical_ids,
):
    if raw_track_id in raw_to_canonical:
        mapped_id = raw_to_canonical[raw_track_id]
        if mapped_id not in used_canonical_ids:
            return mapped_id

    best_id = None
    best_score = float("inf")
    det_center = bbox_center(bbox)

    for canonical_id, state in canonical_tracks.items():
        if canonical_id in used_canonical_ids:
            continue
        frame_gap = frame_idx - state["last_seen"]
        if frame_gap < 0 or frame_gap > REASSOC_MAX_GAP:
            continue

        center_dist = float(np.linalg.norm(det_center - bbox_center(state["bbox"])))
        if center_dist > REASSOC_MAX_CENTER_DIST:
            continue

        pose_dist = compute_pose_distance(joints, bbox, state["joints"], state["bbox"])
        if pose_dist > REASSOC_MAX_POSE_DIST:
            continue

        score = pose_dist + 0.001 * center_dist
        if score < best_score:
            best_score = score
            best_id = canonical_id

    if best_id is None:
        best_id = raw_track_id

    raw_to_canonical[raw_track_id] = best_id
    return best_id


def extract_video(video_path):
    detector = YOLO(str(YOLO_MODEL_PATH))
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0

    frame_interval = max(1, round(video_fps / TARGET_FPS))

    frames = []
    fallback_track_id = 10_000_000
    raw_to_canonical = {}
    canonical_tracks = {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        results = detector.track(
            source=frame,
            conf=DETECT_CONF_THRES,
            classes=[0],
            tracker=TRACKER_CONFIG,
            persist=True,
            verbose=False,
        )[0]
        frame_data = []
        used_canonical_ids = set()

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            scores = results.boxes.conf.cpu().numpy()
            track_ids = (
                results.boxes.id.int().cpu().numpy()
                if results.boxes.id is not None
                else np.full(len(boxes), -1, dtype=np.int32)
            )
            boxes, track_ids = filter_overlapping_detections(boxes, scores, track_ids)
            for box_idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                if not is_valid_bbox(x1, y1, x2, y2, frame.shape):
                    continue

                center, scale = bbox_xyxy_to_center_scale(x1, y1, x2, y2)
                trans = get_affine_transform(center, scale)

                crop = cv2.warpAffine(
                    frame,
                    trans,
                    (INPUT_W, INPUT_H),
                    flags=cv2.INTER_LINEAR,
                )
                input_tensor = preprocess_pose_input(crop)
                simcc_x, simcc_y = pose_session.run(None, {pose_input_name: input_tensor})

                pose_joints = decode_simcc(simcc_x, simcc_y)
                inv_trans = cv2.invertAffineTransform(trans)

                joints = np.zeros((NUM_JOINT, 3), dtype=float)
                for j in range(NUM_JOINT):
                    x, y, conf = pose_joints[j]
                    px, py = inv_trans.dot(np.array([x, y, 1.0]))
                    if conf >= CONF_THRES:
                        joints[j] = [float(px), float(py), float(conf)]
                track_id = int(track_ids[box_idx])
                if track_id < 0:
                    track_id = fallback_track_id
                    fallback_track_id += 1

                bbox = np.array([float(x1), float(y1), float(x2), float(y2)], dtype=np.float32)
                canonical_id = pick_canonical_track(
                    raw_track_id=track_id,
                    joints=joints,
                    bbox=bbox,
                    frame_idx=frame_idx,
                    raw_to_canonical=raw_to_canonical,
                    canonical_tracks=canonical_tracks,
                    used_canonical_ids=used_canonical_ids,
                )
                if canonical_id in used_canonical_ids:
                    canonical_id = fallback_track_id
                    fallback_track_id += 1
                    raw_to_canonical[track_id] = canonical_id
                prev_state = canonical_tracks.get(canonical_id)
                prev_joints = prev_state["joints"] if prev_state is not None else None
                frame_gap = frame_idx - prev_state["last_seen"] if prev_state is not None else 0
                joints = smooth_and_fill_joints(joints, prev_joints, frame_gap)

                canonical_tracks[canonical_id] = {
                    "joints": joints.copy(),
                    "bbox": bbox.copy(),
                    "last_seen": frame_idx,
                }

                frame_data.append(
                    {
                        "track_id": canonical_id,
                        "joints": joints,
                    }
                )
                used_canonical_ids.add(canonical_id)

        frame_data.sort(key=lambda body: body["track_id"])
        valid_frame = True
        if len(frame_data) > 0:
            valid_frame = False
            for body in frame_data:
                joints = body["joints"]
                valid_count = np.sum(joints[:, 2] > 0)
                if valid_count >= MIN_VALID_JOINTS:
                    valid_frame = True
                    break
        if valid_frame:
            frames.append(frame_data)
        frame_idx += 1

    cap.release()
    return frames


def write_skeleton(frames, save_path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        f.write(f"{len(frames)}\n")

        for frame in frames:
            f.write(f"{len(frame)}\n")

            for body in frame:
                f.write(f"{body['track_id']}\n")
                f.write(f"{NUM_JOINT}\n")

                for joint in body["joints"]:
                    x, y, conf = joint
                    f.write(f"{x} {y} {conf}\n")

    print("Saved:", save_path)


def process_video(video_path, output_path):
    frames = extract_video(str(video_path))
    write_skeleton(frames, output_path)


def process_dataset(input_root, output_root):
    video_files = sorted(
        path for path in input_root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    )

    if not video_files:
        print(f"No videos found in {input_root}")
        return

    print(f"Found {len(video_files)} videos in {input_root}")

    for idx, video_path in enumerate(video_files, start=1):
        relative_path = video_path.relative_to(input_root)
        output_path = output_root / relative_path.with_suffix(".skeleton")
        print(f"[{idx}/{len(video_files)}] Processing {relative_path}")
        process_video(video_path, output_path)


if __name__ == "__main__":
    process_dataset(INPUT_ROOT, OUTPUT_ROOT)
