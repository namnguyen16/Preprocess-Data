import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
from pathlib import Path

INPUT_ROOT = Path("./data")
OUTPUT_ROOT = Path("./skeletons")
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}

MAX_PERSON = 2
NUM_JOINT = 26
CONF_THRES = 0.6
MAX_MISSING_FRAMES = 2
MAX_CENTER_DISTANCE = 120.0
MAX_JOINT_DISTANCE = 80.0
MIN_BBOX_AREA_PX = 1200.0
MIN_BBOX_AREA_RATIO = 0.01
MIN_BBOX_ASPECT_RATIO = 0.5
MAX_BBOX_ASPECT_RATIO = 1.2

INPUT_W = 192
INPUT_H = 256
SIMCC_SPLIT_RATIO = 2.0

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

BASE_DIR = Path(__file__).resolve().parent
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"
RTMPOSE_MODEL_PATH = BASE_DIR / "models" / "rtmpose_s.onnx"

detector = YOLO(str(YOLO_MODEL_PATH))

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
        joints[i] = [float(x), float(y), 1.0]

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


def compute_center(joints):
    valid = joints[joints[:, 2] > 0][:, :2]
    if len(valid) == 0:
        return np.array([0.0, 0.0], dtype=float)
    return valid.mean(axis=0)


def predict_center(track):
    return track["center"] + track["velocity"]


def compute_joint_distance(joints_a, joints_b):
    valid_a = joints_a[:, 2] > 0
    valid_b = joints_b[:, 2] > 0
    valid = valid_a & valid_b

    if not np.any(valid):
        return float("inf")

    deltas = joints_a[valid, :2] - joints_b[valid, :2]
    distances = np.linalg.norm(deltas, axis=1)
    return float(distances.mean())


def compute_match_cost(det, track):
    pred_center = predict_center(track)
    center_distance = float(np.linalg.norm(det["center"] - pred_center))
    if center_distance > MAX_CENTER_DISTANCE:
        return float("inf")

    joint_distance = compute_joint_distance(det["joints"], track["joints"])
    if joint_distance != float("inf") and joint_distance > MAX_JOINT_DISTANCE:
        return float("inf")

    joint_term = joint_distance if joint_distance != float("inf") else MAX_JOINT_DISTANCE * 0.5
    return center_distance + 0.5 * joint_term


def update_missing_tracks(prev_tracks, matched_track_ids):
    carried_tracks = {}
    carried_bodies = []

    for track_id, track in prev_tracks.items():
        if track_id in matched_track_ids:
            continue

        miss_count = track["miss_count"] + 1
        if miss_count > MAX_MISSING_FRAMES:
            continue

        predicted_center = predict_center(track)
        carried_track = {
            "track_id": track_id,
            "joints": track["joints"].copy(),
            "center": predicted_center,
            "velocity": track["velocity"].copy(),
            "miss_count": miss_count,
        }
        carried_tracks[track_id] = carried_track
        carried_bodies.append({
            "track_id": track_id,
            "joints": track["joints"].copy(),
            "center": predicted_center.copy(),
        })

    return carried_tracks, carried_bodies


def assign_track_ids(detections, prev_tracks, next_track_id):
    candidates = []

    for det_idx, det in enumerate(detections):
        for track_id, track in prev_tracks.items():
            cost = compute_match_cost(det, track)
            if cost != float("inf"):
                candidates.append((cost, det_idx, track_id))

    candidates.sort(key=lambda item: item[0])

    assigned_dets = set()
    assigned_tracks = set()
    matched_bodies = []

    for _, det_idx, track_id in candidates:
        if det_idx in assigned_dets or track_id in assigned_tracks:
            continue

        det = detections[det_idx]
        det["track_id"] = track_id
        matched_bodies.append(det)
        assigned_dets.add(det_idx)
        assigned_tracks.add(track_id)

    for det_idx, det in enumerate(detections):
        if det_idx in assigned_dets:
            continue

        det["track_id"] = next_track_id
        next_track_id += 1
        matched_bodies.append(det)

    matched_bodies.sort(key=lambda body: body["track_id"])
    return matched_bodies[:MAX_PERSON], assigned_tracks, next_track_id

def extract_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    prev_tracks = {}
    next_track_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector(frame, conf=0.5, classes=[0], verbose=False)[0]
        detections = []
        current_tracks = {}

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            for box in boxes:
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
                    else:
                        joints[j] = [0.0, 0.0, 0.0]

                detections.append({
                    "joints": joints,
                    "center": compute_center(joints),
                })

        frame_data, matched_track_ids, next_track_id = assign_track_ids(
            detections, prev_tracks, next_track_id
        )

        for body in frame_data:
            prev_body = prev_tracks.get(body["track_id"])
            if prev_body is not None:
                missing = body["joints"][:, 2] == 0
                body["joints"][missing] = prev_body["joints"][missing]

            body["center"] = compute_center(body["joints"])
            current_tracks[body["track_id"]] = {
                "joints": body["joints"].copy(),
                "center": body["center"].copy(),
                "velocity": np.array([0.0, 0.0], dtype=float),
                "miss_count": 0,
            }

            if prev_body is not None:
                current_tracks[body["track_id"]]["velocity"] = (
                    body["center"] - prev_body["center"]
                )

        carried_tracks, carried_bodies = update_missing_tracks(prev_tracks, matched_track_ids)
        current_tracks.update(carried_tracks)
        frame_data.extend(carried_bodies)
        frame_data.sort(key=lambda body: body["track_id"])
        frame_data = frame_data[:MAX_PERSON]

        frames.append(frame_data)
        prev_tracks = current_tracks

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
