import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

INPUT_ROOT = Path(r"C:\Users\Admin-QQ\Downloads\data\data")
OUTPUT_ROOT = Path(r"C:\Projects\preprocessing\skeletons")
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}

MAX_PERSON = 2
NUM_JOINT = 17
CONF_THRES = 0.3
MAX_MISSING_FRAMES = 2
MAX_CENTER_DISTANCE = 120.0
MAX_JOINT_DISTANCE = 80.0

model = YOLO(r"C:\Users\Admin-QQ\Downloads\yolo26s-pose.pt")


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

        results = model(frame, verbose=False)[0]
        detections = []
        current_tracks = {}

        if results.keypoints is not None:
            kpts = results.keypoints.data.cpu().numpy()
            for person_kpts in kpts:
                joints = np.zeros((NUM_JOINT, 3), dtype=float)

                for j in range(NUM_JOINT):
                    x, y, conf = person_kpts[j]
                    if conf >= CONF_THRES:
                        joints[j] = [float(x), float(y), float(conf)]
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
