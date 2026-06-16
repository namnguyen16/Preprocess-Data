import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


INPUT_W = 192
INPUT_H = 256
NUM_JOINTS = 26
MAX_BODIES = 4
JOINTS_DIM = NUM_JOINTS * 2
DEFAULT_OUTPUT_FPS = 30.0

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

SIMCC_SPLIT_RATIO = 2.0

SKELETON = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (0, 17),
    (18, 0),
    (18, 5), (18, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (18, 19),
    (11, 19), (12, 19),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 24), (24, 20), (24, 22),
    (16, 25), (25, 21), (25, 23),
]


def preprocess(img):
    img = img.astype(np.float32)
    img = (img - MEAN) / STD
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, 0)
    return img


def decode(simcc_x, simcc_y):
    simcc_x = simcc_x[0]
    simcc_y = simcc_y[0]

    keypoints = []
    k = min(26, simcc_x.shape[0], simcc_y.shape[0])
    for i in range(k):
        px = int(np.argmax(simcc_x[i]))
        py = int(np.argmax(simcc_y[i]))
        x = px / SIMCC_SPLIT_RATIO
        y = py / SIMCC_SPLIT_RATIO
        keypoints.append((x, y))

    return np.array(keypoints)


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

    trans = cv2.getAffineTransform(src, dst)

    return trans


def draw_pose(img, keypoints, inv_trans):
    pts = []

    for i, (x, y) in enumerate(keypoints):
        pt = np.array([x, y, 1.0])
        px, py = inv_trans.dot(pt)

        px, py = int(px), int(py)
        pts.append((px, py))

        cv2.circle(img, (px, py), 5, (0, 255, 255), -1)
        cv2.putText(
            img,
            str(i),
            (px + 2, py - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for i, j in SKELETON:
        if i < len(pts) and j < len(pts):
            cv2.line(img, pts[i], pts[j], (0, 255, 0), 2, cv2.LINE_AA)


def run_step(script_path: Path):
    cmd = [sys.executable, str(script_path)]
    print(f"[Pipeline] Run: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def visualize_preprocessed_skeleton(
    project_root: Path,
    input_video: Path,
    output_video: Path,
    output_fps: float | None = None,
):
    dataset_path = project_root / "dataset_2d_full.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    print("=" * 60)
    print("VISUALIZE PREPROCESSED SKELETON FROM NPZ TO VIDEO")
    print("=" * 60)

    data = np.load(dataset_path)
    x = data['x']
    frames_cnt = data['frames_cnt']
    confidence = data['confidence']
    names = data['names']
    global_origin_xy = data['global_origin_xy'] if 'global_origin_xy' in data.files else None

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")

    in_fps = cap.get(cv2.CAP_PROP_FPS)
    if in_fps <= 0:
        in_fps = DEFAULT_OUTPUT_FPS
    if output_fps is not None and output_fps > 0:
        in_fps = float(output_fps)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"\n--- Video Info ---")
    print(f"Input: {input_video}")
    print(f"Resolution: {frame_w}x{frame_h}")
    print(f"FPS: {in_fps}")
    print(f"Total frames: {total_frames}")
    print(f"Dataset frames: {frames_cnt}")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        in_fps,
        (frame_w, frame_h),
    )

    frame_idx = 0
    sample_data = x[0]
    sample_origin = global_origin_xy[0] if global_origin_xy is not None else None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx < frames_cnt[0]:
            frame_joints = sample_data[frame_idx]

            for body_idx in range(MAX_BODIES):
                offset = body_idx * JOINTS_DIM
                joints = frame_joints[offset:offset + JOINTS_DIM].reshape(-1, 2)

                frame_conf = confidence[0, frame_idx, body_idx, :, 0]
                valid_mask = frame_conf > 0
                if not np.any(valid_mask):
                    continue

                pts = []
                for i, (x, y) in enumerate(joints):
                    if valid_mask[i]:
                        if sample_origin is not None:
                            origin_x, origin_y = sample_origin
                            px, py = int(x + origin_x), int(y + origin_y)
                        else:
                            px, py = int(x + frame_w // 2), int(y + frame_h // 2)
                        px = max(0, min(px, frame_w - 1))
                        py = max(0, min(py, frame_h - 1))
                        pts.append((px, py))

                        color = (0, 255, 255) if body_idx == 0 else (255, 0, 255)
                        cv2.circle(frame, (px, py), 5, color, -1)
                        cv2.putText(
                            frame,
                            str(i),
                            (px + 2, py - 2),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.35,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                    else:
                        pts.append((-1, -1))

                for i, j in SKELETON:
                    if i < len(pts) and j < len(pts):
                        if pts[i] != (-1, -1) and pts[j] != (-1, -1):
                            color = (0, 255, 0) if body_idx == 0 else (255, 0, 0)
                            cv2.line(frame, pts[i], pts[j], color, 2, cv2.LINE_AA)

                body_label = "Body 1" if body_idx == 0 else "Body 2"
                cv2.putText(
                    frame,
                    f"{body_label} - Frame {frame_idx + 1}/{frames_cnt[0]}",
                    (20, 40 + body_idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255) if body_idx == 0 else (255, 0, 255),
                    2,
                )

        cv2.putText(
            frame,
            f"Preprocessed Skeleton Visualization",
            (20, frame_h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        writer.write(frame)
        frame_idx += 1

        if frame_idx % 30 == 0:
            print(f"Processed frame {frame_idx}/{total_frames}")

    cap.release()
    writer.release()

    print(f"\n{'=' * 60}")
    print(f"Saved visualization video: {output_video}")
    print(f"Total frames written: {frame_idx}")
    print("=" * 60)


def verify_preprocessed_dataset(project_root: Path, input_video: Path):
    dataset_path = project_root / "dataset_2d_full.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    print("=" * 60)
    print("VERIFY PREPROCESSED DATASET")
    print("=" * 60)

    data = np.load(dataset_path)
    print(f"\nDataset keys: {list(data.keys())}")

    x = data['x']
    y = data['y']
    label = data['label']
    frames_cnt = data['frames_cnt']
    confidence = data['confidence']
    names = data['names']
    has_origin = 'global_origin_xy' in data.files

    print(f"\n--- Dataset Info ---")
    print(f"Number of samples: {len(names)}")
    print(f"Sample names: {names}")
    print(f"Labels (one-hot): {y.shape}")
    print(f"Label values: {label}")

    print(f"\n--- Frame Info ---")
    print(f"Total frames per sample: {frames_cnt}")
    print(f"x shape: {x.shape}  (samples, max_frames, joints_dim * max_bodies)")
    print(f"Expected: (1, 120, {JOINTS_DIM * MAX_BODIES}) = (1, 120, 104)")

    print(f"\n--- Joint Info ---")
    print(f"Number of joints: {NUM_JOINTS}")
    print(f"Max bodies: {MAX_BODIES}")
    print(f"Joint dim per body: {JOINTS_DIM} (x, y per joint)")

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")

    video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print(f"\n--- Video Info ---")
    print(f"Video frames: {video_frames}")
    print(f"Video resolution: {video_w}x{video_h}")

    print(f"\n--- Validation ---")
    errors = []

    if x.shape[0] != 1:
        errors.append(f"Expected 1 sample, got {x.shape[0]}")

    if x.shape[1] != video_frames:
        errors.append(f"Frame count mismatch: dataset={x.shape[1]}, video={video_frames}")

    if x.shape[2] != JOINTS_DIM * MAX_BODIES:
        errors.append(f"Joint dim mismatch: dataset={x.shape[2]}, expected={JOINTS_DIM * MAX_BODIES}")

    sample_joints = x[0]
    print(f"\n--- Sample Frame Data (Frame 0, Body 1) ---")
    body1_joints = sample_joints[0, :JOINTS_DIM].reshape(-1, 2)
    print(f"Joint positions (x, y):")
    for i, (jx, jy) in enumerate(body1_joints):
        print(f"  Joint {i}: ({jx:.2f}, {jy:.2f})")

    print(f"\n--- Confidence Info ---")
    print(f"Confidence shape: {confidence.shape}")
    conf_body1 = confidence[0, 0, :, 0, :]
    print(f"Body 1 confidence shape: {conf_body1.shape}")
    if has_origin:
        print(f"global_origin_xy shape: {data['global_origin_xy'].shape}")
        print(f"Sample origin: ({data['global_origin_xy'][0, 0]:.2f}, {data['global_origin_xy'][0, 1]:.2f})")

    print(f"\n--- Joint Statistics ---")
    valid_mask = sample_joints != 0
    valid_frames = np.any(valid_mask, axis=1)
    print(f"Frames with valid data: {np.sum(valid_frames)} / {len(valid_frames)}")

    print(f"\n{'=' * 60}")
    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
    else:
        print("VALIDATION PASSED!")
    print("=" * 60)

    return len(errors) == 0


def run_preprocess_pipeline(project_root: Path):
    steps = [
        project_root / "skeleton_raw.py",
        project_root / "get_raw_skes_data_2d.py",
        project_root / "get_raw_denoised_data_2d.py",
        project_root / "seq_transformation_2d.py",
    ]
    for script in steps:
        if not script.exists():
            raise FileNotFoundError(f"Missing pipeline step: {script}")
        run_step(script)


def resolve_model_path(project_root: Path, model_filename: str, model_dir: str, explicit_path: str | None) -> Path:
    if explicit_path:
        candidate = Path(explicit_path)
        return candidate if candidate.is_absolute() else (project_root / candidate).resolve()

    candidate_dirs = [model_dir, "models"]
    seen = set()
    for rel_dir in candidate_dirs:
        if rel_dir in seen:
            continue
        seen.add(rel_dir)
        candidate = (project_root / rel_dir / model_filename).resolve()
        if candidate.exists():
            return candidate

    # Return preferred path so error message is clear.
    return (project_root / model_dir / model_filename).resolve()


def run_model_demo(
    project_root: Path,
    input_video: Path,
    output_video: Path,
    model_dir: str = "models",
    yolo_model_path: str | None = None,
    pose_model_path: str | None = None,
    output_fps: float | None = None,
):
    yolo_path = resolve_model_path(project_root, "yolov8n.pt", model_dir, yolo_model_path)
    pose_path = resolve_model_path(project_root, "rtmpose_s.onnx", model_dir, pose_model_path)
    if not yolo_path.exists():
        raise FileNotFoundError(f"Missing YOLO model: {yolo_path}")
    if not pose_path.exists():
        raise FileNotFoundError(f"Missing RTMPose model: {pose_path}")

    detector = YOLO(str(yolo_path))
    pose_session = ort.InferenceSession(
        str(pose_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    pose_input_name = pose_session.get_inputs()[0].name

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = DEFAULT_OUTPUT_FPS
    if output_fps is not None and output_fps > 0:
        fps = float(output_fps)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_w, frame_h),
    )

    print(f"Running model-direct demo: {input_video} -> {output_video}")
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector(frame, conf=0.6, classes=[0], verbose=False)[0]
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            for x1, y1, x2, y2 in boxes:
                center, scale = bbox_xyxy_to_center_scale(x1, y1, x2, y2)
                trans = get_affine_transform(center, scale)
                crop = cv2.warpAffine(frame, trans, (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
                input_tensor = preprocess(crop)
                simcc_x, simcc_y = pose_session.run(None, {pose_input_name: input_tensor})
                keypoints = decode(simcc_x, simcc_y)
                inv_trans = cv2.invertAffineTransform(trans)
                draw_pose(frame, keypoints, inv_trans)

        cv2.putText(
            frame,
            f"Model Direct - Frame {frame_idx + 1}/{total_frames}",
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Saved model-direct video: {output_video} ({frame_idx} frames)")


def run_video_demo(
    project_root: Path,
    input_video: Path,
    output_video: Path,
    dataset_npz: str = "dataset_2d_full.npz",
    model_dir: str = "models",
    yolo_model_path: str | None = None,
    pose_model_path: str | None = None,
    output_fps: float | None = None,
):
    dataset_path = Path(dataset_npz)
    if not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing dataset npz: {dataset_path}")

    print(f"Loading dataset: {dataset_path}")
    data = np.load(dataset_path)

    required_keys = ["x", "frames_cnt", "confidence"]
    for k in required_keys:
        if k not in data.files:
            raise KeyError(f"Missing key '{k}' in {dataset_path}")

    x = data["x"]
    frames_cnt = data["frames_cnt"]
    confidence = data["confidence"]
    names = data["names"] if "names" in data.files else None
    global_origin_xy = data["global_origin_xy"] if "global_origin_xy" in data.files else None

    if x.ndim != 3 or x.shape[0] == 0:
        raise ValueError(f"Invalid x shape in dataset: {x.shape}")

    sample_indices = [0]
    if names is not None:
        input_stem = input_video.stem
        name_list = [str(n) for n in names]
        if input_stem in name_list:
            sample_indices = [name_list.index(input_stem)]
        else:
            person_prefix = f"{input_stem}__p"
            matched_persons = [idx for idx, n in enumerate(name_list) if n.startswith(person_prefix)]
            if matched_persons:
                sample_indices = matched_persons
            else:
                print(
                    f"Warning: cannot find sample name '{input_stem}' in {dataset_path.name}. "
                    "Using first sample instead."
                )
    sample_name = (
        str(names[sample_indices[0]]) if names is not None else f"sample_{sample_indices[0]}"
    )
    total_frames = max(int(frames_cnt[idx]) for idx in sample_indices)
    if total_frames <= 0:
        raise ValueError(f"frames_cnt for selected sample(s) must be > 0, got {total_frames}")

    per_sample_body_data = []
    per_sample_conf = []
    for sample_idx in sample_indices:
        sample_data = x[sample_idx]
        sample_frames = int(frames_cnt[sample_idx])
        sample_frames = min(sample_frames, sample_data.shape[0])
        if sample_frames <= 0:
            continue

        total_joint_dim = sample_data.shape[1]
        if total_joint_dim % JOINTS_DIM != 0:
            raise ValueError(
                f"Invalid joint dim in x: {total_joint_dim}, cannot split by JOINTS_DIM={JOINTS_DIM}"
            )
        body_slots_from_x = total_joint_dim // JOINTS_DIM
        body_slots_from_conf = confidence.shape[2]
        num_bodies = min(body_slots_from_x, body_slots_from_conf)
        if num_bodies <= 0:
            raise ValueError(
                f"Invalid body slots inferred from dataset: x={body_slots_from_x}, confidence={body_slots_from_conf}"
            )

        body_data = sample_data[:sample_frames, : num_bodies * JOINTS_DIM].reshape(
            sample_frames, num_bodies, NUM_JOINTS, 2
        )
        body_conf = confidence[sample_idx, :sample_frames, :num_bodies, :, 0]

        # Pad to same frame length for unified rendering across persons/samples.
        if sample_frames < total_frames:
            padded_body_data = np.zeros((total_frames, num_bodies, NUM_JOINTS, 2), dtype=body_data.dtype)
            padded_body_conf = np.zeros((total_frames, num_bodies, NUM_JOINTS), dtype=body_conf.dtype)
            padded_body_data[:sample_frames] = body_data
            padded_body_conf[:sample_frames] = body_conf
            body_data = padded_body_data
            body_conf = padded_body_conf

        per_sample_body_data.append(body_data)
        per_sample_conf.append(body_conf)

    if not per_sample_body_data:
        raise ValueError(f"No valid sample data found for video '{input_video.stem}' in {dataset_path}")

    body_data = np.concatenate(per_sample_body_data, axis=1)
    conf_data = np.concatenate(per_sample_conf, axis=1)
    num_bodies = body_data.shape[1]
    if global_origin_xy is not None:
        origin_x, origin_y = map(float, global_origin_xy[sample_idx])
    else:
        origin_x, origin_y = 0.0, 0.0

    valid = np.any(body_data != 0, axis=3)
    projected_xy = body_data.copy()
    projected_xy[..., 0] += origin_x
    projected_xy[..., 1] += origin_y

    if np.any(valid):
        valid_x = projected_xy[..., 0][valid]
        valid_y = projected_xy[..., 1][valid]
        min_x, max_x = float(valid_x.min()), float(valid_x.max())
        min_y, max_y = float(valid_y.min()), float(valid_y.max())
    else:
        min_x, max_x, min_y, max_y = 0.0, 640.0, 0.0, 480.0

    pad = 40
    span_w = max_x - min_x
    span_h = max_y - min_y
    frame_w = max(640, int(np.ceil(span_w + 2 * pad)))
    frame_h = max(480, int(np.ceil(span_h + 2 * pad)))
    offset_x = pad - min_x
    offset_y = pad - min_y
    in_fps = DEFAULT_OUTPUT_FPS
    if output_fps is not None and output_fps > 0:
        in_fps = float(output_fps)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        in_fps,
        (frame_w, frame_h),
    )

    frame_idx = 0
    for frame_idx in range(total_frames):
        frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        frame[:] = (20, 20, 20)

        for body_idx in range(num_bodies):
            joints = body_data[frame_idx, body_idx]
            frame_conf = conf_data[frame_idx, body_idx]
            valid_mask = frame_conf > 0
            if not np.any(valid_mask):
                continue

            pts = [(-1, -1)] * NUM_JOINTS
            for j_idx, (jx, jy) in enumerate(joints):
                if not valid_mask[j_idx]:
                    continue
                px = int(round(jx + origin_x + offset_x))
                py = int(round(jy + origin_y + offset_y))
                px = max(0, min(px, frame_w - 1))
                py = max(0, min(py, frame_h - 1))
                pts[j_idx] = (px, py)
                color = (0, 255, 255) if body_idx == 0 else (255, 0, 255)
                cv2.circle(frame, (px, py), 4, color, -1)

            for i, j in SKELETON:
                if pts[i] != (-1, -1) and pts[j] != (-1, -1):
                    color = (0, 255, 0) if body_idx == 0 else (255, 100, 0)
                    cv2.line(frame, pts[i], pts[j], color, 2, cv2.LINE_AA)

        cv2.putText(frame, f"Sample: {sample_name}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        cv2.putText(frame, f"Frame: {frame_idx + 1}/{total_frames}", (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        cv2.putText(frame, f"Source: {dataset_path.name}", (20, frame_h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

        writer.write(frame)

    writer.release()

    print(f"Saved demo video from NPZ: {output_video} ({total_frames} frames)")


def collect_input_videos(project_root: Path, input_path_arg: str) -> list[Path]:
    input_path = Path(input_path_arg)
    if not input_path.is_absolute():
        input_path = (project_root / input_path).resolve()

    if input_path.is_file():
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path is not a file or directory: {input_path}")

    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
    videos = sorted([p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in video_exts])
    if not videos:
        raise FileNotFoundError(f"No video files found in directory tree: {input_path}")
    return videos


def resolve_dataset_for_video(project_root: Path, dataset_arg: str, video_path: Path) -> str:
    dataset_path = Path(dataset_arg)
    if not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path).resolve()

    if dataset_path.is_dir():
        matched = dataset_path / f"{video_path.stem}.npz"
        if not matched.exists():
            raise FileNotFoundError(
                f"Missing NPZ for video '{video_path.name}': expected {matched}"
            )
        return str(matched)

    return str(dataset_path)


def resolve_person_datasets_for_video(project_root: Path, dataset_arg: str, video_path: Path) -> list[Path]:
    dataset_path = Path(dataset_arg)
    if not dataset_path.is_absolute():
        dataset_path = (project_root / dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Per-person dataset directory does not exist: {dataset_path}"
        )
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"--dataset-npz must be a directory in test-person mode, got: {dataset_path}"
        )

    matched = sorted(dataset_path.glob(f"{video_path.stem}__p*.npz"))
    if not matched:
        raise FileNotFoundError(
            f"Missing per-person NPZ for video '{video_path.name}' in {dataset_path}"
        )
    return matched


def parse_args():
    parser = argparse.ArgumentParser(description="Run preprocess or test demos (model-direct + NPZ).")
    parser.add_argument(
        "--mode",
        choices=["full", "test", "test-person"],
        default="full",
        help="full: run preprocess pipeline; test: export model-direct + combined NPZ; test-person: export one NPZ video per person file",
    )
    parser.add_argument(
        "--input-video",
        "-i",
        default="data",
        help="Input video file or directory containing videos",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing yolov8n.pt and rtmpose_s.onnx (relative to project root)",
    )
    parser.add_argument(
        "--dataset-npz",
        default="dataset_2d_full.npz",
        help="Path to preprocessed dataset (.npz) used in test mode.",
    )
    parser.add_argument(
        "--yolo-model",
        default=None,
        help="Explicit path to YOLO model (.pt). Overrides --model-dir if provided.",
    )
    parser.add_argument(
        "--pose-model",
        default=None,
        help="Explicit path to RTMPose model (.onnx). Overrides --model-dir if provided.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override output video FPS for both model-direct and NPZ demos.",
    )
    parser.add_argument(
        "--output-dir-model",
        default="output_model_direct",
        help="Output directory for model-direct videos in test mode.",
    )
    parser.add_argument(
        "--output-dir-npz",
        default="output_npz",
        help="Output directory for NPZ videos in test mode.",
    )
    parser.add_argument(
        "--output-dir-person",
        default="output_npz_person",
        help="Output directory for per-person NPZ videos in test-person mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    if args.mode == "full":
        run_preprocess_pipeline(project_root)
    elif args.mode == "test":
        videos = collect_input_videos(project_root, args.input_video)
        output_dir_model = (project_root / args.output_dir_model).resolve() if not Path(args.output_dir_model).is_absolute() else Path(args.output_dir_model)
        output_dir_npz = (project_root / args.output_dir_npz).resolve() if not Path(args.output_dir_npz).is_absolute() else Path(args.output_dir_npz)
        output_dir_model.mkdir(parents=True, exist_ok=True)
        output_dir_npz.mkdir(parents=True, exist_ok=True)

        print(f"Found {len(videos)} input video(s).")
        for video_path in videos:
            print(f"\n=== Processing: {video_path.name} ===")
            model_output = output_dir_model / f"{video_path.stem}.mp4"
            npz_output = output_dir_npz / f"{video_path.stem}.mp4"
            dataset_for_video = resolve_dataset_for_video(project_root, args.dataset_npz, video_path)

            run_model_demo(
                project_root=project_root,
                input_video=video_path,
                output_video=model_output,
                model_dir=args.model_dir,
                yolo_model_path=args.yolo_model,
                pose_model_path=args.pose_model,
                output_fps=args.fps,
            )
            run_video_demo(
                project_root=project_root,
                input_video=video_path,
                output_video=npz_output,
                dataset_npz=dataset_for_video,
                model_dir=args.model_dir,
                yolo_model_path=args.yolo_model,
                pose_model_path=args.pose_model,
                output_fps=args.fps,
            )

    elif args.mode == "test-person":
        videos = collect_input_videos(project_root, args.input_video)
        output_dir_person = (project_root / args.output_dir_person).resolve() if not Path(args.output_dir_person).is_absolute() else Path(args.output_dir_person)
        output_dir_person.mkdir(parents=True, exist_ok=True)
        missing_person_npz_videos = []

        print(f"Found {len(videos)} input video(s).")
        for video_path in videos:
            print(f"\n=== Processing per-person: {video_path.name} ===")
            try:
                person_datasets = resolve_person_datasets_for_video(project_root, args.dataset_npz, video_path)
            except FileNotFoundError as exc:
                print(f"[WARN] {exc}")
                missing_person_npz_videos.append(video_path.name)
                continue

            print(f"Found {len(person_datasets)} person npz file(s)")
            for person_npz in person_datasets:
                output_video = output_dir_person / f"{person_npz.stem}.mp4"
                run_video_demo(
                    project_root=project_root,
                    input_video=video_path,
                    output_video=output_video,
                    dataset_npz=str(person_npz),
                    model_dir=args.model_dir,
                    yolo_model_path=args.yolo_model,
                    pose_model_path=args.pose_model,
                    output_fps=args.fps,
                )

        if missing_person_npz_videos:
            print(
                "\nSkipped videos without per-person NPZ: "
                + ", ".join(missing_person_npz_videos)
            )
if __name__ == "__main__":
    main()
