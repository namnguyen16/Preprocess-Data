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
MAX_BODIES = 2
JOINTS_DIM = NUM_JOINTS * 2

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


def visualize_preprocessed_skeleton(project_root: Path, input_video: Path, output_video: Path):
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
        in_fps = 30.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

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

                valid_mask = np.any(joints != 0, axis=1)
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


def run_video_demo(
    project_root: Path,
    input_video: Path,
    output_video: Path,
    model_dir: str = "models",
    yolo_model_path: str | None = None,
    pose_model_path: str | None = None,
):
    yolo_model = resolve_model_path(project_root, "yolov8n.pt", model_dir, yolo_model_path)
    pose_model = resolve_model_path(project_root, "rtmpose_s.onnx", model_dir, pose_model_path)

    if not yolo_model.exists():
        raise FileNotFoundError(f"Missing model: {yolo_model}")
    if not pose_model.exists():
        raise FileNotFoundError(f"Missing model: {pose_model}")
    if not input_video.exists():
        raise FileNotFoundError(f"Missing input video: {input_video}")

    print("Loading YOLO detector...")
    yolo = YOLO(str(yolo_model))

    print("Loading RTMPose...")
    session = ort.InferenceSession(
        str(pose_model),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")

    in_fps = cap.get(cv2.CAP_PROP_FPS)
    if in_fps <= 0:
        in_fps = 30.0

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        in_fps,
        (frame_w, frame_h),
    )

    prev_time = time.time()
    frame_idx = 0

    while True:
        frame_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_pose_time = 0.0
        num_person = 0

        t0 = time.time()
        results = yolo(frame, conf=0.5, classes=[0], verbose=False)
        detect_time = (time.time() - t0) * 1000

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)

                center, scale = bbox_xyxy_to_center_scale(x1, y1, x2, y2)
                trans = get_affine_transform(center, scale)

                crop = cv2.warpAffine(
                    frame,
                    trans,
                    (INPUT_W, INPUT_H),
                    flags=cv2.INTER_LINEAR,
                )
                input_tensor = preprocess(crop)

                pose_start = time.time()
                simcc_x, simcc_y = session.run(None, {input_name: input_tensor})
                pose_time = (time.time() - pose_start) * 1000

                frame_pose_time += pose_time
                num_person += 1

                keypoints = decode(simcc_x, simcc_y)
                inv_trans = cv2.invertAffineTransform(trans)
                draw_pose(frame, keypoints, inv_trans)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        pose_avg = frame_pose_time / num_person if num_person > 0 else 0.0

        now = time.time()
        fps = 1.0 / (now - prev_time) if now > prev_time else 0.0
        prev_time = now

        total_frame_time = (time.time() - frame_start) * 1000

        cv2.putText(frame, f"FPS: {fps:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(frame, f"Detect: {detect_time:.2f} ms", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"Pose/frame: {frame_pose_time:.2f} ms", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"Pose/person: {pose_avg:.2f} ms", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"People: {num_person}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(frame, f"Total frame: {total_frame_time:.2f} ms", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    print(f"Saved demo video: {output_video} ({frame_idx} frames)")


def parse_args():
    parser = argparse.ArgumentParser(description="Demo full preprocess pipeline and RTMPose video inference.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "-full",
        "--full",
        action="store_true",
        help="Run full pipeline: preprocess + demo video output",
    )
    mode_group.add_argument(
        "--pre",
        action="store_true",
        help="Run preprocess pipeline only",
    )
    mode_group.add_argument(
        "--demo",
        action="store_true",
        help="Run demo video only",
    )
    parser.add_argument(
        "--input-video",
        "-i",
        default="data/video.mp4",
        help="Input video path",
    )
    parser.add_argument(
        "--output-video",
        "-o",
        default="output.mp4",
        help="Output video path for demo mode",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing yolov8n.pt and rtmpose_s.onnx (relative to project root)",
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
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    # Default behavior if no mode flag is provided: run full pipeline.
    run_full = args.full or (not args.pre and not args.demo)

    if args.pre or run_full:
        run_preprocess_pipeline(project_root)

    if args.demo or run_full:
        run_video_demo(
            project_root=project_root,
            input_video=(project_root / args.input_video).resolve() if not Path(args.input_video).is_absolute() else Path(args.input_video),
            output_video=(project_root / args.output_video).resolve() if not Path(args.output_video).is_absolute() else Path(args.output_video),
            model_dir=args.model_dir,
            yolo_model_path=args.yolo_model,
            pose_model_path=args.pose_model,
        )


if __name__ == "__main__":
    main()
