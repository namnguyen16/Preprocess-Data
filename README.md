# Skeleton 2D Preprocessing Pipeline

Pipeline xử lý video thành dữ liệu skeleton 2D (`.npz`) cho bài toán nhận dạng hành động.

## Pipeline

### 1. `skeleton_raw.py` — Trích xuất skeleton từ video

- Input: `data/` (`.mp4`, `.avi`, `.mov`, `.mkv`)
- Output: `skeletons/` (`.skeleton`)
- Detect người bằng **YOLOv8n** (`models/yolov8n.pt`)
- Track bằng **ByteTrack** (`configs/bytetrack_strong.yaml`)
- Lọc bbox nhỏ/méo (`MIN_BBOX_AREA_PX`, `MIN_BBOX_ASPECT_RATIO`, ...)
- Pose estimation bằng **RTMPose** (`models/rtmpose_s.onnx`)
- Gán `track_id` ổn định qua **pose-aware re-association** (`pick_canonical_track`)
- Join liền mạch khi mất track ngắn hạn (`smooth_and_fill_joints`)
- Chỉ xử lý `TARGET_FPS` frame/giây (bỏ qua frame thừa)

### 2. `get_raw_skes_data_2d.py` — Gom skeleton theo track_id

- Input: `skeletons/`
- Output: `raw_data/raw_skes_data_2d.pkl`, `raw_data/frames_cnt.txt`
- Gom các body trong cùng một skeleton sequence theo `track_id`
- Frame không có body nào bị đánh dấu drop

### 3. `get_raw_denoised_data_2d.py` — Lọc nhiễu

- Input: `raw_data/raw_skes_data_2d.pkl`
- Output:
  - `denoised_data/raw_denoised_joints_2d.pkl`
  - `denoised_data/raw_denoised_confidence_2d.pkl`
  - `denoised_data/frames_cnt_2d.txt`
- Lọc track quá ngắn (`noise_len_thres = 2`)
- Giữ tối đa số body, sắp xếp theo motion (track có motion cao nhất được chọn trước)

### 4. `seq_transformation_2d.py` — Transform & xuất NPZ

- Input: Pickle ở bước 3
- Output:
  - `dataset_2d_full.npz` — toàn bộ sample gộp chung
  - `dataset_per_person/` — mỗi file NPZ riêng cho từng person
- **Fill missing joints**: joint bị thiếu (confidence ≤ 0 hoặc tọa độ (0,0)) được:
  - Copy từ frame trước liền kề nếu có
  - Fallback về tọa độ trung điểm hông (left hip + right hip) / 2
- Chuẩn hóa tọa độ về **hip-center** (trừ trung điểm hông)
- Trim frame hợp lệ (chỉ giữ frame có ít nhất 1 joint khác 0)
- Loại person có < 30% frame hợp lệ
- Align/pad sequence về cùng số frame

## Cấu trúc thư mục

```
data/                     # Video input
models/                   # Model files
  yolov8n.pt
  rtmpose_s.onnx
configs/
  bytetrack_strong.yaml   # Config tracker
skeletons/                # Output bước 1 (.skeleton)
raw_data/                 # Output bước 2
denoised_data/            # Output bước 3
dataset_2d_full.npz       # Dataset tổng hợp
dataset_per_person/       # Dataset từng person riêng
statistics/               # Labels (tùy chọn)
  skes_available_name.txt
  label.txt
output_model_direct/      # Video demo model-direct
output_npz/               # Video demo từ NPZ tổng hợp
output_npz_person/        # Video demo từ NPZ từng person
```

## Cài đặt

```toml
requires-python = ">=3.14"
dependencies = [
    "numpy",
    "opencv-python",
    "onnxruntime-gpu",
    "ultralytics",
    "argparse",
    "logging",
]
```

```bash
uv sync
```

Hoặc:

```bash
pip install numpy opencv-python onnxruntime-gpu ultralytics
```

## Sử dụng

### Pipeline đầy đủ (từ video → NPZ)

```bash
python python skeleton_raw.py
python python get_raw_skes_data_2d.py
python python get_raw_denoised_data_2d.py
python python seq_transformation_2d.py
```

Hoặc dùng `demo_test.py`:

```bash
python demo_test.py --mode full
```

### Tạo label từ cấu trúc thư mục

Nếu `skeletons/` được tổ chức theo class (mỗi class một thư mục con):

```bash
python build_skeleton_labels.py --skeleton-root skeletons --output-dir statistics
```

Sinh `statistics/skes_available_name.txt`, `statistics/label.txt`, `statistics/class_names.txt`.

### Demo video

```bash
# Model-direct (YOLO + RTMPose realtime)
python demo_test.py --mode test --input-video data/video.mp4

# Render từ dataset NPZ
python demo_test.py --mode test --input-video data/video.mp4

# Render từng person riêng
python demo_test.py --mode test-person --input-video data --dataset-npz dataset_per_person --output-dir-person output_npz_person
```

Tham số:

| Flag | Mô tả |
|------|-------|
| `--mode` | `full`, `test`, `test-person` |
| `-i / --input-video` | File video hoặc thư mục chứa video |
| `--dataset-npz` | File NPZ tổng hợp hoặc thư mục `dataset_per_person` |
| `--fps` | Override FPS output |
| `--output-dir-model` | Thư mục output model-direct |
| `--output-dir-npz` | Thư mục output NPZ tổng hợp |
| `--output-dir-person` | Thư mục output per-person |

### Dọn dẹp

```bash
bash clean.sh
```


## Tham số quan trọng

### `skeleton_raw.py`

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `TARGET_FPS` | `30.0` | Số frame xử lý mỗi giây (giảm để tăng tốc) |
| `DETECT_CONF_THRES` | `0.6` | Ngưỡng confidence YOLO |
| `CONF_THRES` | `0.6` | Ngưỡng confidence keypoint (joint dưới ngưỡng → `[0,0,0]`) |
| `MIN_VALID_JOINTS` | `15` | Số joint tối thiểu để frame hợp lệ |
| `MAX_PERSON` | `6` | Số người tối đa mỗi frame |
| `REASSOC_MAX_GAP` | `60` | Số frame tối đa để re-associate track |
| `REASSOC_MAX_CENTER_DIST` | `500.0` | Khoảng cách trung tâm tối đa |
| `REASSOC_MAX_POSE_DIST` | `0.5` | Khoảng cách pose tối đa |
| `MIN_BBOX_AREA_PX` | `0.0` | Diện tích bbox tối thiểu (pixel) |
| `MIN_BBOX_AREA_RATIO` | `0.00` | Diện tích bbox tối thiểu (% frame) |
| `MIN_BBOX_ASPECT_RATIO` | `0.05` | Aspect ratio tối thiểu |
| `MAX_BBOX_ASPECT_RATIO` | `20.0` | Aspect ratio tối đa |

## Định dạng NPZ

### `dataset_2d_full.npz`

| Key | Shape | Mô tả |
|-----|-------|-------|
| `x` | `(N, max_frames, 52)` | Tọa độ joint đã hip-center (26 joints × 2) |
| `confidence` | `(N, max_frames, max_bodies, 26, 1)` | Confidence |
| `frames_cnt` | `(N,)` | Số frame hợp lệ mỗi sample |
| `label` | `(N,)` | Nhãn số |
| `y` | `(N, num_classes)` | One-hot label |
| `names` | `(N,)` | Tên sample |
| `global_origin_xy` | `(N, 2)` | Tọa độ gốc hip-center (để phục hồi) |

### `dataset_per_person/<name>__p<idx>.npz`

Mỗi file chứa 1 person duy nhất, cấu trúc giống trên với `N=1`.

## Xử lý joint thiếu

Trong `seq_transformation_2d.py:fill_missing_joints`, joint bị thiếu (confidence ≤ 0 và tọa độ `(0,0)`) được xử lý:

1. **Copy từ frame trước** nếu frame trước có joint hợp lệ
2. **Fallback hip center** — lấy trung điểm giữa left hip (index 11) và right hip (index 12) của frame hiện tại; nếu cả hai hip đều thiếu thì lấy từ frame trước
3. **Gán confidence = 1.0** cho joint đã được fill

Điều này đảm bảo mọi frame trong NPZ đều có đủ 26 keypoint với tọa độ hợp lệ.
