# Skeleton 2D Preprocessing Pipeline

Pipeline xử lý video thành dữ liệu skeleton 2D (`.npz`) cho bài toán nhận dạng hành động.

## Tổng quan

Pipeline gồm 4 bước chính:

1. `skeleton_raw.py`
- Đọc video từ `data/`
- Detect người bằng YOLO (`models/yolov8n.pt`)
- Lọc bbox nhỏ/méo (hữu ích khi object bị che khuất)
- Chạy RTMPose (`models/rtmpose_s.onnx`)
- Tracking theo `track_id`
- Xuất `.skeleton` vào `skeletons/`

2. `get_raw_skes_data_2d.py`
- Đọc toàn bộ `.skeleton`
- Gom theo `track_id`
- Lưu `raw_data/raw_skes_data_2d.pkl`
- Lưu thống kê frame vào `raw_data/frames_cnt.txt`

3. `get_raw_denoised_data_2d.py`
- Denoise theo chiều dài track + spread
- Giữ tối đa 2 actor
- Remove frame thiếu dữ liệu
- Lưu:
  - `denoised_data/raw_denoised_joints_2d.pkl`
  - `denoised_data/raw_denoised_confidence_2d.pkl`
  - `denoised_data/frames_cnt_2d.txt`

4. `seq_transformation_2d.py`
- Tịnh tiến tọa độ theo hip-center
- Align/pad sequence về cùng số frame
- Tạo one-hot label
- Xuất dataset cuối: `dataset_2d_full.npz`

## Cấu trúc thư mục quan trọng

- `data/`: video input (`.mp4`, `.avi`, `.mov`, `.mkv`)
- `models/`: model files
  - `yolov8n.pt`
  - `rtmpose_s.onnx`
- `skeletons/`: output bước 1
- `raw_data/`: output bước 2
- `denoised_data/`: output bước 3
- `dataset_2d_full.npz`: output cuối

## Cài đặt

`pyproject.toml` hiện khai báo:

- Python `>=3.14`
- `numpy`
- `opencv-python`
- `onnxruntime-gpu`
- `ultralytics`
- `logging`
- `argparse`

Ví dụ cài nhanh:

```bash
pip install -U numpy opencv-python onnxruntime-gpu ultralytics logging argparse
```

## Chạy pipeline

### Cách 1: chạy từng bước

```bash
python skeleton_raw.py
python get_raw_skes_data_2d.py
python get_raw_denoised_data_2d.py
python seq_transformation_2d.py
```

### Cách 2: chạy bằng CLI tổng hợp (`demo_test.py`)

Mode hiện tại:

- `-full` hoặc `--full`: chạy preprocess + demo video
- `--pre`: chỉ preprocess
- `--demo`: chỉ demo video
- Nếu không truyền mode: mặc định chạy full

Ví dụ:

```bash
# Full pipeline + tạo video demo output
python demo_test.py -full

# Chỉ preprocess
python demo_test.py --pre

# Chỉ demo video
python demo_test.py --demo -i data/video.mp4 -o output.mp4
```

Tham số model khi chạy demo:

```bash
python demo_test.py --demo \
  --model-dir models \
  --yolo-model models/yolov8n.pt \
  --pose-model models/rtmpose_s.onnx
```

## Tham số quan trọng trong `skeleton_raw.py`

- `MAX_PERSON`: số người tối đa mỗi frame
- `CONF_THRES`: ngưỡng confidence keypoint
- `MIN_BBOX_AREA_PX`: ngưỡng diện tích bbox tối thiểu (pixel)
- `MIN_BBOX_AREA_RATIO`: ngưỡng diện tích tối thiểu theo tỉ lệ frame
- `MIN_BBOX_ASPECT_RATIO`, `MAX_BBOX_ASPECT_RATIO`: lọc bbox quá mỏng/quá ngang
- `MAX_CENTER_DISTANCE`, `MAX_JOINT_DISTANCE`: ngưỡng match cho tracking

Nếu cần giảm detect người bị che khuất, tăng dần:

- `MIN_BBOX_AREA_PX`
- `MIN_BBOX_AREA_RATIO`
- `MIN_BBOX_ASPECT_RATIO`

## Định dạng output `dataset_2d_full.npz`

Các key chính:

- `x`: tọa độ joints đã normalize/align
- `y`: one-hot label
- `label`: nhãn class dạng số
- `confidence`: confidence của joints
- `frames_cnt`: số frame hợp lệ mỗi sample
- `names`: tên sequence
- `global_origin_xy`: gốc tọa độ dùng cho normalize

## Ghi chú

- Nếu không có `statistics/label.txt` và `statistics/skes_available_name.txt`, pipeline vẫn chạy với fallback label mặc định `0`.
- `demo_test.py` vẫn còn hàm verify/visualize trong code, nhưng CLI hiện tại không expose các mode này.
