# Skeleton Data Preprocessing Pipeline

Dự án xử lý video để trích xuất và tiền xử lý dữ liệu skeleton 2D cho các ứng dụng phân tích hành động.

## Các bước xử lý dữ liệu

### Bước 1: Video → 2D pose → raw skeleton

**Mục tiêu**: Trích xuất vị trí khớp (joints) từ video sử dụng mô hình YOLO-Pose

**Chi tiết xử lý**:
- Dùng YOLO-pose để phát hiện 17 joints mỗi người trên từng frame
- Theo dõi body track qua frame, gán track_id
- Lưu file txt `.skeleton` với cấu trúc:
  ```
  số frame
  số body mỗi frame
  track_id, num_joints, rồi x y conf cho từng joint
  ```

**File liên quan**: `skeleton_raw.py`

---

### Bước 2: Raw skeleton → Raw skeleton sequences / Body track

**Mục tiêu**: Tổ chức dữ liệu skeleton thành các sequence theo track_id

**Chi tiết xử lý**:
- Đọc file `.skeleton` và gom mỗi track id thành body track theo thời gian
- Bỏ các frame không có body, tính số frame mỗi file
- Tạo dữ liệu raw lưu dưới định dạng `.pkl`

**File liên quan**: `get_raw_skes_data_2d.py`

---

### Bước 3: Denoise / Chọn top N actor / Remove missing frames

**Mục tiêu**: Làm sạch và lọc dữ liệu

**Chi tiết xử lý**:
- Lọc nhiễu: loại body quá ngắn, loại track nhiễu/high spread
- Config chọn tối đa bao nhiêu người cho 1 sample
- Loại frame hoàn toàn missing
- Ghi dữ liệu denoised ra file `.pkl`

**File liên quan**: `get_raw_denoised_data_2d.py`

---

### Bước 4: Normalize + Align frames + Save NPZ

**Mục tiêu**: Chuẩn hoá và lưu dataset cuối cùng

**Chi tiết xử lý**:
- Chuẩn hoá toạ độ: dịch joints về origin dựa trên midpoint hai hông
- Đều hoá độ dài sequence: pad về cùng max_num_frames trong dataset
- Lưu dataset cuối: file `.npz` chứa:
  - x, y: toạ độ joints
  - label: nhãn hành động (nếu có)
  - confidence: độ tin cậy phát hiện
  - frames_cnt: số frame có dữ liệu
  - names: tên video/sequence

**File liên quan**: `seq_transformation_2d.py`, `build_skeleton_labels.py`

---



## Định dạng dữ liệu

- **Input**: Video files (`.mp4`, `.avi`, v.v.)
- **Intermediate**: 
  - `.skeleton`: File text chứa thông tin skeleton thô
  - `.pkl`: File pickle chứa dữ liệu sequence
- **Output**: `.npz`: File numpy compressed chứa dataset cuối cùng

## Yêu cầu

- Python 3.9
- YOLO-Pose model
- Các thư viện: numpy, pickle, opencv (và các thư viện khác tuỳ theo các script cụ thể)

## Cách sử dụng

Chạy các bước lần lượt theo thứ tự:

```bash
# Bước 1
python skeleton_raw.py

# Bước 2
python get_raw_skes_data_2d.py

# Bước 3
python get_raw_denoised_data_2d.py

# Bước 4
python seq_transformation_2d.py
```

---

**Ghi chú**: Xem chi tiết cấu hình và tham số trong từng file script.
