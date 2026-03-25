from pathlib import Path

# ==== ĐƯỜNG DẪN DỮ LIỆU ====
# Thư mục gốc project: cha của file config.py
BASE_DIR = Path(__file__).resolve().parent

# Thư mục chứa ảnh stereo
IMAGE_DIR = BASE_DIR / "Image"   # chứa: 60 cm_img1.jpg, 60 cm_img2.jpg, ...

# ==== THÔNG SỐ CAMERA STEREO ====
# FOCAL_LENGTH_MM = 3.5          # Tiêu cự (mm)
# BASELINE_MM = 216             # Khoảng cách 2 camera (mm)
PIXEL_SIZE_UM = 1.4            # Kích thước pixel (micromet)
PIXEL_SIZE_MM = PIXEL_SIZE_UM * 1e-3  # (mm/pixel)

# ==== CẤU HÌNH MÔ HÌNH FEATURE/MATCHING ====
# Số lượng keypoints tối đa cho SuperPoint
SP_MAX_NUM_KEYPOINTS = 2048

# Số điểm MIN/MAX trong ROI dùng để tính stereo (step3)
MIN_STEREO_NUM_POINTS = 1      # ví dụ: yêu cầu tối thiểu 1 điểm
MAX_STEREO_NUM_POINTS = 8      # ví dụ: tối đa 8 điểm dùng để tính toán

# Tùy chọn thiết bị cho PyTorch/LightGlue: "auto" hoặc "cpu" hoặc "cuda"
TORCH_DEVICE_PREFERENCE = "auto"  # "auto" = ưu tiên cuda nếu có

# ==== HIỂN THỊ GUI ====
# Chiều cao hiển thị crop trong step3
CROP_DISPLAY_HEIGHT = 1300
CROP_DISPLAY_MAX_WIDTH = 1500

# ==== Calbibration file (YAML) cho Rectification ====
YAML_FILE = BASE_DIR / "calibrations" / "stereo_cam.yml"