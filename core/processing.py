from pathlib import Path

import os

import cv2
import numpy as np

def filter_kps_desc_in_roi(keypoints, descriptors, roi_corners):
    """
    Lọc keypoints & descriptors nằm trong ROI (đa giác).
    """
    roi_poly = np.array([roi_corners], np.int32)
    xs = keypoints[:, 0].astype(int)
    ys = keypoints[:, 1].astype(int)

    max_x = max(xs.max() + 5, 1)
    max_y = max(ys.max() + 5, 1)
    mask = np.zeros((max_y, max_x), np.uint8)

    cv2.fillPoly(mask, roi_poly, 1)
    inside = mask[ys, xs] == 1
    return keypoints[inside], descriptors[inside]


def preprocess(img, maps):
    """
    Tiền xử lý ảnh: chuyển xám, CLAHE, median blur, rồi chuyển lại BGR.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    eq = cv2.medianBlur(eq, 3)

    rect = cv2.remap(eq, maps[0], maps[1], cv2.INTER_LINEAR)

    return cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)

def get_calibration_data(yml_path):
    """Đọc file YAML và trả về các ma trận hiệu chỉnh."""

    file_path_str = str(yml_path.resolve())

    # Kiểm tra file tồn tại
    if not os.path.exists(file_path_str):
        print(f"❌ LỖI: Không tìm thấy file tại: {file_path_str}")
        return None
    try:
        fs = cv2.FileStorage(file_path_str, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            print("❌ LỖI: Không thể mở file YAML. File bị lỗi hoặc sai định dạng.")
            return None
        # Đọc các ma trận
        P1 = fs.getNode("P1").mat()
        T = fs.getNode("T").mat()
        fs.release()
        return P1, T
        # P1 - projection matrix left - get focal length, c_x, c_y
        # T - translation vector - get baseline
        
    except Exception as e:
        print(f"❌ LỖI NGOẠI LỆ: {e}")
        return None

def get_rectification_maps(yml_path, image_size):
    """Đọc file YAML và tạo bảng ánh xạ (Maps) để chỉnh lưu ảnh."""
    file_path_str = str(yml_path.resolve())

    # Kiểm tra file tồn tại
    if not os.path.exists(file_path_str):
        print(f"❌ LỖI: Không tìm thấy file tại: {file_path_str}")
        return None, None

    try:
        fs = cv2.FileStorage(file_path_str, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            print("❌ LỖI: Không thể mở file YAML. File bị lỗi hoặc sai định dạng.")
            return None, None

        # Đọc các ma trận
        K1 = fs.getNode("K1").mat()
        D1 = fs.getNode("D1").mat()
        K2 = fs.getNode("K2").mat()
        D2 = fs.getNode("D2").mat()
        R1 = fs.getNode("R1").mat()
        P1 = fs.getNode("P1").mat()
        R2 = fs.getNode("R2").mat()
        P2 = fs.getNode("P2").mat()
        fs.release()

        # Tính toán Rectification Maps
        print("-> Đang tính toán Undistort & Rectify Maps...")
        left_map1, left_map2 = cv2.initUndistortRectifyMap(
            K1, D1, R1, P1, image_size, cv2.CV_16SC2
        )
        right_map1, right_map2 = cv2.initUndistortRectifyMap(
            K2, D2, R2, P2, image_size, cv2.CV_16SC2
        )
        return (left_map1, left_map2), (right_map1, right_map2)

    except Exception as e:
        print(f"❌ LỖI NGOẠI LỆ: {e}")
        return None, None

def rectify_images(img_left, img_right, map_l, map_r):
    """Áp dụng bản đồ chỉnh lưu lên ảnh."""
    l1, l2 = map_l
    r1, r2 = map_r
    rect_left = cv2.remap(img_left, l1, l2, cv2.INTER_LINEAR)
    rect_right = cv2.remap(img_right, r1, r2, cv2.INTER_LINEAR)
    return rect_left, rect_right

def draw_rectified_lines(img_l, img_r):
    """Vẽ đường kẻ ngang để kiểm tra độ thẳng hàng."""
    # Nối 2 ảnh thành 1 ảnh lớn (ngang)
    vis = np.concatenate((img_l, img_r), axis=1)
    h, w = img_l.shape[:2]
    
    # Vẽ đường kẻ xanh lá mỗi 40 pixel
    for y in range(0, h, 40):
        cv2.line(vis, (0, y), (w * 2, y), (0, 255, 0), 1)
        
    return vis