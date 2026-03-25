import numpy as np
from config import PIXEL_SIZE_MM

# from config import FOCAL_LENGTH_MM, BASELINE_MM, PIXEL_SIZE_MM

def calculate_stereo_from_matches(matched_L, matched_R, img_shape, focal_length_px, baseline_mm, cx_px, cy_px):
    if not (len(matched_L) and len(matched_R)):
        print("Không có đủ điểm matching.")
        return None

    xL, yL = np.mean(matched_L, axis=0)
    xR, yR = np.mean(matched_R, axis=0)

    xL_mm = xL * PIXEL_SIZE_MM
    xR_mm = xR * PIXEL_SIZE_MM
    yL_mm = yL * PIXEL_SIZE_MM
    yR_mm = yR * PIXEL_SIZE_MM

    disparity_mm = xL_mm - xR_mm
    f = focal_length_px * PIXEL_SIZE_MM
    baseline = baseline_mm
    Z = (f * baseline) / disparity_mm if abs(disparity_mm) > 1e-8 else np.nan

    h, w = img_shape[:2]
    c_x = cx_px * PIXEL_SIZE_MM
    c_y = cy_px * PIXEL_SIZE_MM
    X = (xL_mm - c_x) * Z / f
    Y = (c_y - yL_mm) * Z / f

    yaw_rad = np.arctan2(X, Z)
    pitch_rad = np.arctan2(Y, np.sqrt(X ** 2 + Z ** 2))
    yaw_deg = np.degrees(yaw_rad)
    pitch_deg = np.degrees(pitch_rad)

    print("=== Stereo Vision mapping kết quả ===")
    print(f"Tâm chọn (trái): ({xL:.2f}, {yL:.2f})   (phải): ({xR:.2f}, {yR:.2f}) pixels")
    print(f"x_left(mm): {xL_mm:.4f}   x_right(mm): {xR_mm:.4f}")
    print("Disparity d (mm):", disparity_mm)
    print("Chiều sâu Z (mm):", Z)
    print("Không gian: X =", X, "mm, Y =", Y, "mm, Z =", Z, "mm")
    print("Yaw (deg):", yaw_deg, "Pitch (deg):", pitch_deg)
    print("=====================================")

    return {
        "xL_mm": xL_mm,
        "yL_mm": yL_mm,
        "xR_mm": xR_mm,
        "yR_mm": yR_mm,
        "disparity_mm": disparity_mm,
        "X": X,
        "Y": Y,
        "Z": Z,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "xL": xL,
        "yL": yL,
        "xR": xR,
        "yR": yR,
    }
