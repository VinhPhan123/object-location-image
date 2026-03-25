import tkinter as tk
from tkinter import ttk

import os

import cv2
import numpy as np
from PIL import Image, ImageTk
from numpy.random import f
import torch

from lightglue import SuperPoint, LightGlue
from lightglue.utils import rbd

from core.processing import preprocess, filter_kps_desc_in_roi, get_rectification_maps, get_calibration_data
from core.stereo import calculate_stereo_from_matches
from utils.helper import list_stereo_pairs

from pathlib import Path
from datetime import datetime

from utils.exporter import export_stereo_result_to_excel
from config import (
    IMAGE_DIR,
    SP_MAX_NUM_KEYPOINTS,
    MIN_STEREO_NUM_POINTS,
    MAX_STEREO_NUM_POINTS,
    TORCH_DEVICE_PREFERENCE,
    CROP_DISPLAY_HEIGHT,
    CROP_DISPLAY_MAX_WIDTH,
    YAML_FILE,
)

class CanvasView(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg="#1c1c1c")

        # canvas + scroll
        self.canvas = tk.Canvas(self, bg="#232323", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.vert_scroll = ttk.Scrollbar(
            self, orient="vertical", command=self.canvas.yview
        )
        self.vert_scroll.pack(side="right", fill="y")
        self.hori_scroll = ttk.Scrollbar(
            self, orient="horizontal", command=self.canvas.xview
        )
        self.hori_scroll.pack(side="bottom", fill="x")
        self.canvas.configure(
            yscrollcommand=self.vert_scroll.set, xscrollcommand=self.hori_scroll.set
        )

        # calibration data
        self.maps_left = None
        self.maps_right = None

        self.baseline = None
        self.focal_length = None
        self.cx = None
        self.cy = None

        # image data
        self.img1 = None
        self.img2 = None
        self.processed1 = None
        self.processed2 = None
        self.matchesL = None
        self.matchesR = None
        
        # ROI
        self.roi_start = None
        self.roi_end = None
        self.rect_bbox = None
        self.canvas_scale = 1.0

        self.imgtk = None
        self.last_canvas_img = None
        self.current_show = None
        
        self.images_dir = IMAGE_DIR
        self.current_pair_name = None

        # event binding
        self.canvas.bind("<ButtonPress-1>", self.on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.bind("<Configure>", self.on_resize)

        # nền xám ban đầu
        self.show_image(np.ones((600, 900, 3), dtype=np.uint8) * 220)

        # lưu tất cả lần mapping để export nhiều lần một lúc
        self.results = []

    
    def clear_results(self, info_lbl):
        """Xóa toàn bộ danh sách kết quả đã lưu trong bộ nhớ tạm."""
        count = len(self.results)
        self.results = [] # Reset danh sách về rỗng
        info_lbl.config(text=f"Đã xóa {count} kết quả trong danh sách export.")

    # --------- file & image loading ---------
    def list_pairs(self):
        """Trả về danh sách base names (cặp ảnh)."""
        return list_stereo_pairs(self.images_dir)

    def load_selected_pair(self, base_name, info_lbl):
        """
        base_name: phần "*" trong "*_img1.jpg" & "*_img2.jpg"
        """
        if not base_name:
            info_lbl.config(text="Hãy chọn một cặp ảnh.")
            return

        pathL = self.images_dir / f"left{base_name}.png"
        pathR = self.images_dir / f"right{base_name}.png"

        self.img1 = cv2.imread(str(pathL))
        self.img2 = cv2.imread(str(pathR))

        if self.img1 is not None and self.img2 is not None:
            self.show_image(np.hstack([self.img1, self.img2]))
            info_lbl.config(text=f"Tải thành công cặp: {base_name}")
            
            self.maps_left, self.maps_right = get_rectification_maps(YAML_FILE, (self.img1.shape[1], self.img1.shape[0]))
            P1, T = get_calibration_data(YAML_FILE)
            
            self.focal_length = P1[0, 0]  # fx - px
            self.cx = P1[0, 2]              # px
            self.cy = P1[1, 2]              # px
            self.baseline = abs(T[0][0])*1000  # |Tx| - mm

            print(f"Focal length (px): {self.focal_length}")
            print(f"Baseline (mm): {self.baseline}")
            print(f"Principal point (cx, cy) (px): ({self.cx}, {self.cy})")

            self.processed1 = None
            self.processed2 = None
            self.matchesL = None
            self.matchesR = None
            self.current_pair_name = base_name
            self.reset_roi(info_lbl, reset_img=False)
        else:
            info_lbl.config(text=f"Không đọc được ảnh: {pathL.name} hoặc {pathR.name}")


    # --------- hiển thị ảnh ---------

    def show_image(self, img, draw_roi=True):
        can_w = self.canvas.winfo_width() or 1200
        can_h = self.canvas.winfo_height() or 700
        H, W = img.shape[:2]
        fx = min(can_w / W, can_h / H, 1.0)
        self.canvas_scale = fx

        out = cv2.resize(img, (max(1, int(W * fx)), max(1, int(H * fx))))
        showimg = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(showimg)
        self.imgtk = ImageTk.PhotoImage(image=im)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.imgtk)
        self.last_canvas_img = img.copy()
        self.current_show = out
        self.canvas.config(scrollregion=self.canvas.bbox("all"))

        if draw_roi and self.rect_bbox:
            self.draw_roi_rect(use_canvas_scale=True)

    # --------- chọn device Torch ---------

    def _get_device(self):
        if TORCH_DEVICE_PREFERENCE == "cpu":
            return torch.device("cpu")
        if TORCH_DEVICE_PREFERENCE == "cuda":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # auto
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------- Step 1: preprocess ---------

    def step1(self, info_lbl):
        if self.img1 is None or self.img2 is None:
            info_lbl.config(text="Hãy chọn cả ảnh trái & phải!")
            return
        self.processed1 = preprocess(self.img1, self.maps_left)
        self.processed2 = preprocess(self.img2, self.maps_right)

        vis = np.hstack([self.processed1, self.processed2])
        self.show_image(vis)
        info_lbl.config(text="Đã tiền xử lý (CLAHE, median, rectification).")
        self.reset_roi(info_lbl, reset_img=False)

    # --------- Step 2: matching ---------

    def step2(self, info_lbl):
        if self.processed1 is None or self.processed2 is None:
            self.step1(info_lbl)

        if (
            self.matchesL is not None
            and self.matchesR is not None
            and hasattr(self.matchesL, "shape")
            and self.matchesL.shape[0] > 0
        ):
            vis = np.hstack([self.processed1.copy(), self.processed2.copy()])
            for idx, ((x0, y0), (x1, y1)) in enumerate(
                zip(self.matchesL, self.matchesR)
            ):
                color = tuple(int(v) for v in np.random.randint(0, 255, size=3))
                cv2.circle(vis, (int(x0), int(y0)), 6, color, -1)
                cv2.putText(
                    vis,
                    str(idx + 1),
                    (int(x0) + 7, int(y0) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
                disp_w = self.img1.shape[1]
                cv2.circle(vis, (int(x1) + disp_w, int(y1)), 6, color, -1)
                cv2.putText(
                    vis,
                    str(idx + 1),
                    (int(x1) + disp_w + 7, int(y1) - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
            self.show_image(vis)
            info_lbl.config(text=f"Using cached matches: {len(self.matchesL)} points")
            return

        device = self._get_device()
        print(f"Using device: {device}")

        imgL_t = (
            torch.from_numpy(cv2.cvtColor(self.processed1, cv2.COLOR_BGR2RGB))
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        imgR_t = (
            torch.from_numpy(cv2.cvtColor(self.processed2, cv2.COLOR_BGR2RGB))
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        imgL_t, imgR_t = imgL_t.to(device), imgR_t.to(device)
        extractor = SuperPoint(max_num_keypoints=SP_MAX_NUM_KEYPOINTS).eval().to(device)

        with torch.no_grad():
            featsL = extractor.extract(imgL_t)
            featsR = extractor.extract(imgR_t)
            kpL = featsL["keypoints"][0].cpu().numpy()
            descL = featsL["descriptors"][0].cpu().numpy()
            kpR = featsR["keypoints"][0].cpu().numpy()
            descR = featsR["descriptors"][0].cpu().numpy()

        if self.rect_bbox is not None:
            roi_corners = np.array(self.rect_bbox, dtype=np.float32)
            kpL, descL = filter_kps_desc_in_roi(kpL, descL, roi_corners)

        if kpL.size == 0 or kpR.size == 0:
            self.matchesL = np.zeros((0, 2), dtype=np.float32)
            self.matchesR = np.zeros((0, 2), dtype=np.float32)
            info_lbl.config(
                text="No keypoints to match (empty ROI hoặc detector trả về rỗng)."
            )
            return

        featsL_roi = {
            "keypoints": torch.from_numpy(kpL).unsqueeze(0).to(device),
            "descriptors": torch.from_numpy(descL).unsqueeze(0).to(device),
        }
        featsR_all = {
            "keypoints": torch.from_numpy(kpR).unsqueeze(0).to(device),
            "descriptors": torch.from_numpy(descR).unsqueeze(0).to(device),
        }

        matcher = LightGlue(features="superpoint").eval().to(device)

        with torch.no_grad():
            out = matcher({"image0": featsL_roi, "image1": featsR_all})
            matches = rbd(out)
            mkptL = featsL_roi["keypoints"][0].cpu().numpy()
            mkptR = featsR_all["keypoints"][0].cpu().numpy()

            if "matches" not in matches or getattr(matches["matches"], "size", 0) == 0:
                self.matchesL = np.zeros((0, 2), dtype=np.float32)
                self.matchesR = np.zeros((0, 2), dtype=np.float32)
            else:
                m = matches["matches"]
                if torch.is_tensor(m):
                    m_np = m.cpu().numpy()
                elif isinstance(m, np.ndarray):
                    m_np = m
                else:
                    m_np = np.array(m)
                if m_np.ndim != 2 or m_np.shape[1] < 2:
                    self.matchesL = np.zeros((0, 2), dtype=np.float32)
                    self.matchesR = np.zeros((0, 2), dtype=np.float32)
                else:
                    idxL = m_np[:, 0].astype(int)
                    idxR = m_np[:, 1].astype(int)
                    ok = (idxL != -1) & (idxR != -1)
                    if np.sum(ok) == 0:
                        self.matchesL = np.zeros((0, 2), dtype=np.float32)
                        self.matchesR = np.zeros((0, 2), dtype=np.float32)
                    else:
                        self.matchesL = mkptL[idxL[ok]]
                        self.matchesR = mkptR[idxR[ok]]

        vis = np.hstack([self.processed1.copy(), self.processed2.copy()])
        for idx, ((x0, y0), (x1, y1)) in enumerate(zip(self.matchesL, self.matchesR)):
            color = tuple(int(v) for v in np.random.randint(0, 255, size=3))
            cv2.circle(vis, (int(x0), int(y0)), 6, color, -1)
            # cv2.putText(
            #     vis,
            #     str(idx + 1),
            #     (int(x0) + 7, int(y0) - 7),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.7,
            #     color,
            #     2,
            # )
            disp_w = self.img1.shape[1]
            cv2.circle(vis, (int(x1) + disp_w, int(y1)), 6, color, -1)
            # cv2.putText(
            #     vis,
            #     str(idx + 1),
            #     (int(x1) + disp_w + 7, int(y1) - 7),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.7,
            #     color,
            #     2,
            # )

        self.show_image(vis)
        info_lbl.config(text=f"Matching trong ROI: {len(self.matchesL)} điểm đã đánh số")
        self.reset_roi(info_lbl, reset_img=False)

    # --------- Step 3: mapping ROI ---------
    def step3(self, info_lbl):
        # 1) Kiểm tra dữ liệu đầu vào
        if self.rect_bbox is None or self.matchesL is None or self.matchesR is None:
            info_lbl.config(text="Khoanh ROI & match xong mới tính.")
            return

        roi_corners = np.array(self.rect_bbox, dtype=np.float32)
        roi_center = np.mean(roi_corners, axis=0)

        if len(self.matchesL) == 0:
            info_lbl.config(text="Không có match point để tính toán.")
            return

        # 2) Lọc chỉ các match nằm TRONG ROI
        xs = self.matchesL[:, 0].astype(int)
        ys = self.matchesL[:, 1].astype(int)
        max_x = max(xs.max() + 5, 1)
        max_y = max(ys.max() + 5, 1)
        mask_roi = np.zeros((max_y, max_x), np.uint8)
        cv2.fillPoly(mask_roi, [roi_corners.astype(np.int32)], 1)
        inside = mask_roi[ys, xs] == 1

        matchesL_in = self.matchesL[inside]
        matchesR_in = self.matchesR[inside]

        if len(matchesL_in) < MIN_STEREO_NUM_POINTS:
            info_lbl.config(
                text=f"Trong ROI chỉ có {len(matchesL_in)} điểm matching (< MIN_STEREO_NUM_POINTS). Dừng."
            )
            return

        # 3) Chọn tối đa MAX_STEREO_NUM_POINTS điểm gần tâm ROI nhất
        n = min(MAX_STEREO_NUM_POINTS, len(matchesL_in))
        dists = np.linalg.norm(matchesL_in - roi_center, axis=1)
        top_idx = np.argsort(dists)[:n]
        selL = matchesL_in[top_idx]
        selR = matchesR_in[top_idx]

        # 4) Xác định ROI chữ nhật trái/phải
        xs_roi = [x for x, y in self.rect_bbox]
        ys_roi = [y for x, y in self.rect_bbox]
        lx0, lx1 = int(min(xs_roi)), int(max(xs_roi))
        ly0, ly1 = int(min(ys_roi)), int(max(ys_roi))
        ww = lx1 - lx0
        hh = ly1 - ly0

        # tạm dùng mean selR để định vị ROI phải
        meanR_est = np.mean(selR, axis=0)
        cxR_est, cyR_est = int(round(meanR_est[0])), int(round(meanR_est[1]))
        rx0 = int(cxR_est - ww // 2)
        ry0 = int(cyR_est - hh // 2)
        rx1 = rx0 + ww
        ry1 = ry0 + hh
        rx0 = max(0, rx0)
        ry0 = max(0, ry0)
        rx1 = min(self.processed2.shape[1], rx1)
        ry1 = min(self.processed2.shape[0], ry1)

        # 5) Crop trái/phải theo ROI
        cropL = self.processed1[ly0:ly1, lx0:lx1].copy()
        cropR = self.processed2[ry0:ry1, rx0:rx1].copy()

        # 6) Phân ngưỡng để tìm vật (tạo mask 0/255, 255 = vật)
        def detect_object_mask(bgr_img):
            hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
            v_channel = hsv[:, :, 2]
            _, mask = cv2.threshold(
                v_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            return mask

        mask_obj_L = detect_object_mask(cropL)
        mask_obj_R = detect_object_mask(cropR)

        # 6.1) Biến crop thành ảnh đen–trắng theo contour:
        #     vật (bên trong contour) = 255 (trắng), ngoài = 0 (đen)
        bw_L = np.zeros(mask_obj_L.shape, dtype=np.uint8)
        bw_L[mask_obj_L == 255] = 255
        
        bw_R = np.zeros(mask_obj_R.shape, dtype=np.uint8)
        bw_R[mask_obj_R == 255] = 255

        # 7) Tính tâm vật từ ảnh đen–trắng bằng trung bình trọng số cường độ
        # def get_object_centroid_intensity_from_bw(bw_img):
        #     intensity = bw_img.astype(np.float32)      # 255 trong vật, 0 ngoài
        #     h, w = bw_img.shape
        #     xs, ys = np.meshgrid(
        #         np.arange(w, dtype=np.float32),
        #         np.arange(h, dtype=np.float32),
        #     )
        #     total = intensity.sum()
        #     if total <= 1e-6:
        #         return None
        #     cx = [(xs * intensity).sum() / total for value in xs if value == 255]
        #     cy = [(ys * intensity).sum() / total for value in ys if value == 255]
        #     return (cx, cy)

        def get_object_centroid_from_bw(bw_img):
            """
            bw_img: uint8, 255 = vật, 0 = nền.
            Tâm = trung bình toạ độ (x,y) của tất cả pixel có giá trị 255.
            """
            ys, xs = np.where(bw_img == 0)  # hàng = y, cột = x
            if xs.size == 0:
                return None
            cx = xs.mean()
            cy = ys.mean()
            return (cx, cy)

        centroid_L_crop = get_object_centroid_from_bw(bw_L)
        centroid_R_crop = get_object_centroid_from_bw(bw_R)

        if centroid_L_crop is None or centroid_R_crop is None:
            info_lbl.config(text="Không tìm thấy vật (mask/cường độ không hợp lệ).")
            return

        # đưa về toạ độ ảnh gốc
        centroid_L = (centroid_L_crop[0] + lx0, centroid_L_crop[1] + ly0)
        centroid_R = (centroid_R_crop[0] + rx0, centroid_R_crop[1] + ry0)

        # 8) Chuẩn bị hiển thị crop (dùng ảnh đen–trắng + marker centroid)
        bw_L_rgb = cv2.cvtColor(bw_L, cv2.COLOR_GRAY2BGR)
        bw_R_rgb = cv2.cvtColor(bw_R, cv2.COLOR_GRAY2BGR)

        # vẽ centroid trên crop
        cv2.drawMarker(
            bw_L_rgb,
            (int(centroid_L_crop[0]), int(centroid_L_crop[1])),
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=20,
            thickness=3,
            line_type=cv2.LINE_AA,
        )

        cv2.drawMarker(
            bw_L_rgb,
            (int(bw_L_rgb.shape[1] // 2), int(bw_L_rgb.shape[0] // 2)),
            (0, 255, 0),
            markerType=cv2.MARKER_SQUARE,
            markerSize=15,
            thickness=2,
            line_type=cv2.LINE_AA,
        )

        cv2.drawMarker(
            bw_R_rgb,
            (int(centroid_R_crop[0]), int(centroid_R_crop[1])),
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=20,
            thickness=3,
            line_type=cv2.LINE_AA,
        )

        # 9) Vẽ overview trên ảnh full
        baseL = self.processed1.copy()
        baseR = self.processed2.copy()
        disp_w = self.img1.shape[1]
        vis = np.hstack([baseL, baseR])

        # all matches (cyan nhỏ)
        for (x0, y0), (x1, y1) in zip(self.matchesL, self.matchesR):
            color = (0, 180, 180)
            cv2.circle(vis, (int(x0), int(y0)), 3, color, -1)
            cv2.circle(vis, (int(x1) + disp_w, int(y1)), 3, color, -1)

        # ROI trái (xanh lá)
        ptsL = np.array(self.rect_bbox, np.int32)
        for i in range(4):
            x1, y1 = ptsL[i]
            x2, y2 = ptsL[(i + 1) % 4]
            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # ROI phải (xanh lá)
        cv2.rectangle(vis, (rx0 + disp_w, ry0), (rx1 + disp_w, ry1), (0, 255, 0), 2)

        # marker centroid trên ảnh full (vàng)
        cv2.drawMarker(
            vis,
            (int(centroid_L[0]), int(centroid_L[1])),
            (255, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=20,
            thickness=3,
            line_type=cv2.LINE_AA,
        )

        cv2.drawMarker(
            vis,
            (int(centroid_R[0]) + disp_w, int(centroid_R[1])),
            (255, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=20,
            thickness=3,
            line_type=cv2.LINE_AA,
        )

        # 10) Ghép overview + 2 crop BW
        h_disp = CROP_DISPLAY_HEIGHT
        w_disp_max = CROP_DISPLAY_MAX_WIDTH

        def resize_crop(crop):
            if crop.shape[0] > 0 and crop.shape[1] > 0:
                orig_h, orig_w = crop.shape[:2]
                new_w = int(orig_w * h_disp / orig_h)
                new_h = h_disp
                if new_w > w_disp_max:
                    scale = w_disp_max / new_w
                    final_w = w_disp_max
                    final_h = int(new_h * scale)
                else:
                    final_w = new_w
                    final_h = new_h
                return cv2.resize(crop, (final_w, final_h))
            return np.zeros((h_disp, w_disp_max, 3), np.uint8)

        cropL_vis = resize_crop(bw_L_rgb)
        cropR_vis = resize_crop(bw_R_rgb)
        cropshow = np.hstack([cropL_vis, cropR_vis])

        topshow = vis
        W_top = topshow.shape[1]
        W_crop = cropshow.shape[1]
        H_crop = cropshow.shape[0]
        if W_crop < W_top:
            pad = np.zeros((H_crop, W_top - W_crop, 3), dtype=np.uint8)
            cropshow_padded = np.hstack([cropshow, pad])
        else:
            cropshow_padded = cropshow[:, :W_top]
        full_show = np.vstack([topshow, cropshow_padded])
        self.show_image(full_show, draw_roi=False)

        # 11) Tính stereo từ 2 centroid
        centroid_L_arr = np.array([[centroid_L[0], centroid_L[1]]], dtype=np.float32)
        centroid_R_arr = np.array([[centroid_R[0], centroid_R[1]]], dtype=np.float32)

        res = calculate_stereo_from_matches(centroid_L_arr, centroid_R_arr, self.img1.shape, self.focal_length, self.baseline, self.cx, self.cy)
        if res is None:
            info_lbl.config(text="Tính toán thất bại: không đủ điểm hoặc disparity = 0.")
            return

        # 12) Lưu kết quả cho export (mm + µm)
        from datetime import datetime

        xL_um = res["xL_mm"] * 1000.0
        xR_um = res["xR_mm"] * 1000.0
        X_um = res["X"] * 1000.0
        Y_um = res["Y"] * 1000.0
        Z_um = res["Z"] * 1000.0

        res_export = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "detection_method": "centroid_from_bw_contour",
            "num_points_matched": int(n),
            "roi_center_x_px": float(roi_center[0]),
            "roi_center_y_px": float(roi_center[1]),

            # toạ độ pixel
            "centroid_L_x_px": float(centroid_L[0]),
            "centroid_L_y_px": float(centroid_L[1]),
            "centroid_R_x_px": float(centroid_R[0]),
            "centroid_R_y_px": float(centroid_R[1]),

            # mm
            "xL_mm": float(res["xL_mm"]),
            "yL_mm": float(res["yL_mm"]),
            "xR_mm": float(res["xR_mm"]),
            "yR_mm": float(res["yR_mm"]),
            "X_mm": float(res["X"]),
            "Y_mm": float(res["Y"]),
            "Z_mm": float(res["Z"]),

            # góc
            "yaw_deg": float(res["yaw_deg"]),
            "pitch_deg": float(res["pitch_deg"]),

            # disparity
            "disparity_mm": float(res["disparity_mm"]),
        }
        self.results.append(res_export)

        txt = (
            f"Kết quả Stereo từ tâm vật (ảnh BW):\n"
            f"Centroid trái: ({centroid_L[0]:.1f}, {centroid_L[1]:.1f}) px\n"
            f"Centroid phải: ({centroid_R[0]:.1f}, {centroid_R[1]:.1f}) px\n"
            f"xL={res['xL_mm']:.2f}mm, xR={res['xR_mm']:.2f}mm\n"
            f"d={res['disparity_mm']:.2f}mm\n"
            f"X={res['X']:.1f}mm\nY={res['Y']:.1f}mm\nZ={res['Z']:.1f}mm\n"
            f"Yaw={res['yaw_deg']:.2f}°\nPitch={res['pitch_deg']:.2f}° \n"
            f"sum255 L: {(bw_L[0] == 255).mean()}, {(bw_L[1] == 255).mean()} ; shape: {bw_L.shape} \n"
            f"centroid ROI: ({bw_L.shape[0]/2}, {bw_L.shape[1]/2}) \n"
            f"centroid L crop: {centroid_L_crop} \n"
        )

        print(txt)

        info_lbl.config(text=txt)


    # --------- ROI & resize events ---------

    def on_canvas_press(self, event):
        if self.img1 is None:
            return
        if event.x < self.canvas.winfo_width() // 2:
            self.roi_start = (
                int(event.x / self.canvas_scale),
                int(event.y / self.canvas_scale),
            )
            self.roi_end = None

    def on_canvas_drag(self, event):
        if self.img1 is None or self.roi_start is None:
            return
        self.roi_end = (
            int(event.x / self.canvas_scale),
            int(event.y / self.canvas_scale),
        )
        self.update_roi_bbox()
        self.show_image(self.last_canvas_img, draw_roi=True)

    def on_canvas_release(self, event):
        if self.img1 is None or self.roi_start is None:
            return
        self.roi_end = (
            int(event.x / self.canvas_scale),
            int(event.y / self.canvas_scale),
        )
        self.update_roi_bbox()
        self.show_image(self.last_canvas_img, draw_roi=True)

    def update_roi_bbox(self):
        if self.roi_start and self.roi_end:
            x0, y0 = self.roi_start
            x1, y1 = self.roi_end
            gx0, gy0 = min(x0, x1), min(y0, y1)
            gx1, gy1 = max(x0, x1), min(y0, y1)
            gx2, gy2 = max(x0, x1), max(y0, y1)
            gx3, gy3 = min(x0, x1), max(y0, y1)
            self.rect_bbox = [(gx0, gy0), (gx1, gy1), (gx2, gy2), (gx3, gy3)]
        else:
            self.rect_bbox = None

    def draw_roi_rect(self, use_canvas_scale=True):
        if self.rect_bbox:
            fx = self.canvas_scale if use_canvas_scale else 1.0
            pts = [(int(x * fx), int(y * fx)) for (x, y) in self.rect_bbox]
            for i in range(4):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % 4]
                self.canvas.create_line(x1, y1, x2, y2, fill="#00FFFF", width=2)
            for x, y in pts:
                self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#ff0064")

    def reset_roi(self, info_lbl, reset_img=True):
        self.rect_bbox = None
        self.roi_start = None
        self.roi_end = None
        if reset_img and self.img1 is not None and self.img2 is not None:
            vis = np.hstack(
                [
                    self.processed1 if self.processed1 is not None else self.img1,
                    self.processed2 if self.processed2 is not None else self.img2,
                ]
            )
            self.show_image(vis)
        info_lbl.config(text="Bạn có thể kéo-thả để vẽ lại ROI!")

    def on_resize(self, event):
        if getattr(self, "last_canvas_img", None) is not None:
            self.show_image(self.last_canvas_img)


    def export_excel(self, info_lbl):
        """
        Ghi tất cả kết quả mapping đã lưu (self.results) ra một file Excel mới
        trong thư mục export/ (mỗi lần 1 file, tên theo timestamp).
        """
        if not self.results:
            info_lbl.config(text="Chưa có kết quả Stereo để export. Hãy chạy Mapping ít nhất 1 lần.")
            return

        root_dir = Path(__file__).resolve().parents[1]
        export_dir = root_dir / "export"
        export_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_path = export_dir / f"stereo_{ts}.xlsx"

        try:
            export_stereo_result_to_excel(self.results, excel_path)
            full_path = str(excel_path.resolve())
            info_lbl.config(text=f"Đã export {len(self.results)} kết quả vào:\n{full_path}")
        except Exception as e:
            info_lbl.config(text=f"Lỗi export Excel: {e}")


    
    def get_all_centroids_from_bw(bw_img):
        """
        tìm tọa độ tâm của tất cả các khối (chấm đen) trong ảnh mask.
        """
        # tìm các đường bao (contours)
        contours, _ = cv2.findcontours(bw_img, cv2.retr_external, cv2.chain_approx_simple)
    
        centroids = []
        for cnt in contours:
            # tính toán moment để tìm tâm
            m = cv2.moments(cnt)
            if m["m00"] > 5:  # bỏ qua các đốm nhiễu quá nhỏ
                cx = m["m10"] / m["m00"]
                cy = m["m01"] / m["m00"]
                centroids.append((cx, cy))
        return centroids