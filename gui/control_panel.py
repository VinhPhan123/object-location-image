import tkinter as tk
from tkinter import ttk


class ControlPanel(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg="#2c2c2c")

        tk.Label(
            self,
            text="Chọn cặp ảnh",
            fg="white",
            bg="#2c2c2c",
            font=("Arial", 12, "bold"),
        ).pack(pady=8)

        # 1 combobox cho tên cặp (base name)
        self.combo_pair = ttk.Combobox(self, width=32, state="readonly")
        self.combo_pair.pack(pady=2)

        self.btn_load = ttk.Button(self, text="Tải ảnh")
        self.btn_load.pack(pady=(0, 12))

        ttk.Separator(self, orient="horizontal").pack(fill="x", pady=8)
        self.btn_step1 = ttk.Button(self, text="1. Tiền xử lý")
        self.btn_step1.pack(pady=(10, 3), fill="x")
        self.btn_step2 = ttk.Button(self, text="2. Matching")
        self.btn_step2.pack(pady=3, fill="x")
        self.btn_step3 = ttk.Button(self, text="3. Mapping ROI")
        self.btn_step3.pack(pady=3, fill="x")
        self.btn_reset = ttk.Button(self, text="Reset ROI")
        self.btn_reset.pack(pady=(15, 3), fill="x")

        self.btn_export = ttk.Button(self, text="Export Excel")
        self.btn_export.pack(pady=(5, 3), fill="x")
        
        self.btn_clear_export = ttk.Button(self, text="Clear Export Data")
        self.btn_clear_export.pack(pady=3, fill="x")

        self.info_lbl = tk.Label(
            self,
            text="",
            wraplength=180,
            fg="#b0b0b0",
            bg="#2c2c2c",
            font=("Arial", 10),
        )
        self.info_lbl.pack(pady=12)

        self._canvas_view = None

    def bind_canvas(self, canvas_view):
        self._canvas_view = canvas_view

        # lấy danh sách base names
        pair_names = self._canvas_view.list_pairs()
        self.combo_pair["values"] = pair_names
        if pair_names:
            self.combo_pair.current(0)

        # gán callback
        self.btn_load.configure(
            command=lambda: self._canvas_view.load_selected_pair(
                self.combo_pair.get(), self.info_lbl
            )
        )
        self.btn_step1.configure(
            command=lambda: self._canvas_view.step1(self.info_lbl)
        )
        self.btn_step2.configure(
            command=lambda: self._canvas_view.step2(self.info_lbl)
        )
        self.btn_step3.configure(
            command=lambda: self._canvas_view.step3(self.info_lbl)
        )
        self.btn_reset.configure(
            command=lambda: self._canvas_view.reset_roi(
                self.info_lbl, reset_img=True
            )
        )
        self.btn_export.configure(
            command=lambda: self._canvas_view.export_excel(self.info_lbl)
        )
        self.btn_clear_export.configure(
            command=lambda: self._canvas_view.clear_results(self.info_lbl)
        )

        self.info_lbl.config(
            text="Chọn 1 cặp ảnh (base name), tiền xử lý, matching, mapping rồi kéo ROI trên ảnh trái."
        )
