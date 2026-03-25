import tkinter as tk

from gui.control_panel import ControlPanel
from gui.canvas_view import CanvasView


class StereoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stereo Matching Demo - Tkinter Modern App")
        self.geometry("1280x720")
        self.minsize(960, 600)

        # ----- Left control panel -----
        self.control_panel = ControlPanel(self)
        self.control_panel.pack(side="left", fill="y", padx=2, pady=2, anchor="n")

        # ----- Right canvas view -----
        self.canvas_view = CanvasView(self)
        self.canvas_view.pack(side="right", fill="both", expand=True)

        # nối control_panel với canvas_view
        self.control_panel.bind_canvas(self.canvas_view)
