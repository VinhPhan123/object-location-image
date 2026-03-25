from pathlib import Path


def ensure_folder(path: Path):
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def list_stereo_pairs(folder: Path):
    """
    Trả về danh sách tên cặp cơ sở, ví dụ:
    ['60 cm', '90 cm', '100 cm', ...]
    nếu tồn tại cả '*_img1.jpg' và '*_img2.jpg'.
    """
    ensure_folder(folder)
    files = sorted(f.name for f in folder.glob("*.png"))

    bases = set()
    for f in files:
        if f.startswith("left"):
            base = f[+len("left"):-len(".png")]
            # chỉ chấp nhận nếu có luôn img2
            img2_name = f"right{base}.png"
            if img2_name in files:
                bases.add(base)

    return sorted(bases)
