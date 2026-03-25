import pandas as pd
from pathlib import Path


def export_stereo_result_to_excel(results: list, filepath: Path):
    """
    Ghi nhiều dict kết quả ra 1 file Excel mới (mỗi dict = 1 dòng).
    results: list[dict]
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        raise ValueError("results is empty")

    df = pd.DataFrame(results)
    # đảm bảo cột timestamp nằm đầu tiên nếu có
    cols = list(df.columns)
    if "timestamp" in cols:
        cols.insert(0, cols.pop(cols.index("timestamp")))
        df = df[cols]

    df.to_excel(filepath, index=False)
