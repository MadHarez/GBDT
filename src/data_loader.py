# src/data_loader.py
import pandas as pd
import os                                   # ← 加上这行就解决！
from config import DATA_CONFIG


def load_dataset(dataset_name: str = "pricing"):
    """
    Load specified dataset
    """
    if dataset_name not in DATA_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATA_CONFIG.keys())}")

    config = DATA_CONFIG[dataset_name]
    file_path = config["path"]

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Data file not found!\n"
            f"Expected: {file_path}\n"
            f"Please put your Excel file in data/raw/ and name it correctly."
        )

    df = pd.read_excel(file_path)
    print(f"[{dataset_name.upper()}] Successfully loaded {df.shape[0]} rows × {df.shape[1]} columns")
    return df, config["task"], config["target"]