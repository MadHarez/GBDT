# src/utils.py
import os

def ensure_directories():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)