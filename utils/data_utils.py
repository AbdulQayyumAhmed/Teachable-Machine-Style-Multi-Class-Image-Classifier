# utils/data_utils.py
import os
from PIL import Image
import numpy as np
from pathlib import Path

ALLOWED_EXT = {'.jpg', '.jpeg', '.png'}
DEFAULT_SIZE = (128, 128)  # use this for sklearn features and CNN input

def is_allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXT

def validate_image_bytes(file_bytes, max_bytes=5_000_000):
    # file_bytes: bytes-like or UploadedFile .getvalue()
    return (len(file_bytes) <= max_bytes)

def save_uploaded_image(uploaded_file, class_name, out_dir='data'):
    # uploaded_file is Streamlit's UploadedFile or bytes
    class_dir = os.path.join(out_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    # ensure filename uniqueness
    base = uploaded_file.name if hasattr(uploaded_file, 'name') else 'capture.png'
    filename = base
    count = 0
    while os.path.exists(os.path.join(class_dir, filename)):
        count += 1
        filename = f"{Path(base).stem}_{count}{Path(base).suffix}"
    path = os.path.join(class_dir, filename)
    with open(path, 'wb') as f:
        f.write(uploaded_file.getbuffer() if hasattr(uploaded_file, 'getbuffer') else uploaded_file)
    return path

def load_image(path, size=(128,128)):
    img = Image.open(path).convert('RGB')
    img = img.resize(size)
    arr = np.array(img)
    return arr

def load_dataset(data_dir='data', size=DEFAULT_SIZE):
    X = []
    y = []
    class_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls)
        for fname in os.listdir(cls_dir):
            fp = os.path.join(cls_dir, fname)
            try:
                arr = load_image(fp, size=size)
            except Exception:
                continue
            X.append(arr)
            y.append(idx)
    X = np.array(X)
    y = np.array(y)
    return X, y, class_names
