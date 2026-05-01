"""
Prepare MNIST data for QPA reproduction.
- Saves all 60k train images as data/mnist/train/{idx}.png
- Creates data/mnist/mnist.json  {relative_path -> label}
"""
import os
import gzip
import struct
import urllib.request
import numpy as np
import json
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, 'data', 'mnist')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
RAW_DIR = os.path.join(ROOT, 'MNIST', 'raw')
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

MIRRORS = [
    'https://storage.googleapis.com/cvdf-datasets/mnist/',
    'https://ossci-datasets.s3.amazonaws.com/mnist/',
]
FILES = [
    ('train-images-idx3-ubyte.gz', 'fd5ae9b16c8cfb38f26cf95c0b7f2879'),
    ('train-labels-idx1-ubyte.gz', 'd53e105ee54ea40749a09fcbcd1e9432'),
]

def download(filename):
    dest = os.path.join(RAW_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 10000:
        print(f"  {filename} already present, skipping.")
        return
    for mirror in MIRRORS:
        url = mirror + filename
        try:
            print(f"  Downloading {url} ...")
            urllib.request.urlretrieve(url, dest)
            if os.path.getsize(dest) > 10000:
                print(f"  Done ({os.path.getsize(dest)} bytes)")
                return
        except Exception as e:
            print(f"  Failed from {mirror}: {e}")
    raise RuntimeError(f"Could not download {filename}")

def load_mnist_images(path):
    with gzip.open(path, 'rb') as f:
        magic, n, rows, cols = struct.unpack('>IIII', f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    return data

def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        magic, n = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

print("Downloading MNIST files...")
for fname, _ in FILES:
    download(fname)

print("Loading MNIST binary files...")
images = load_mnist_images(os.path.join(RAW_DIR, 'train-images-idx3-ubyte.gz'))
labels = load_mnist_labels(os.path.join(RAW_DIR, 'train-labels-idx1-ubyte.gz'))
dataset = list(zip(images, labels))

print(f"MNIST train size: {len(dataset)}")

index = {}
for idx, (img_arr, label) in enumerate(tqdm(dataset, desc="Saving train images")):
    # img_arr is a 28x28 numpy uint8 array
    out_path = os.path.join(TRAIN_DIR, f'{idx}.png')
    if not os.path.exists(out_path):
        Image.fromarray(img_arr, mode='L').save(out_path)
    rel = f'train/{idx}.png'
    index[rel] = int(label)

json_path = os.path.join(DATA_DIR, 'mnist.json')
with open(json_path, 'w') as f:
    json.dump(index, f)

print(f"Saved {len(index)} images to {TRAIN_DIR}")
print(f"JSON index written to {json_path}")
