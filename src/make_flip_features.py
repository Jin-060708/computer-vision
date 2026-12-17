import argparse
from pathlib import Path

import cv2
import numpy as np

HOG = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
SPLITS = ("train", "val", "test")


def extract_flipped(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"无法读取样本: {path}")
    if image.shape != (128, 64):
        image = cv2.resize(image, (64, 128), interpolation=cv2.INTER_AREA)
    image = cv2.flip(image, 1)
    feature = HOG.compute(image, winStride=(8, 8), padding=(0, 0))
    return feature.reshape(-1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="为 train/val/test 生成水平翻转后的 HOG 特征")
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features"))
    args = parser.parse_args()

    for split in SPLITS:
        source = args.feature_dir / f"{split}.npz"
        if not source.exists():
            raise FileNotFoundError(f"找不到特征文件: {source}")
        data = np.load(source, allow_pickle=False)
        paths = data["paths"]
        features = np.empty((len(paths), 3780), dtype=np.float32)
        for index, path in enumerate(paths):
            features[index] = extract_flipped(path)
            if (index + 1) % 500 == 0:
                print(f"{split}: {index + 1}/{len(paths)}", flush=True)
        output = args.feature_dir / f"{split}_flipped.npz"
        np.savez_compressed(output, X=features, y=data["y"], paths=paths)
        print(f"saved {output} {features.shape}", flush=True)


if __name__ == "__main__":
    main()
