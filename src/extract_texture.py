import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from texture_features import extract_texture_feature, TEXTURE_DIM


def main():
    parser = argparse.ArgumentParser(description="为 train/val/test 样本提取 LBP 纹理特征（含翻转版本）")
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()
    print("TEXTURE_DIM", TEXTURE_DIM, flush=True)
    for split in args.splits:
        source = args.feature_dir / f"{split}.npz"
        data = np.load(source, allow_pickle=False)
        paths = data["paths"]
        texture = np.empty((len(paths), TEXTURE_DIM), dtype=np.float32)
        texture_flipped = np.empty_like(texture)
        started = time.perf_counter()
        for index, path in enumerate(paths):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"无法读取样本: {path}")
            if image.shape != (128, 64):
                image = cv2.resize(image, (64, 128), interpolation=cv2.INTER_AREA)
            texture[index] = extract_texture_feature(image)
            texture_flipped[index] = extract_texture_feature(cv2.flip(image, 1))
            if (index + 1) % 1000 == 0:
                print(f"{split}: {index + 1}/{len(paths)}", flush=True)
        output = args.feature_dir / f"{split}_texture.npz"
        np.savez_compressed(
            output,
            T=texture,
            T_flipped=texture_flipped,
            y=data["y"],
            paths=paths,
            texture_dim=TEXTURE_DIM,
            grid_cols=4,
            grid_rows=8,
            method="uniform_lbp_8_1_59bins",
        )
        print(f"saved {output} {texture.shape} in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
