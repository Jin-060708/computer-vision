
import numpy as np
from pathlib import Path
from collections import Counter


FEATURE_DIR = Path("data/features")

SPLITS = ["train", "val", "test"]


def identify_group(path):

    # 兼容 Windows 和 Linux 路径分隔符
    filename = str(path).replace("\\", "/").split("/")[-1].lower()

    if "_personlike_" in filename:
        return "person-like"

    elif "_background_" in filename:
        return "background"

    elif "_person_" in filename:
        return "person"

    return "unknown"


def count_split(split):

    file_path = FEATURE_DIR / f"{split}.npz"

    if not file_path.exists():
        print(f"[错误] 文件不存在: {file_path}")
        return None

    data = np.load(file_path, allow_pickle=False)

    X = data["X"]
    y = data["y"]
    paths = data["paths"]

    if len(y) != len(paths):
        raise ValueError(f"{split}: 标签数量与路径数量不一致")

    counts = Counter()

    for label, path in zip(y, paths):

        group = identify_group(path)

        counts[group] += 1

        # 检查样本来源和标签是否匹配
        if group == "person" and label != 1:
            print("[标签异常]", path)

        elif group in ["person-like", "background"] and label != -1:
            print("[标签异常]", path)

    print(f"\n========== {split.upper()} ==========")

    print("特征矩阵:", X.shape)

    print("Positive (person):", counts["person"])
    print("Negative (person-like):", counts["person-like"])
    print("Negative (background):", counts["background"])

    negative_total = (
        counts["person-like"] +
        counts["background"]
    )

    print("Negative Total:", negative_total)
    print("Unknown:", counts["unknown"])

    if negative_total > 0:
        print(
            "person-like 占负样本比例:",
            f"{counts['person-like'] / negative_total:.2%}"
        )

        print(
            "background 占负样本比例:",
            f"{counts['background'] / negative_total:.2%}"
        )

    return counts


def main():

    results = {}

    for split in SPLITS:
        results[split] = count_split(split)

    print("\n========== 三个数据集汇总 ==========")

    print(
        f"{'Dataset':<12}"
        f"{'Person':>10}"
        f"{'Person-like':>15}"
        f"{'Background':>15}"
        f"{'Negative Total':>18}"
    )

    for split, counts in results.items():

        if counts is None:
            continue

        print(
            f"{split:<12}"
            f"{counts['person']:>10}"
            f"{counts['person-like']:>15}"
            f"{counts['background']:>15}"
            f"{counts['person-like'] + counts['background']:>18}"
        )


if __name__ == "__main__":
    main()
