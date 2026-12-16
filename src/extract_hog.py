
import cv2
import numpy as np

from pathlib import Path

# ============================
# 1. 路径配置
# ============================

SAMPLE_ROOT = Path("data/samples")
FEATURE_ROOT = Path("data/features")

SPLITS = ["train", "val", "test"]

WINDOW_SIZE = (64, 128)

# ============================
# 2. 初始化 HOG
# ============================

hog = cv2.HOGDescriptor(
    (64, 128),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

FEATURE_DIM = hog.getDescriptorSize()

print("HOG 特征维度:", FEATURE_DIM)

assert FEATURE_DIM == 3780


# ============================
# 3. 单张图片特征提取
# ============================

def extract_feature(image_path):

    # 读取灰度图
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"图片读取失败: {image_path}"
        )

    # 检查尺寸
    if image.shape != (128, 64):

        image = cv2.resize(
            image,
            WINDOW_SIZE,
            interpolation=cv2.INTER_AREA
        )

    # 提取 HOG 特征
    feature = hog.compute(
        image,
        winStride=(8, 8),
        padding=(0, 0)
    )

    feature = feature.reshape(-1)

    if feature.size != FEATURE_DIM:
        raise ValueError(
            f"特征维度异常: {feature.size}"
        )

    return feature.astype(np.float32)


# ============================
# 4. 处理一个数据集
# ============================

def extract_split(split_name):

    print(f"\n处理数据集: {split_name}")

    features = []
    labels = []
    source_paths = []

    class_dirs = [
        ("positive", 1),
        ("negative", -1)
    ]

    for folder_name, label in class_dirs:

        folder = SAMPLE_ROOT / split_name / folder_name

        if not folder.exists():
            print("文件夹不存在:", folder)
            continue

        image_paths = sorted([
            p for p in folder.iterdir()
            if p.suffix.lower() in [
                ".jpg", ".jpeg", ".png", ".bmp"
            ]
        ])

        print(
            f"{folder_name} 图片数量:",
            len(image_paths)
        )

        for image_path in image_paths:

            try:
                feature = extract_feature(image_path)

                features.append(feature)
                labels.append(label)
                source_paths.append(str(image_path))

            except Exception as e:

                print(
                    f"[跳过] {image_path.name}: {e}"
                )

    # 整理成 NumPy 数组
    if features:

        X = np.stack(features).astype(np.float32)

    else:

        X = np.empty(
            (0, FEATURE_DIM),
            dtype=np.float32
        )

    y = np.asarray(labels, dtype=np.int32)

    source_paths = np.asarray(
        source_paths,
        dtype=str
    )

    # 保存特征
    FEATURE_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = FEATURE_ROOT / f"{split_name}.npz"

    np.savez_compressed(
        save_path,
        X=X,
        y=y,
        paths=source_paths
    )

    # 输出统计
    positive_count = np.sum(y == 1)
    negative_count = np.sum(y == -1)

    print("\n特征矩阵形状:", X.shape)
    print("正样本:", positive_count)
    print("负样本:", negative_count)
    print("特征文件:", save_path)


# ============================
# 5. 主程序
# ============================

def main():

    for split in SPLITS:
        extract_split(split)

    print("\n所有 HOG 特征提取完成！")


if __name__ == "__main__":
    main()
