
import cv2
import random
import matplotlib.pyplot as plt

from pathlib import Path


# 样本目录
SAMPLE_ROOT = Path("data/samples")

# 每个类别随机展示多少张
SHOW_COUNT = 6

SEED = 42


def get_images(folder):

    return sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    ])


def inspect_split(split_name, rng):

    print(f"\n========== {split_name} ==========")

    split_dir = SAMPLE_ROOT / split_name

    categories = {
        "Positive": split_dir / "positive",
        "Negative": split_dir / "negative"
    }

    samples = {}

    for name, folder in categories.items():

        if not folder.exists():
            print(f"{name} 文件夹不存在")
            samples[name] = []
            continue

        images = get_images(folder)

        print(f"{name} 总数量: {len(images)}")

        if len(images) > SHOW_COUNT:
            images = rng.sample(images, SHOW_COUNT)

        samples[name] = images

    ncols = max(
        1,
        max(len(v) for v in samples.values())
    )

    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(3 * ncols, 5)
    )

    # 保证 axes 始终是二维结构
    if ncols == 1:
        axes = axes.reshape(2, 1)

    for row, category in enumerate(
        ["Positive", "Negative"]
    ):

        for col in range(ncols):

            ax = axes[row, col]
            ax.axis("off")

            if col >= len(samples[category]):
                continue

            path = samples[category][col]

            image = cv2.imread(str(path))

            if image is None:
                print("读取失败:", path)
                continue

            h, w = image.shape[:2]

            print(
                f"{category}: {path.name}, "
                f"尺寸={w}x{h}"
            )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            ax.imshow(image)

            ax.set_title(
                f"{category}\n{path.name}",
                fontsize=8
            )

    plt.suptitle(
        f"{split_name.upper()} Sample Inspection"
    )

    plt.tight_layout()

    # 保存预览图
    output_dir = Path("data/previews")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = (
        output_dir / f"{split_name}_preview.png"
    )

    plt.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("预览图已保存:", save_path)

    plt.show()
    plt.close()


def main():

    rng = random.Random(SEED)

    for split in ["train", "val", "test"]:

        inspect_split(split, rng)


if __name__ == "__main__":
    main()
