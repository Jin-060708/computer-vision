
import cv2
import random
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict


# =====================================
# 1. 路径配置
# =====================================

DATASET_ROOT = Path(r"archive")

OUTPUT_DIR = Path("data/samples")

SPLITS = ["train", "val", "test"]

WINDOW_W = 64
WINDOW_H = 128

MIN_BOX_W = 16
MIN_BOX_H = 32

BACKGROUND_PER_PERSON = 2
MAX_BACKGROUND_PER_IMAGE = 20

SEED = 42

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


# =====================================
# 2. 图片路径查找
# =====================================

def find_image(xml_path, filename, image_dir):

    # 优先使用 XML 自身的文件名
    # 例如 image (680).xml -> image (680).jpg
    stems = [
        xml_path.stem,
        Path(filename).stem if filename else None
    ]

    for stem in stems:

        if not stem:
            continue

        for ext in IMAGE_EXTENSIONS:

            image_path = image_dir / (stem + ext)

            if image_path.exists():
                return image_path

    return None


# =====================================
# 3. VOC XML 解析
# =====================================


def safe_int(value, default=0):
    """安全转换 XML 数值"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_voc_xml(xml_path):

    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename", "")

    size = root.find("size")

    if size is not None:
        xml_w = safe_int(size.findtext("width"))
        xml_h = safe_int(size.findtext("height"))
    else:
        xml_w = 0
        xml_h = 0

    objects = []

    for obj in root.findall("object"):

        name = obj.findtext("name", "unknown")

        difficult = safe_int(
            obj.findtext("difficult", "0")
        )

        box = obj.find("bndbox")

        if box is None:
            continue

        bbox = (
            safe_int(box.findtext("xmin"), -1),
            safe_int(box.findtext("ymin"), -1),
            safe_int(box.findtext("xmax"), -1),
            safe_int(box.findtext("ymax"), -1)
        )

        objects.append({
            "name": name,
            "difficult": difficult,
            "bbox": bbox
        })

    return filename, xml_w, xml_h, objects



# =====================================
# 4. VOC 坐标转换
# =====================================

# def convert_box(box, xml_w, xml_h, img_w, img_h):

#     xmin, ymin, xmax, ymax = box

#     sx = img_w / xml_w
#     sy = img_h / xml_h

#     x1 = round((xmin - 1) * sx)
#     y1 = round((ymin - 1) * sy)

#     x2 = round(xmax * sx)
#     y2 = round(ymax * sy)

#     x1 = max(0, min(x1, img_w))
#     y1 = max(0, min(y1, img_h))

#     x2 = max(0, min(x2, img_w))
#     y2 = max(0, min(y2, img_h))

#     if x2 <= x1 or y2 <= y1:
#         return None

#     return x1, y1, x2, y2

def resolve_xml_size(xml_w, xml_h, objects, img_w, img_h):
    """
    修复 XML 中缺失或为 0 的宽高。

    返回：
        (xml_w, xml_h, fallback_x, fallback_y)
        无法安全确定时返回 None
    """

    if img_w <= 0 or img_h <= 0:
        return None

    # 检查 X 坐标是否符合实际图片范围
    def valid_x():
        for obj in objects:
            xmin, ymin, xmax, ymax = obj["bbox"]

            if not (0 <= xmin < xmax <= img_w):
                return False

        return True

    # 检查 Y 坐标是否符合实际图片范围
    def valid_y():
        for obj in objects:
            xmin, ymin, xmax, ymax = obj["bbox"]

            if not (0 <= ymin < ymax <= img_h):
                return False

        return True

    fallback_x = False
    fallback_y = False

    if xml_w <= 0:
        if not valid_x():
            return None

        xml_w = img_w
        fallback_x = True

    if xml_h <= 0:
        if not valid_y():
            return None

        xml_h = img_h
        fallback_y = True

    return xml_w, xml_h, fallback_x, fallback_y

def convert_box(box, xml_w, xml_h, img_w, img_h):
    """
    将 VOC 标注坐标转换为 OpenCV / NumPy 裁剪坐标。

    VOC: 1-based 坐标
    Python: 0-based、左闭右开坐标

    返回：
        (x1, y1, x2, y2)
        无效时返回 None
    """

    # 检查所有尺寸
    if min(xml_w, xml_h, img_w, img_h) <= 0:
        return None

    try:
        xmin, ymin, xmax, ymax = map(int, box)
    except (TypeError, ValueError):
        return None

    # 检查标注框是否合法
    if not (
        0 <= xmin < xmax <= xml_w
        and
        0 <= ymin < ymax <= xml_h
    ):
        return None

    # 计算坐标缩放比例
    sx = img_w / xml_w
    sy = img_h / xml_h

    # VOC 转 Python 坐标
    x1 = round((xmin - 1) * sx)
    y1 = round((ymin - 1) * sy)

    x2 = round(xmax * sx)
    y2 = round(ymax * sy)

    # 限制在实际图片范围内
    x1 = max(0, min(x1, img_w))
    y1 = max(0, min(y1, img_h))

    x2 = max(0, min(x2, img_w))
    y2 = max(0, min(y2, img_h))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


# =====================================
# 5. 矩形框相交判断
# =====================================

def boxes_intersect(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])

    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    return x2 > x1 and y2 > y1


# =====================================
# 6. 图像尺寸统一
# =====================================

def resize_patch(crop):

    if crop is None or crop.size == 0:
        return None

    return cv2.resize(
        crop,
        (WINDOW_W, WINDOW_H),
        interpolation=cv2.INTER_AREA
    )


def save_patch(crop, path):

    patch = resize_patch(crop)

    if patch is None:
        return False

    return cv2.imwrite(str(path), patch)


# =====================================
# 7. 背景负样本采集
# =====================================

def sample_background(
    img_w,
    img_h,
    forbidden_boxes,
    count,
    rng
):

    results = []

    if img_w < WINDOW_W or img_h < WINDOW_H:
        return results

    attempts = count * 100

    for _ in range(attempts):

        if len(results) >= count:
            break

        # 使用不同大小的候选窗口
        h = rng.randint(
            WINDOW_H,
            max(WINDOW_H, min(img_h, 256))
        )

        w = round(h * 0.5)

        if w > img_w:
            continue

        x1 = rng.randint(0, img_w - w)
        y1 = rng.randint(0, img_h - h)

        candidate = (
            x1, y1,
            x1 + w, y1 + h
        )

        # 任何已标注目标都不能与背景窗口相交
        if any(
            boxes_intersect(candidate, box)
            for box in forbidden_boxes
        ):
            continue

        results.append(candidate)

    return results


# =====================================
# 8. 处理单个数据集划分
# =====================================

def process_split(split_name):

    print(f"\n正在处理 {split_name} ...")

    split_root = DATASET_ROOT / split_name

    annotation_dir = split_root / "Annotations"
    image_dir = split_root / "JPEGImages"

    if not annotation_dir.exists() or not image_dir.exists():
        raise FileNotFoundError(
            f"{split_name} 缺少 Annotations 或 JPEGImages 目录"
        )

    positive_dir = OUTPUT_DIR / split_name / "positive"
    negative_dir = OUTPUT_DIR / split_name / "negative"

    positive_dir.mkdir(parents=True, exist_ok=True)
    negative_dir.mkdir(parents=True, exist_ok=True)

    # 清理本程序以前生成的 JPG 样本
    for folder in [positive_dir, negative_dir]:
        for file in folder.glob("*.jpg"):
            file.unlink()

    rng = random.Random(SEED)

    stats = defaultdict(int)

    xml_files = sorted(annotation_dir.glob("*.xml"))

    stats["xml_count"] = len(xml_files)

    for xml_path in xml_files:

        filename, xml_w, xml_h, objects = parse_voc_xml(
            xml_path
        )

        image_path = find_image(
            xml_path,
            filename,
            image_dir
        )

        if image_path is None:
            stats["missing_images"] += 1
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            stats["read_errors"] += 1
            continue

        img_h, img_w = image.shape[:2]

        # # 保存所有有效目标框，用于排除背景采样
        # all_boxes = []

        # person_boxes = []
        # person_like_boxes = []

        # # ---------------------------
        # # A. 解析目标框
        # # ---------------------------

        # for obj in objects:

        #     box = convert_box(
        #         obj["bbox"],
        #         xml_w,
        #         xml_h,
        #         img_w,
        #         img_h
        #     )

        #     if box is None:
        #         stats["invalid_boxes"] += 1
        #         continue

        #     all_boxes.append(box)

        #     x1, y1, x2, y2 = box

        #     if (
        #         x2 - x1 < MIN_BOX_W
        #         or y2 - y1 < MIN_BOX_H
        #     ):
        #         stats["small_boxes"] += 1
        #         continue

        #     if obj["difficult"] == 1:
        #         stats["difficult_objects"] += 1
        #         continue

        #     if obj["name"] == "person":
        #         person_boxes.append(box)

        #     elif obj["name"] == "person-like":
        #         person_like_boxes.append(box)

        resolved = resolve_xml_size(
            xml_w,
            xml_h,
            objects,
            img_w,
            img_h
        )

        if resolved is None:
            stats["invalid_xml_size"] += 1
            continue

        xml_w, xml_h, fallback_x, fallback_y = resolved

        if fallback_x or fallback_y:
            stats["size_fallback"] += 1

        # 再转换所有目标框
        all_boxes = []
        person_boxes = []
        person_like_boxes = []

        for obj in objects:

            box = convert_box(
                obj["bbox"],
                xml_w,
                xml_h,
                img_w,
                img_h
            )

            if box is None:
                stats["invalid_boxes"] += 1
                continue

            all_boxes.append(box)

            x1, y1, x2, y2 = box

            if (
                x2 - x1 < MIN_BOX_W
                or y2 - y1 < MIN_BOX_H
            ):
                stats["small_boxes"] += 1
                continue

            if obj["difficult"] == 1:
                stats["difficult_objects"] += 1
                continue

            if obj["name"] == "person":
                person_boxes.append(box)

            elif obj["name"] == "person-like":
                person_like_boxes.append(box)

        # ---------------------------
        # B. 正样本：person
        # ---------------------------

        for index, box in enumerate(person_boxes):

            x1, y1, x2, y2 = box

            crop = image[y1:y2, x1:x2]

            path = (
                positive_dir /
                f"{xml_path.stem}_person_{index}.jpg"
            )

            if save_patch(crop, path):
                stats["positive"] += 1

        # ---------------------------
        # C. 负样本：person-like
        # ---------------------------

        for index, box in enumerate(person_like_boxes):

            # 只要与真实行人框有交集，就不使用
            overlaps_person = any(
                boxes_intersect(box, person_box)
                for person_box in person_boxes
            )

            if overlaps_person:
                stats["overlap_skipped"] += 1
                continue

            x1, y1, x2, y2 = box

            crop = image[y1:y2, x1:x2]

            path = (
                negative_dir /
                f"{xml_path.stem}_personlike_{index}.jpg"
            )

            if save_patch(crop, path):
                stats["person_like"] += 1
                stats["negative"] += 1

        # ---------------------------
        # D. 负样本：普通背景
        # ---------------------------

        desired = min(
            MAX_BACKGROUND_PER_IMAGE,
            max(
                2,
                len(person_boxes) * BACKGROUND_PER_PERSON
            )
        )

        bg_boxes = sample_background(
            img_w,
            img_h,
            all_boxes,
            desired,
            rng
        )

        for index, box in enumerate(bg_boxes):

            x1, y1, x2, y2 = box

            crop = image[y1:y2, x1:x2]

            path = (
                negative_dir /
                f"{xml_path.stem}_background_{index}.jpg"
            )

            if save_patch(crop, path):
                stats["background"] += 1
                stats["negative"] += 1

        stats["valid_images"] += 1

    return stats


# =====================================
# 9. 主程序
# =====================================

def main():

    total_stats = {}

    for split in SPLITS:

        stats = process_split(split)

        total_stats[split] = stats

    print("\n========== 样本生成统计 ==========")

    for split, stats in total_stats.items():

        print(f"\n[{split}]")

        print("XML 数量:", stats["xml_count"])
        print("有效图片:", stats["valid_images"])
        print("缺失图片:", stats["missing_images"])
        print("图片读取失败:", stats["read_errors"])

        print("正样本:", stats["positive"])

        print("person-like 负样本:", stats["person_like"])

        print("背景负样本:", stats["background"])

        print("负样本总数:", stats["negative"])

        print("重叠跳过:", stats["overlap_skipped"])

    print("\n输出位置:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
