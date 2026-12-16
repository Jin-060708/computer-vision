import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

DATASET_ROOT = Path(r"archive/Train")

ANNOTATIONS_DIR = DATASET_ROOT / "Annotations"
IMAGES_DIR = DATASET_ROOT / "JPEGImages"


def parse_voc_xml(xml_path):

    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename")

    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))

    objects = []

    for obj in root.findall("object"):

        name = obj.findtext("name", default="unknown")
        pose = obj.findtext("pose", default="Unspecified")

        difficult = int(obj.findtext("difficult", "0"))
        truncated = int(obj.findtext("truncated", "0"))

        box = obj.find("bndbox")

        xmin = int(box.findtext("xmin"))
        ymin = int(box.findtext("ymin"))
        xmax = int(box.findtext("xmax"))
        ymax = int(box.findtext("ymax"))

        objects.append({
            "name": name,
            "pose": pose,
            "bbox": (xmin, ymin, xmax, ymax),
            "difficult": difficult,
            "truncated": truncated
        })

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "objects": objects
    }


def find_image(filename):

    # 优先使用 XML 中记录的文件名
    image_path = IMAGES_DIR / filename

    if image_path.exists():
        return image_path

    # 尝试常见图片后缀
    for suffix in [".jpg", ".jpeg", ".png", ".bmp"]:
        image_path = IMAGES_DIR / Path(filename).with_suffix(suffix)

        if image_path.exists():
            return image_path

    return None


def analyze_dataset():

    class_counter = Counter()
    pose_counter = Counter()

    valid_boxes = 0
    invalid_boxes = 0
    difficult_objects = 0
    missing_images = []

    xml_files = list(ANNOTATIONS_DIR.glob("*.xml"))

    for xml_path in xml_files:

        data = parse_voc_xml(xml_path)

        for obj in data["objects"]:

                    class_counter[obj["name"]] += 1
                    pose_counter[obj["pose"]] += 1

                    xmin, ymin, xmax, ymax = obj["bbox"]

                    # 检查坐标合法性
                    valid = (
                        0 <= xmin < xmax <= data["width"]
                        and
                        0 <= ymin < ymax <= data["height"]
                    )

                    if valid:
                        valid_boxes += 1
                    else:
                        invalid_boxes += 1

                    if obj["difficult"] == 1:
                        difficult_objects += 1

        image_path = find_image(data["filename"])

        if image_path is None:
            missing_images.append(data["filename"])
            continue

        # for obj in data["objects"]:

        #     class_counter[obj["name"]] += 1
        #     pose_counter[obj["pose"]] += 1

        #     xmin, ymin, xmax, ymax = obj["bbox"]

        #     # 检查坐标合法性
        #     valid = (
        #         0 <= xmin < xmax <= data["width"]
        #         and
        #         0 <= ymin < ymax <= data["height"]
        #     )

        #     if valid:
        #         valid_boxes += 1
        #     else:
        #         invalid_boxes += 1

        #     if obj["difficult"] == 1:
        #         difficult_objects += 1

    print("========== 数据集统计 ==========")

    print("XML 数量:", len(xml_files))
    print("类别统计:", dict(class_counter))
    print("姿态统计:", dict(pose_counter))

    print("合法框数量:", valid_boxes)
    print("异常框数量:", invalid_boxes)
    print("困难目标数量:", difficult_objects)
    print("缺失图片数量:", len(missing_images))


if __name__ == "__main__":
    analyze_dataset()
