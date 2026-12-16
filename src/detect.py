import argparse
import json
import time
from pathlib import Path

import cv2
import joblib

from detection import (
    calculate_metrics,
    detect_image,
    draw_detections,
    load_hog_detector,
    match_detections,
    read_image,
    read_person_boxes,
    write_image,
)


def evaluate_split(args, model_info, hog):
    image_dir = args.dataset / args.split / "JPEGImages"
    annotation_dir = args.dataset / args.split / "Annotations"
    files = sorted(annotation_dir.glob("*.xml"))
    if args.limit:
        files = files[: args.limit]
    total_detections = 0
    total_truth = 0
    total_true_positives = 0
    matched_ious = []
    image_rows = []

    for index, annotation in enumerate(files, start=1):
        candidates = [image_dir / f"{annotation.stem}{ext}" for ext in (".jpg", ".jpeg", ".png", ".bmp")]
        image_path = next((path for path in candidates if path.is_file()), None)
        if image_path is None:
            continue
        image = read_image(image_path)
        if image is None:
            continue
        truth = read_person_boxes(annotation, image.shape)
        detections = detect_image(
            image, hog, args.threshold, args.scale, args.stride, args.nms, args.max_side
        )
        true_positives, overlaps = match_detections(detections, truth, args.iou)
        total_detections += len(detections)
        total_truth += len(truth)
        total_true_positives += true_positives
        matched_ious.extend(overlaps)
        image_rows.append({"image": str(image_path), "predicted_boxes": len(detections), "ground_truth_boxes": len(truth), "true_positive": true_positives})

        if args.output and index <= args.max_visuals:
            visual = draw_detections(image, detections, truth if args.draw_truth else None)
            visual_dir = args.output / "visuals"
            visual_dir.mkdir(parents=True, exist_ok=True)
            write_image(visual_dir / f"{annotation.stem}.jpg", visual)
        if index % 10 == 0:
            print(f"evaluated {index}/{len(files)} images", flush=True)

    result = calculate_metrics(total_detections, total_truth, total_true_positives, matched_ious, args.iou)
    result["split"] = args.split
    result["images_evaluated"] = len(image_rows)
    result["per_image"] = image_rows
    result["settings"] = {
        "model": str(args.model),
        "threshold": args.threshold,
        "nms": args.nms,
        "scale": args.scale,
        "stride": args.stride,
        "max_side": args.max_side,
        "iou_threshold": args.iou,
    }
    return result


def run_video(args, model_info, hog):
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"无法创建输出视频: {args.output}")
    frames = 0
    total_boxes = 0
    started = time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detections = detect_image(
            frame, hog, args.threshold, args.scale, args.stride, args.nms, args.max_side
        )
        total_boxes += len(detections)
        output = draw_detections(frame, detections)
        cv2.putText(output, f"boxes: {len(detections)}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 0), 2, cv2.LINE_AA)
        writer.write(output)
        frames += 1
    capture.release()
    writer.release()
    elapsed = time.perf_counter() - started
    return {
        "video": str(args.input),
        "output_video": str(args.output),
        "frames": frames,
        "total_boxes": total_boxes,
        "average_boxes_per_frame": total_boxes / frames if frames else 0,
        "processing_fps": frames / elapsed if elapsed else 0,
        "settings": {
            "model": str(args.model),
            "threshold": args.threshold,
            "nms": args.nms,
            "max_side": args.max_side,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="SVM/HOG 行人图片、视频检测和 VOC 框级评估")
    parser.add_argument("input", nargs="?", type=Path, help="图片或视频路径")
    parser.add_argument("--model", type=Path, default=Path("models/pedestrian_svm_linear_flip.joblib"))
    parser.add_argument("--output", type=Path, default=Path("output/detection"))
    parser.add_argument("--dataset", type=Path, default=Path("archive"))
    parser.add_argument("--split", choices=("Train", "Val", "Test"), default="Test")
    parser.add_argument("--evaluate", action="store_true", help="使用 VOC 标注评估图片框")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=1.05)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None, help="覆盖模型保存的决策阈值")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS 的 IoU 阈值")
    parser.add_argument("--max-side", type=int, default=1000, help="检测前把长边缩放到该值；0 表示不缩放")
    parser.add_argument("--draw-truth", action="store_true")
    parser.add_argument("--max-visuals", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="评估时只处理前 N 张标注图像，0 表示全部")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.evaluate and args.input is None:
        parser.error("提供图片/视频路径，或指定 --evaluate")
    if not args.model.is_file():
        parser.error(f"模型不存在: {args.model}，请先运行对应的训练脚本")
    model_info = joblib.load(args.model)
    if args.threshold is None:
        args.threshold = float(model_info["threshold"])
    try:
        hog = load_hog_detector(model_info)
    except ValueError as error:
        parser.error(str(error))

    if args.evaluate:
        args.output.mkdir(parents=True, exist_ok=True)
        result = evaluate_split(args, model_info, hog)
        report_path = args.output / f"{args.split.lower()}_metrics.json"
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if key != "per_image"}, ensure_ascii=False, indent=2))
        print(f"metrics: {report_path}")
        return

    if args.input.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        print(json.dumps(run_video(args, model_info, hog), ensure_ascii=False, indent=2))
        return

    image = read_image(args.input)
    if image is None:
        parser.error(f"无法读取图片: {args.input}")
    detections = detect_image(
        image, hog, args.threshold, args.scale, args.stride, args.nms, args.max_side
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not write_image(args.output, draw_detections(image, detections)):
        parser.error(f"无法写入图片: {args.output}")
    result = {
        "input": str(args.input),
        "output_image": str(args.output),
        "box_count": len(detections),
        "detections": detections,
        "settings": {
            "model": str(args.model),
            "threshold": args.threshold,
            "nms": args.nms,
            "max_side": args.max_side,
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
