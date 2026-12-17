import contextlib
import io
import json
import os
import platform
import runpy
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
os.chdir(ROOT)
for candidate in (str(SRC), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from detection import (
    calculate_metrics,
    detect_image,
    intersection_over_union,
    load_hog_detector,
    match_detections,
    non_max_suppression,
)

OUTPUT_DIR = ROOT / "output" / "functional_tests"
REPORT_DIR = ROOT / "reports"
LINEAR_MODEL = ROOT / "models" / "pedestrian_svm_linear_flip.joblib"
RBF_MODEL = ROOT / "models" / "pedestrian_svm_rbf.joblib"
MODEL_FILES = {
    "baseline": ROOT / "models" / "pedestrian_svm_baseline.joblib",
    "optimized": ROOT / "models" / "pedestrian_svm_optimized.joblib",
    "linear_flip": LINEAR_MODEL,
    "rbf": RBF_MODEL,
}
POSITIVE_IMAGE = ROOT / "archive" / "Test" / "JPEGImages" / "image (13).jpg"
NEGATIVE_IMAGE = ROOT / "archive" / "Test" / "JPEGImages" / "image (126).jpg"


def run_cli(script, arguments):
    command = [str(SRC / script), *[str(value) for value in arguments]]
    old_argv = sys.argv
    sys.argv = command
    stream = io.StringIO()
    started = time.perf_counter()
    return_code = 0
    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            runpy.run_path(str(SRC / script), run_name="__main__")
    except SystemExit as error:
        return_code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        return_code = 1
        traceback.print_exc(file=stream)
    finally:
        sys.argv = old_argv
    return {
        "return_code": return_code,
        "output": stream.getvalue(),
        "elapsed_seconds": time.perf_counter() - started,
    }


def parse_json_output(text):
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise AssertionError("命令输出中没有 JSON")
    return json.loads(text[start : end + 1])


def load_cached_model(path, cache={}):
    key = str(path)
    if key not in cache:
        cache[key] = joblib.load(path)
    return cache[key]


def make_video(path, image_paths, fps=5, size=(640, 480)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"XVID"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"无法创建测试视频: {path}")
    count = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            writer.release()
            raise RuntimeError(f"无法读取测试图片: {image_path}")
        writer.write(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        count += 1
    writer.release()
    return count


def count_video_frames(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AssertionError(f"无法打开输出视频: {path}")
    frames = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        frames += 1
    capture.release()
    return frames


def case_models():
    details = {}
    for name, path in MODEL_FILES.items():
        if not path.is_file():
            raise AssertionError(f"模型文件不存在: {path}")
        info = joblib.load(path)
        if "model" not in info or "threshold" not in info:
            raise AssertionError(f"{path} 缺少 model/threshold 字段")
        if int(info.get("feature_dim", 0)) != 3780:
            raise AssertionError(f"{path} 特征维度不是 3780")
        model = info["model"]
        if hasattr(model, "coef_"):
            if tuple(model.coef_.shape) != (1, 3780):
                raise AssertionError(f"{path} 线性模型权重形状异常: {model.coef_.shape}")
            kind = "linear"
        else:
            if not hasattr(model, "support_vectors_") or model.support_vectors_.shape[1] != 3780:
                raise AssertionError(f"{path} RBF 支持向量形状异常")
            kind = "rbf"
        details[name] = {
            "path": str(path),
            "kind": kind,
            "size_mb": round(path.stat().st_size / 1048576, 2),
            "threshold": float(info["threshold"]),
        }
    linear_info = load_cached_model(LINEAR_MODEL)
    hog = load_hog_detector(linear_info)
    details["linear_detector_dimension"] = int(hog.getDescriptorSize())
    try:
        load_hog_detector(load_cached_model(RBF_MODEL))
    except ValueError as error:
        details["rbf_detector_rejected"] = str(error)
    else:
        raise AssertionError("RBF 模型不应通过 OpenCV HOG 检测器加载")
    return details, []


def case_metric_units():
    iou = intersection_over_union([0, 0, 10, 10], [5, 0, 10, 10])
    if abs(iou - 1.0 / 3.0) > 1e-9:
        raise AssertionError(f"IoU 计算错误: {iou}")
    truth = [[0, 0, 10, 10], [100, 100, 10, 10]]
    detections = [
        {"box": [0, 0, 10, 10], "score": 0.9},
        {"box": [0, 0, 10, 10], "score": 0.8},
        {"box": [100, 100, 10, 10], "score": 0.7},
    ]
    tp, overlaps = match_detections(detections, truth, 0.5)
    if tp != 2 or len(overlaps) != 2:
        raise AssertionError(f"一对一匹配错误: tp={tp}, overlaps={overlaps}")
    metrics = calculate_metrics(3, 2, 2, [1.0, 1.0], 0.5)
    if abs(metrics["precision"] - 2 / 3) > 1e-9 or abs(metrics["recall"] - 1.0) > 1e-9:
        raise AssertionError(f"指标计算错误: {metrics}")
    if abs(metrics["f1"] - 0.8) > 1e-9 or abs(metrics["mean_iou"] - 1.0) > 1e-9:
        raise AssertionError(f"F1 或 mean_iou 错误: {metrics}")
    counts = metrics["box_counts"]
    if counts != {"predicted": 3, "ground_truth": 2, "true_positive": 2, "false_positive": 1, "false_negative": 0}:
        raise AssertionError(f"框数统计错误: {counts}")
    kept = non_max_suppression(
        [{"box": [0, 0, 10, 10], "score": 0.5}, {"box": [1, 1, 10, 10], "score": 0.9}], 0.3
    )
    if len(kept) != 1 or kept[0]["score"] != 0.9:
        raise AssertionError(f"NMS 结果错误: {kept}")
    return {"iou": iou, "tp": tp, "metrics": metrics, "nms_kept": kept}, []


def case_feature_consistency():
    info = load_cached_model(LINEAR_MODEL)
    model = info["model"]
    detector = np.append(model.coef_.reshape(-1), model.intercept_[0]).astype(np.float32)
    hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
    hog_with_svm = load_hog_detector(info)
    features = np.load(ROOT / "data" / "features" / "test.npz", allow_pickle=False)
    X = features["X"]
    paths = features["paths"]
    y = features["y"]
    picked = list(np.where(y == 1)[0][:3]) + list(np.where(y == -1)[0][:3])
    max_feature_diff = 0.0
    max_score_diff = 0.0
    max_detect_diff = 0.0
    for index in picked:
        image = cv2.imread(str(paths[index]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise AssertionError(f"样本读取失败: {paths[index]}")
        if image.shape != (128, 64):
            image = cv2.resize(image, (64, 128), interpolation=cv2.INTER_AREA)
        feature = hog.compute(image, winStride=(8, 8), padding=(0, 0)).reshape(-1).astype(np.float32)
        max_feature_diff = max(max_feature_diff, float(np.abs(feature - X[index]).max()))
        expected_score = float(model.decision_function(X[index : index + 1])[0])
        score = float(np.dot(feature, detector[:-1]) + detector[-1])
        max_score_diff = max(max_score_diff, abs(score - expected_score))
        rectangles, weights = hog_with_svm.detect(
            image, hitThreshold=-1e9, winStride=(8, 8), padding=(0, 0)
        )
        if len(weights):
            opencv_score = float(np.asarray(weights).reshape(-1)[0])
            max_detect_diff = max(max_detect_diff, abs(opencv_score - expected_score))
    if max_feature_diff > 1e-4 or max_score_diff > 1e-4 or max_detect_diff > 1e-3:
        raise AssertionError(
            f"特征/分数不一致: feature={max_feature_diff}, score={max_score_diff}, detect={max_detect_diff}"
        )
    return {
        "samples_checked": len(picked),
        "max_feature_diff": max_feature_diff,
        "max_score_diff": max_score_diff,
        "max_detect_diff": max_detect_diff,
    }, []


def prediction_case(expected_label):
    curve = np.load(ROOT / "data" / "evaluation" / "rbf_test_scores.npz", allow_pickle=False)
    y = curve["y_test"]
    scores = curve["test_scores"]
    paths = curve["paths"]
    threshold = float(curve["threshold"])
    if expected_label == "person":
        candidates = np.where((y == 1) & (scores >= threshold))[0]
        index = candidates[np.argmax(scores[candidates])]
    else:
        candidates = np.where((y == -1) & (scores < threshold))[0]
        index = candidates[np.argmin(scores[candidates])]
    result = run_cli("predict_image.py", [str(paths[index])])
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    expected_text = f"Prediction: {expected_label}"
    if expected_text not in result["output"]:
        raise AssertionError(f"未得到预期输出 {expected_text}: {result['output']}")
    return {
        "sample": str(paths[index]),
        "expected": expected_label,
        "rbf_score": float(scores[index]),
        "threshold": threshold,
        "command_seconds": result["elapsed_seconds"],
    }, []


def case_image_detection():
    output = OUTPUT_DIR / "image_detection.jpg"
    result = run_cli("detect.py", [str(POSITIVE_IMAGE), "--output", str(output)])
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    data = parse_json_output(result["output"])
    if not output.is_file() or output.stat().st_size == 0:
        raise AssertionError("检测结果图片未生成")
    if data["box_count"] != len(data["detections"]):
        raise AssertionError("box_count 与 detections 数量不一致")
    return {
        "image": str(POSITIVE_IMAGE),
        "box_count": data["box_count"],
        "threshold": data["settings"]["threshold"],
        "model": data["settings"]["model"],
        "command_seconds": result["elapsed_seconds"],
    }, [str(output)]


def case_threshold_override():
    output = OUTPUT_DIR / "image_detection_high_threshold.jpg"
    result = run_cli(
        "detect.py",
        [str(POSITIVE_IMAGE), "--output", str(output), "--threshold", "1.0"],
    )
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    data = parse_json_output(result["output"])
    if abs(float(data["settings"]["threshold"]) - 1.0) > 1e-9:
        raise AssertionError(f"阈值覆盖未生效: {data['settings']}")
    return {
        "box_count_at_threshold_1.0": data["box_count"],
        "threshold": data["settings"]["threshold"],
    }, [str(output)]


def case_blank_and_invalid():
    info = load_cached_model(LINEAR_MODEL)
    hog = load_hog_detector(info)
    threshold = float(info["threshold"])
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = detect_image(blank, hog, threshold, 1.05, 8, 0.45, 1000)
    if boxes:
        raise AssertionError(f"空白图不应检测到框: {boxes}")
    try:
        detect_image(None, hog, threshold)
    except ValueError:
        invalid_rejected = True
    else:
        raise AssertionError("None 输入未被拒绝")
    return {"blank_box_count": len(boxes), "invalid_input_rejected": invalid_rejected}, []


def case_no_person_image():
    info = load_cached_model(LINEAR_MODEL)
    hog = load_hog_detector(info)
    image = cv2.imread(str(NEGATIVE_IMAGE))
    if image is None:
        raise AssertionError(f"无法读取无行人图片: {NEGATIVE_IMAGE}")
    boxes = detect_image(image, hog, float(info["threshold"]), 1.05, 8, 0.45, 1000)
    return {
        "image": str(NEGATIVE_IMAGE),
        "predicted_boxes": len(boxes),
        "note": "无行人标注图片仅验证流程可运行；预测框数量受检测精度限制。",
    }, []


def case_video_detection():
    frames = [POSITIVE_IMAGE, ROOT / "archive" / "Test" / "JPEGImages" / "image (106).jpg", NEGATIVE_IMAGE]
    input_video = OUTPUT_DIR / "functional_test_input.avi"
    output_video = OUTPUT_DIR / "functional_test_output.avi"
    written = make_video(input_video, frames)
    result = run_cli(
        "detect.py",
        [str(input_video), "--output", str(output_video), "--max-side", "640"],
    )
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    data = parse_json_output(result["output"])
    if data["frames"] != written:
        raise AssertionError(f"处理帧数不一致: {data['frames']} != {written}")
    if not output_video.is_file():
        raise AssertionError("输出视频未生成")
    output_frames = count_video_frames(output_video)
    if output_frames != written:
        raise AssertionError(f"输出视频帧数异常: {output_frames}")
    return {
        "input_frames": written,
        "output_frames": output_frames,
        "total_boxes": data["total_boxes"],
        "processing_fps": data["processing_fps"],
        "command_seconds": result["elapsed_seconds"],
    }, [str(input_video), str(output_video)]


def case_evaluation_limit():
    output_dir = OUTPUT_DIR / "evaluation"
    result = run_cli(
        "detect.py",
        [
            "--evaluate",
            "--split",
            "Test",
            "--limit",
            "3",
            "--output",
            str(output_dir),
            "--max-side",
            "640",
        ],
    )
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    metrics_path = output_dir / "test_metrics.json"
    if not metrics_path.is_file():
        raise AssertionError("评估指标文件未生成")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    if data.get("images_evaluated") != 3 or "box_counts" not in data or "mean_iou" not in data:
        raise AssertionError(f"评估输出字段异常: {data}")
    return {
        "images_evaluated": data["images_evaluated"],
        "precision": data["precision"],
        "recall": data["recall"],
        "f1": data["f1"],
        "mean_iou": data["mean_iou"],
        "box_counts": data["box_counts"],
        "command_seconds": result["elapsed_seconds"],
    }, [str(metrics_path)]


def case_error_handling():
    missing = run_cli("detect.py", [str(ROOT / "does_not_exist.jpg")])
    if missing["return_code"] != 2:
        raise AssertionError(f"缺失图片退出码异常: {missing}")
    corrupt_path = OUTPUT_DIR / "corrupt.jpg"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"")
    corrupt = run_cli("detect.py", [str(corrupt_path)])
    if corrupt["return_code"] != 2:
        raise AssertionError(f"损坏图片退出码异常: {corrupt}")
    missing_model = run_cli(
        "detect.py",
        [str(POSITIVE_IMAGE), "--model", str(ROOT / "models" / "does_not_exist.joblib")],
    )
    if missing_model["return_code"] != 2 or "模型不存在" not in missing_model["output"]:
        raise AssertionError(f"缺失模型错误处理异常: {missing_model}")
    rbf_as_detector = run_cli("detect.py", [str(POSITIVE_IMAGE), "--model", str(RBF_MODEL)])
    if rbf_as_detector["return_code"] != 2 or "RBF" not in rbf_as_detector["output"]:
        raise AssertionError(f"RBF 误用于检测器时错误处理异常: {rbf_as_detector}")
    return {
        "missing_image": {"return_code": missing["return_code"]},
        "corrupt_image": {"return_code": corrupt["return_code"]},
        "missing_model": {"return_code": missing_model["return_code"]},
        "rbf_as_detector": {"return_code": rbf_as_detector["return_code"]},
    }, []


def case_unicode_path():
    output = OUTPUT_DIR / "中文路径" / "检测结果.jpg"
    result = run_cli("detect.py", [str(POSITIVE_IMAGE), "--output", str(output)])
    if result["return_code"] != 0:
        raise AssertionError(f"CLI 退出码 {result['return_code']}: {result['output']}")
    if not output.is_file():
        raise AssertionError("中文路径输出文件未生成")
    return {"output": str(output), "size_bytes": output.stat().st_size}, [str(output)]


def case_timing():
    info = load_cached_model(LINEAR_MODEL)
    hog = load_hog_detector(info)
    threshold = float(info["threshold"])
    names = ["image (12).jpg", "image (13).jpg", "image (106).jpg", "image (126).jpg", "image (127).jpg"]
    durations = []
    for name in names:
        image = cv2.imread(str(ROOT / "archive" / "Test" / "JPEGImages" / name))
        started = time.perf_counter()
        boxes = detect_image(image, hog, threshold, 1.05, 8, 0.45, 1000)
        durations.append(time.perf_counter() - started)
    average = float(np.mean(durations))
    return {
        "images": len(durations),
        "average_seconds": average,
        "average_fps": 1.0 / average if average else 0.0,
        "per_image_seconds": durations,
    }, []


CASES = [
    ("T01", "模型文件与格式检查", case_models),
    ("T02", "指标与匹配单元测试", case_metric_units),
    ("T03", "HOG 特征与 OpenCV 检测分数一致性", case_feature_consistency),
    ("T04", "RBF 模型单窗口预测（正样本）", lambda: prediction_case("person")),
    ("T05", "RBF 模型单窗口预测（负样本）", lambda: prediction_case("non-person")),
    ("T06", "图片检测 CLI 与结果图片生成", case_image_detection),
    ("T07", "阈值覆盖参数", case_threshold_override),
    ("T08", "空白图片与非法输入处理", case_blank_and_invalid),
    ("T09", "无行人图片处理（观察项）", case_no_person_image),
    ("T10", "视频检测 CLI 与输出视频", case_video_detection),
    ("T11", "评估模式与指标 JSON", case_evaluation_limit),
    ("T12", "异常输入与错误提示", case_error_handling),
    ("T13", "中文输出路径", case_unicode_path),
    ("T14", "单图检测耗时", case_timing),
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    artifacts = []
    for case_id, title, function in CASES:
        started = time.perf_counter()
        status = "PASS"
        details = None
        error = None
        case_artifacts = []
        try:
            details, case_artifacts = function()
        except BaseException as exception:
            status = "FAIL"
            error = f"{type(exception).__name__}: {exception}"
            details = {"traceback": traceback.format_exc()}
        records.append({
            "id": case_id,
            "name": title,
            "status": status,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "details": details,
            "error": error,
            "artifacts": case_artifacts,
        })
        artifacts.extend(case_artifacts)
        print(case_id, status, title, "error=" + error if error else "", flush=True)

    passed = sum(1 for record in records if record["status"] == "PASS")
    summary = {"total": len(records), "passed": passed, "failed": len(records) - passed}
    report = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "project_root": str(ROOT),
        },
        "models": {
            "deployed_detector": str(LINEAR_MODEL),
            "best_window_classifier": str(RBF_MODEL),
        },
        "summary": summary,
        "cases": records,
    }
    report_path = ROOT / "data" / "evaluation" / "functional_test_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 行人检测系统功能测试报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- Python：{report['environment']['python']}，OpenCV：{report['environment']['opencv']}",
        f"- 汇总：{summary['passed']} / {summary['total']} 通过" + ("" if summary["failed"] == 0 else f"，{summary['failed']} 失败"),
        f"- 部署检测模型：{LINEAR_MODEL.name}；单窗口最佳分类模型：{RBF_MODEL.name}",
        "",
        "| 编号 | 测试项 | 结果 | 耗时(s) | 关键结果 |",
        "|---|---|---|---:|---|",
    ]
    for record in records:
        detail = record["details"] or {}
        if record["status"] == "PASS":
            keys = []
            for key in ("box_count", "frames", "images_evaluated", "blank_box_count", "predicted_boxes", "average_seconds", "processing_fps", "size_bytes"):
                if key in detail:
                    value = detail[key]
                    keys.append(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}")
            if not keys:
                keys.append("检查通过")
            result_text = "；".join(keys)
        else:
            result_text = record["error"]
        lines.append(
            f"| {record['id']} | {record['name']} | {record['status']} | {record['elapsed_seconds']:.3f} | {result_text} |"
        )
    lines.extend([
        "",
        "## 证据文件",
        "",
    ])
    for artifact in sorted(set(artifacts)):
        lines.append(f"- {artifact}")
    lines.extend([
        "",
        "## 说明",
        "",
        "- T09 的无行人图片仅用于验证流程健壮性；其中的预测框数量反映检测精度局限，不是功能性失败。",
        "- 检测阈值来自模型在验证集上选定的窗口级阈值；图像/视频/评估模式使用同一部署检测器。",
        "- RBF 模型是分类最佳模型，不能转换为 OpenCV HOG 检测器；CLI 会给出明确错误提示。",
        "",
        "完整机器可读结果见 data/evaluation/functional_test_report.json。",
        "",
    ])
    md_path = REPORT_DIR / "functional_test_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print("report:", report_path)
    print("markdown:", md_path)


if __name__ == "__main__":
    main()
