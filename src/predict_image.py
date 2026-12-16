import argparse
from pathlib import Path

import joblib

from extract_hog import extract_feature


def main():
    parser = argparse.ArgumentParser(
        description="使用训练好的 SVM 对单张 64 x 128 行人窗口分类。"
    )
    parser.add_argument("image", type=Path, help="待分类图片路径")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/pedestrian_svm_rbf.joblib"),
        help="训练好的模型文件路径（默认为 RBF 最佳模型）",
    )
    parser.add_argument("--threshold", type=float, default=None,
                        help="覆盖模型保存的阈值；调低阈值可提高 person 召回率")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"图片不存在: {args.image}")

    if not args.model.is_file():
        parser.error(f"模型不存在，请先运行 python src/train_svm.py: {args.model}")

    model_info = joblib.load(args.model)
    feature = extract_feature(args.image).reshape(1, -1)

    if feature.shape[1] != model_info["feature_dim"]:
        parser.error(
            f"特征维度不匹配: 图片为 {feature.shape[1]}，"
            f"模型需要 {model_info['feature_dim']}"
        )

    score = float(model_info["model"].decision_function(feature)[0])
    threshold = float(args.threshold) if args.threshold is not None else float(model_info["threshold"])
    prediction = "person" if score >= threshold else "non-person"

    print(f"Image: {args.image}")
    print(f"Prediction: {prediction}")
    print(f"Decision score: {score:.6f}")
    print(f"Threshold: {threshold:.6f}")


if __name__ == "__main__":
    main()
