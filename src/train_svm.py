
import numpy as np
import joblib

from pathlib import Path

from sklearn.svm import LinearSVC

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)


# ==================================================
# 1. 路径与训练参数
# ==================================================

FEATURE_ROOT = Path("data/features")
MODEL_ROOT = Path("models")
ERROR_ROOT = Path("data/errors")

MODEL_ROOT.mkdir(parents=True, exist_ok=True)
ERROR_ROOT.mkdir(parents=True, exist_ok=True)

# SVM 惩罚参数搜索范围
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]

# HOG 特征维度
FEATURE_DIM = 3780

# SVM 最大迭代次数
MAX_ITER = 30000

RANDOM_STATE = 42


# ==================================================
# 2. 识别样本来源
# ==================================================

def identify_group(path):
    """
    根据裁剪样本的文件名识别样本来源。

    person       -> 正样本
    personlike   -> 类人负样本
    background   -> 背景负样本
    """

    filename = (
        str(path)
        .replace("\\", "/")
        .split("/")[-1]
        .lower()
    )

    if "_personlike_" in filename:
        return "person-like"

    elif "_background_" in filename:
        return "background"

    elif "_person_" in filename:
        return "person"

    else:
        return "unknown"


# ==================================================
# 3. 加载 HOG 特征数据
# ==================================================

def load_features(split):

    file_path = FEATURE_ROOT / f"{split}.npz"

    if not file_path.exists():
        raise FileNotFoundError(
            f"找不到特征文件: {file_path}"
        )

    data = np.load(
        file_path,
        allow_pickle=False
    )

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int32)
    paths = data["paths"]

    # 检查特征维度
    if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"{split} 特征维度错误: {X.shape}"
        )

    # 检查数据长度
    if len(X) != len(y) or len(y) != len(paths):
        raise ValueError(
            f"{split} 中 X、y、paths 长度不一致"
        )

    # 检查标签
    if not np.all(np.isin(y, [-1, 1])):
        raise ValueError(
            f"{split} 存在非法标签"
        )

    # 检查是否包含正负样本
    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{split} 必须同时包含正负样本"
        )

    # 检查特征是否存在异常值
    if not np.isfinite(X).all():
        raise ValueError(
            f"{split} 特征中存在 NaN 或 Inf"
        )

    # 识别样本来源
    groups = np.asarray(
        [identify_group(p) for p in paths]
    )

    if np.any(groups == "unknown"):
        unknown_paths = paths[groups == "unknown"]

        raise ValueError(
            f"{split} 存在无法识别的样本来源:\n"
            f"{unknown_paths[:5]}"
        )

    # 检查来源与标签是否匹配
    expected_labels = np.where(
        groups == "person",
        1,
        -1
    )

    if not np.array_equal(y, expected_labels):
        raise ValueError(
            f"{split} 样本来源与标签不匹配"
        )

    # 输出数据统计
    print(f"\n========== {split.upper()} ==========")

    print("特征矩阵:", X.shape)

    print("正样本 person:", np.sum(groups == "person"))

    print(
        "负样本 person-like:",
        np.sum(groups == "person-like")
    )

    print(
        "负样本 background:",
        np.sum(groups == "background")
    )

    print("负样本总数:", np.sum(y == -1))

    return X, y, paths, groups


# ==================================================
# 4. 寻找最佳分类阈值
# ==================================================

def find_best_threshold(y_true, scores):
    """
    使用验证集 Precision-Recall 曲线寻找 F1 最大的阈值。

    SVM 默认阈值为 0。
    这里根据验证集选择更合适的阈值。
    """

    precision, recall, thresholds = precision_recall_curve(
        y_true == 1,
        scores
    )

    # thresholds 比 precision 和 recall 少一个元素
    precision = precision[:-1]
    recall = recall[:-1]

    if len(thresholds) == 0:
        raise ValueError("无法计算分类阈值")

    f1_values = (
        2 * precision * recall /
        (precision + recall + 1e-12)
    )

    best_index = np.argmax(f1_values)

    best_threshold = float(
        thresholds[best_index]
    )

    best_f1 = float(
        f1_values[best_index]
    )

    return best_threshold, best_f1


# ==================================================
# 5. 负样本分组评估
# ==================================================

def evaluate_negative_groups(
    y_true,
    predictions,
    groups
):
    """
    分别统计 person-like 和 background 的误检率。

    FPR = 被误判为正样本的负样本数量 / 负样本总数量
    """

    print("\n========== 负样本分组评估 ==========")

    for group_name in ["person-like", "background"]:

        mask = (
            (y_true == -1) &
            (groups == group_name)
        )

        total = np.sum(mask)

        if total == 0:
            print(f"\n{group_name}: 没有样本")
            continue

        false_positive = np.sum(
            predictions[mask] == 1
        )

        correct_negative = total - false_positive

        fpr = false_positive / total

        print(f"\n[{group_name}]")

        print("样本数量:", total)

        print("正确排除:", correct_negative)

        print("误检数量:", false_positive)

        print(
            f"误检率 FPR: {fpr:.4f} ({fpr:.2%})"
        )


# ==================================================
# 6. 完整模型评估
# ==================================================

def evaluate_model(
    name,
    y_true,
    scores,
    threshold,
    groups
):

    # 根据阈值生成预测标签
    predictions = np.where(
        scores >= threshold,
        1,
        -1
    )

    # 计算指标
    precision = precision_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        pos_label=1,
        zero_division=0
    )

    ap = average_precision_score(
        y_true == 1,
        scores
    )

    # 混淆矩阵
    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[-1, 1]
    )

    print(f"\n========== {name} ==========")

    print(f"Threshold: {threshold:.6f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall:    {recall:.4f}")

    print(f"F1-score:  {f1:.4f}")

    print(f"Average Precision: {ap:.4f}")

    print("\n混淆矩阵:")
    print("行 = 真实标签，列 = 预测标签")

    print("              Pred Negative  Pred Positive")

    print(
        f"Actual Negative    {cm[0, 0]:5d}"
        f"            {cm[0, 1]:5d}"
    )

    print(
        f"Actual Positive    {cm[1, 0]:5d}"
        f"            {cm[1, 1]:5d}"
    )

    print("\n详细分类报告:")

    print(
        classification_report(
            y_true,
            predictions,
            labels=[-1, 1],
            target_names=[
                "Non-pedestrian",
                "Pedestrian"
            ],
            zero_division=0
        )
    )

    # 分别评估两种负样本
    evaluate_negative_groups(
        y_true,
        predictions,
        groups
    )

    return predictions


# ==================================================
# 7. 保存误检和漏检样本
# ==================================================

def save_errors(
    y_true,
    predictions,
    scores,
    paths
):

    false_positive = np.where(
        (y_true == -1) &
        (predictions == 1)
    )[0]

    false_negative = np.where(
        (y_true == 1) &
        (predictions == -1)
    )[0]

    fp_path = ERROR_ROOT / "test_false_positive.txt"
    fn_path = ERROR_ROOT / "test_false_negative.txt"

    # 保存误检
    with open(
        fp_path,
        "w",
        encoding="utf-8"
    ) as f:

        for index in false_positive:

            f.write(
                f"{paths[index]}\t"
                f"score={scores[index]:.6f}\n"
            )

    # 保存漏检
    with open(
        fn_path,
        "w",
        encoding="utf-8"
    ) as f:

        for index in false_negative:

            f.write(
                f"{paths[index]}\t"
                f"score={scores[index]:.6f}\n"
            )

    print("\n========== 错误样本统计 ==========")

    print("误检数量 FP:", len(false_positive))

    print("漏检数量 FN:", len(false_negative))

    print("误检文件:", fp_path)

    print("漏检文件:", fn_path)


# ==================================================
# 8. 主训练程序
# ==================================================

def main():

    # ----------------------------------------------
    # A. 加载三个数据集
    # ----------------------------------------------

    X_train, y_train, train_paths, train_groups = \
        load_features("train")

    X_val, y_val, val_paths, val_groups = \
        load_features("val")

    X_test, y_test, test_paths, test_groups = \
        load_features("test")

    # ----------------------------------------------
    # B. 搜索最佳 C
    # ----------------------------------------------

    print("\n========== 开始 SVM 参数搜索 ==========")

    best_model = None
    best_C = None
    best_threshold = None
    best_score = -1

    experiment_results = []

    for C in C_VALUES:

        print("\n" + "=" * 50)

        print(f"正在训练 LinearSVC, C = {C}")

        # 标准基准模型：
        # 仅平衡正负两个类别，不区分负样本来源
        model = LinearSVC(
            C=C,
            class_weight="balanced",
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE
        )

        # 只使用训练集训练
        model.fit(
            X_train,
            y_train
        )

        # 使用验证集计算决策分数
        val_scores = model.decision_function(
            X_val
        )

        # 使用验证集寻找最佳阈值
        threshold, val_f1 = find_best_threshold(
            y_val,
            val_scores
        )

        print(f"C: {C}")

        print(f"Validation F1: {val_f1:.4f}")

        print(f"Best Threshold: {threshold:.6f}")

        experiment_results.append({
            "C": C,
            "threshold": threshold,
            "val_f1": val_f1
        })

        # 按照验证集 F1 选择最佳模型
        if val_f1 > best_score:

            best_score = val_f1

            best_model = model

            best_C = C

            best_threshold = threshold

    # ----------------------------------------------
    # C. 输出最佳模型
    # ----------------------------------------------

    print("\n========== 最佳模型 ==========")

    print("Best C:", best_C)

    print("Best Validation F1:", best_score)

    print("Best Threshold:", best_threshold)

    print("\n参数搜索结果:")

    for result in experiment_results:

        print(
            f"C={result['C']:<8} "
            f"F1={result['val_f1']:.4f} "
            f"Threshold={result['threshold']:.6f}"
        )

    # ----------------------------------------------
    # D. 验证集详细评估
    # ----------------------------------------------

    val_scores = best_model.decision_function(
        X_val
    )

    evaluate_model(
        name="VALIDATION",
        y_true=y_val,
        scores=val_scores,
        threshold=best_threshold,
        groups=val_groups
    )

    # ----------------------------------------------
    # E. 最终测试
    # ----------------------------------------------

    print("\n========== 开始最终测试 ==========")

    # 测试集不参与 C 和 Threshold 的选择
    test_scores = best_model.decision_function(
        X_test
    )

    test_predictions = evaluate_model(
        name="FINAL TEST",
        y_true=y_test,
        scores=test_scores,
        threshold=best_threshold,
        groups=test_groups
    )

    # ----------------------------------------------
    # F. 保存错误预测样本
    # ----------------------------------------------

    save_errors(
        y_true=y_test,
        predictions=test_predictions,
        scores=test_scores,
        paths=test_paths
    )

    # ----------------------------------------------
    # G. 保存模型
    # ----------------------------------------------

    model_info = {
        "model": best_model,
        "threshold": best_threshold,
        "C": best_C,
        "feature_dim": FEATURE_DIM,
        "window_size": (64, 128),
        "class_weight": "balanced",
        "experiment": "baseline"
    }

    save_path = MODEL_ROOT / "pedestrian_svm_baseline.joblib"

    joblib.dump(
        model_info,
        save_path
    )

    print("\n========== 训练完成 ==========")

    print("最佳 C:", best_C)

    print("最佳 Threshold:", best_threshold)

    print("模型保存位置:", save_path.resolve())


# ==================================================
# 9. 程序入口
# ==================================================

if __name__ == "__main__":
    main()
