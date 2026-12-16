# 行人检测课程设计

本项目使用 HOG（方向梯度直方图）特征和 SVM 完成行人与非行人（普通背景、person-like）窗口分类，并提供图片/视频滑窗检测、VOC 框级评估和系统功能测试。数据预处理会把标注框裁剪为 64x128 样本；训练、验证、测试划分相互独立。

## 最终结果一览（Test 集）

- **窗口级最佳模型**：HOG + RBF-SVM + 水平翻转增强。Precision 0.6891，Recall 0.7437，F1 0.7154，AP 0.7270。
- **部署检测模型**：HOG + 线性 SVM + 水平翻转增强。窗口级 Precision 0.5290，Recall 0.7500，F1 0.6204；可直接转换为 OpenCV HOGDescriptor 权重。
- **端到端检测（IoU@0.5）**：Precision 0.0155，Recall 0.0631，F1 0.0249，匹配框平均 IoU 0.5830，预测框 1291，标注框 317，TP 20，FP 1271，FN 297。滑窗检测精度是当前主要短板。
- **系统功能测试**：14/14 通过。

完整说明和图表见 [最终报告](reports/final_report.md) 与 [功能测试报告](reports/functional_test_report.md)。.docx 版本为 reports/final_report.docx。

## 项目结构

    archive/                    VOC 数据：Train、Val、Test 划分
    data/
      samples/                  裁剪后的 pos/neg 样本
      features/                 train/val/test.npz 以及翻转特征
      evaluation/               模型指标、对比结果、功能测试结果
      errors/                   测试集误检/漏检记录
      previews/                 样本预览图
    models/                     训练得到的 joblib 模型
    src/
      prepare_samples.py        生成正负样本
      inspect_samples.py        查看样本
      extract_hog.py            提取 HOG 特征
      texture_features.py       LBP 纹理特征（HOG+LBP）
      extract_texture.py        生成 LBP 纹理特征文件
      count_negative_groups.py  按来源统计样本
      train_svm.py              线性 SVM 基线
      train_optimized.py        person-like 加权实验
      make_flip_features.py     生成翻转特征
      train_linear_flip.py      线性 SVM + 翻转增强
      train_rbf.py              RBF SVM + 翻转增强
      train_rbf_texture.py      HOG + LBP 纹理 RBF
      compare_models.py         统一对比窗口级模型
      predict_image.py          单窗口预测
      detect.py                 图片/视频检测与 VOC 评估 CLI
      detection.py              检测、NMS、指标与图片读写
      plot_results.py           生成报告图表
      functional_tests.py       系统功能测试
      mine_hard_negatives.py    难负样本挖掘实验
    output/                     检测结果、评估结果、功能测试产物
    reports/                    最终报告、功能测试报告和图表
    requirements.txt

## 环境

建议使用 Python 3.10 或更新版本。在项目根目录运行：

    python -m pip install -r requirements.txt

本次结果在 Python 3.14.6、OpenCV 4.13.0、scikit-learn 1.9.0、NumPy 2.4.6 下得到。OpenCV 4.13 的 detectMultiScale 参数名与旧版不同，detection.py 已改用位置参数兼容新旧版本。

## 运行流程

所有命令均从项目根目录执行。

### 1. 生成样本

    python src/prepare_samples.py

### 2. 提取 HOG 特征

    python src/extract_hog.py

特征文件为 data/features/train.npz、val.npz、test.npz，特征维数 3780，图像统一为 64x128 灰度图。

### 3. 生成水平翻转特征（新模型需要）

    python src/make_flip_features.py

生成 data/features/train_flipped.npz、val_flipped.npz、test_flipped.npz。训练脚本要求 train_flipped.npz 存在。

### 4. 训练基线线性模型（可选）

    python src/train_svm.py

模型保存到 models/pedestrian_svm_baseline.joblib，误检/漏检文件写入 data/errors/。

### 5. 训练部署检测模型

    python src/train_linear_flip.py

模型保存到 models/pedestrian_svm_linear_flip.joblib。该模型是 detect.py 的默认检测模型，可直接转换为 OpenCV HOG 权重。

### 6. 训练最佳窗口分类模型

    python src/train_rbf.py

模型保存到 models/pedestrian_svm_rbf.joblib，报告写入 data/evaluation/rbf_metrics.json。该模型约 85 MB，含 6111 个支持向量。

### 7. 生成模型对比和图表

    python src/compare_models.py
    python src/plot_results.py

对比结果写入 data/evaluation/model_comparison.json，图表写入 reports/figures/。

### 8. 单窗口预测

    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg"
    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg" --threshold -0.4

predict_image.py 默认加载 HOG-RBF 模型。--threshold 用于覆盖模型保存的阈值；调低阈值可提高 person 召回率、降低 Precision。加 --model models/pedestrian_svm_rbf_texture.joblib 会使用 HOG+LBP 纹理模型（见“纹理特征结果”）。

### 9. 图片和视频检测

    python src/detect.py "archive/Test/JPEGImages/image (13).jpg" --output output/detection.jpg
    python src/detect.py "archive/Test/JPEGImages/image (13).jpg" --output output/detection_high_recall.jpg --threshold -0.2
    python src/detect.py "path/to/video.avi" --output output/detection.avi

detect.py 默认模型为 pedestrian_svm_linear_flip.joblib，支持 --threshold、--nms、--max-side（默认 1000，0 表示不缩放）。当前尚未实现摄像头实时检测。

### 10. VOC 框级评估

    python src/detect.py --evaluate --split Test --model models/pedestrian_svm_linear_flip.joblib --max-side 1000 --output output/eval_test_linear_flip
    python src/detect.py --evaluate --split Test --limit 20 --output output/eval_quick

评估结果写入 output/<配置>/test_metrics.json，包含 Precision、Recall、F1、平均 IoU、预测框数、标注框数和 TP/FP/FN。--limit 只评估前 N 张图，适合快速检查。

### 11. 系统功能测试

    python src/functional_tests.py

脚本会运行模型检查、指标单元测试、单窗口预测、图片检测、视频检测、评估模式、异常输入、中文路径和耗时测试，输出：

- data/evaluation/functional_test_report.json
- reports/functional_test_report.md

### 12. 难负样本挖掘（实验）

    python src/mine_hard_negatives.py --model models/pedestrian_svm_optimized.joblib --threshold 0.3 --max-per-image 3

该脚本是队友建议的难负样本方案的实验实现。实验发现验证集提升、测试集未提升，因此未进入最终训练流程。

## 纹理特征结果（HOG + LBP）

在 HOG 3780 维的基础上再拼接 LBP 纹理 1888 维：8 邻域 uniform LBP（59 bins）、4x8 个 16x16 块的直方图、sqrt 归一化。然后送入 RBF SVM。新增：

- src/texture_features.py：LBP 纹理特征提取；
- src/extract_texture.py：生成 train/val/test_texture.npz；
- src/train_rbf_texture.py：训练并评估 HOG+LBP 的 RBF 模型。

运行：

    python src/extract_texture.py
    python src/train_rbf_texture.py
    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg" --model models/pedestrian_svm_rbf_texture.joblib

纹理模型（无翻转增强）的窗口级结果：

| 模型 | Val F1 | Test Precision | Test Recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|
| HOG RBF + 翻转（原最佳） | 0.7531 | 0.6891 | 0.7437 | 0.7154 | 0.7270 |
| HOG + LBP 纹理 RBF | 0.7449 | 0.6530 | 0.7563 | 0.7009 | 0.7324 |

纹理使无翻转 RBF 的验证集 F1 从 0.7121 提升到 0.7449，但测试 F1 0.7009 仍略低于 HOG+翻转最佳模型。训练一次约 3.5 分钟（CPU），HOG+LBP+翻转的 8144 样本训练超过 10 分钟未完成。纹理模型只用于窗口级 SVM 决策；端到端滑窗检测仍使用线性 HOG 模型，检测指标没有改善。

## 当前样本统计

| 划分 | 行人正样本 | person-like 负样本 | 普通背景负样本 | 负样本总数 |
|---|---:|---:|---:|---:|
| Train | 1,095 | 935 | 2,042 | 2,977 |
| Val | 201 | 123 | 383 | 506 |
| Test | 316 | 238 | 612 | 850 |

两种负样本在训练时合并为同一个负类，保留来源是为了分别统计误检率。

## 模型评估口径

**窗口级**：将 64x128 窗口送入分类器，按验证集 F1 选择阈值，测试集只做最终报告。截图中队友讨论的正负样本划分、惩罚参数、核函数都属于这一类。

**端到端检测**：整图多尺度滑窗 + 分组 + NMS，检测框与标注框按 IoU≥0.5 做一对一贪心匹配，报告 Precision、Recall、F1、平均 IoU 和框数。

窗口级指标不能代替检测指标；当前系统的主要问题正是从“窗口分类”到“整图定位”的跨度。详见最终报告第 3 节。

## 模型格式

模型都是 joblib 序列化的 Python 字典（.joblib），内部包含 sklearn 模型对象、threshold、feature_dim、C 等字段。纹理模型另有 feature_type="hog_lbp"、texture_dim=1888；predict_image.py 会按该字段自动拼接特征。

- 线性模型（LinearSVC）可转换为 OpenCV 权重：

        detector = np.append(model.coef_.reshape(-1), model.intercept_[0]).astype(np.float32)
        hog.setSVMDetector(detector)

- RBF 模型（SVC）包含支持向量，不能直接转换为 OpenCV HOGDescriptor 的线性 SVM 检测器；它用于单窗口预测和窗口级评估。把 RBF 模型传给 detect.py 会得到明确的错误提示。

models/*.joblib 已被 .gitignore 忽略；需要时用上述脚本重新训练。RBF 模型也可导出为 .npz 或 ONNX 以便脱离 scikit-learn 部署，但目前未提供导出脚本。

## 注意事项

- 保持 train、val、test 划分独立，不要用测试集选择参数或阈值。
- RBF 和线性翻转模型都需要 data/features/train_flipped.npz；如果重新生成样本或特征，要重新运行 make_flip_features.py。HOG+LBP 纹理模型需要先运行 python src/extract_texture.py 生成纹理特征。
- 训练脚本中的阈值均由验证集选择。测试集上的阈值敏感性表格只用于展示，不参与模型选择。
- 检测器的阈值来自窗口级验证，因而端到端检测 Precision 很低；若要提高检测指标，应使用整图验证集做检测专用阈值或重训，不能只看窗口级 F1。
- Windows 中文路径下的图片读写已通过 imencode/imdecode 封装；视频路径的中文兼容性尚未专门测试。
- 当前工作副本没有 .git 元数据，无法创建实际 Git 分支；在团队仓库中建议新建例如 feat/hog-rbf 分支后再合并。

## 主要产出文件

- reports/final_report.md、reports/final_report.docx
- reports/functional_test_report.md
- reports/figures/pr_curves_test.png
- reports/figures/model_comparison_test.png
- reports/figures/detection_metrics_test.png
- data/evaluation/model_comparison.json
- data/evaluation/rbf_metrics.json
- data/evaluation/linear_flip_metrics.json
- data/evaluation/functional_test_report.json
- data/evaluation/rbf_texture_metrics.json
- data/evaluation/rbf_texture_test_scores.npz
- reports/texture_addendum.md
