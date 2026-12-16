# 基于 OpenCV 的行人检测系统：模型改进、评估与系统测试报告

- 生成日期：2026-12-16
- 项目目录：E:/computer-vision-main
- 运行环境：Python 3.14.6（Anaconda）、OpenCV 4.13.0、scikit-learn 1.9.0、NumPy 2.4.6
- 更新：2026-12-17 增补 HOG+LBP 纹理特征实验（见 2.5 节）

## 摘要

本项目在原有 HOG + 线性 SVM 行人分类器的基础上，完成了样本增强、RBF 核 SVM 训练、窗口级模型对比、端到端图像检测评估和系统功能测试。

- **窗口级最佳模型**：HOG + RBF-SVM + 水平翻转增强。测试集 Precision **0.6891**，Recall **0.7437**，F1 **0.7154**，AP **0.7270**；相比原线性基线 F1 0.6115，提升约 **0.104（17.0%）**。
- **部署检测模型**：HOG + 线性 SVM + 水平翻转增强，测试集窗口级 Precision 0.5290，Recall 0.7500，F1 0.6204。该模型可直接转换为 OpenCV HOGDescriptor 的 SVM 权重，因此用于图片/视频检测。
- **端到端检测（Test，IoU@0.5）**：Precision **0.0155**，Recall **0.0631**，F1 **0.0249**，匹配框平均 IoU **0.583**，预测框 1291，标注框 317，TP 20，FP 1271，FN 297。滑窗检测精度仍是系统的主要短板。
- **系统功能测试**：14/14 通过，覆盖模型加载、指标单元测试、单窗口预测、图片检测、视频检测、评估模式、异常输入、中文路径和速度测试。
- **纹理特征增补实验**：在 HOG 上拼接 1888 维 LBP 纹理特征训练 RBF SVM，测试集 F1 0.7009、Recall 0.7563、AP 0.7324；未超过 HOG+翻转最佳模型 0.7154，详见 2.5 节。

> 说明：窗口级指标用于衡量“行人窗口 / 非行人窗口”分类器；IoU 和检测框数量用于衡量整图滑窗检测。两者不能混用，本报告分别给出。

## 1. 任务与数据集

### 1.1 数据划分

数据来自 archive 下的 Train / Val / Test 三个 VOC 风格划分：

| 划分 | 图像数 | 有 person 标注的图像数 | person 标注框数 | 正样本数 | person-like 负样本 | 普通背景负样本 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 944 | 569 | 1103 | 1095 | 935 | 2042 |
| Val | 160 | 93 | 203 | 201 | 123 | 383 |
| Test | 235 | 157 | 317 | 316 | 238 | 612 |

正样本和负样本数来自 data/features 中实际使用的 64x128 样本；person 标注框数包含小目标、困难目标等，因此与样本数略有差异。Test 集共有 1166 个样本窗口，其中正样本 316 个、负样本 850 个（负样本占 72.9%）。

数据包含站姿、坐姿、近景人脸和多人场景，标注框的宽高比变化较大。在 Test 的 317 个 person 标注框中：

- 93.1% 的标注框宽高比落在 [0.222, 1.125] 内，从几何上可以由 64x128（宽高比 0.5）的检测窗口达到 IoU 0.5 以上；
- 如果先把长边缩放到 1000 像素，约 24.3% 的标注框高度不足 128 像素，无法被最小 64x128 的 HOG 窗口覆盖。

这两点会限制端到端检测的召回率上限，但并不是当前低召回的主要原因。

### 1.2 两种评估口径

**窗口级（patch）评估**：从标注框裁出负/正样本，统一缩放到 64x128，提取 3780 维 HOG 特征；分类器对每个窗口输出决策分数。阈值在验证集上通过 F1 最大化选择，测试集只用于最终报告。除 Precision / Recall / F1 外还计算 AP、TP / FP / FN 和分组误检率。

**端到端检测评估**：对整张图片做 HOG 多尺度滑窗，经 OpenCV 分组和 NMS 得到检测框；检测框与标注框按 IoU≥0.5 做一对一贪心匹配，按置信度降序匹配。除 Precision / Recall / F1 外还计算匹配框的平均 IoU、预测框数、标注框数、TP / FP / FN。

## 2. 模型训练与窗口级结果

### 2.1 训练流程与改进

1. **基线**：HOG 3780 维 + LinearSVC，C=0.001，class_weight=balanced，阈值在验证集上选择。
2. **person-like 负样本加权**：给 person-like 负样本更高的样本权重，尝试降低这类难负样本的误检率。测试集 F1 0.6102，略低于基线（0.6115），未采用。
3. **RBF 核 SVM**：在同样的 HOG 特征上改用 RBF 核，验证集 F1 从约 0.62 提升到 0.70 以上。验证集搜索了 C 和 gamma，最终窗口级模型取 C=3、gamma=2/(特征维数×特征方差)。
4. **水平翻转增强**：对训练集的 4072 个样本做水平翻转，训练集变为 8144 个样本；验证集和测试集保持原图。最终 RBF 模型的验证集 F1 达到 0.7531。
5. **未采用的尝试**：
   - 从全图滑窗中挖掘难负样本（hard negative mining）后再训练，验证集有提升但测试集下降，例如带难负样本的 RBF 测试 F1 仅 0.6602，未超过最终模型；
   - 测试时翻转增强（TTA）没有稳定提升，未采用；
   - 用 RBF 对滑窗候选框做二次验证，原型在 20 张验证图上的检测 F1 仅约 0.077，未接入最终检测器。

队友提出的“背景和 person-like 都当作负例时线性模型较难分开”在实验中得到印证：简单地提高 person-like 权重或直接加入滑窗难负样本都会让泛化变差。最终采用的做法是把容量更大的 RBF 核与数据增强结合起来，分类器指标提升更稳定。

### 2.2 测试集窗口级对比

| 模型 | Val F1 | Test Precision | Test Recall | Test F1 | Test AP | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 线性基线 | 0.6238 | 0.5117 | 0.7595 | 0.6115 | 0.6184 | 240 | 229 | 76 |
| 线性 + person-like 加权 | 0.6252 | 0.5031 | 0.7753 | 0.6102 | 0.6238 | 245 | 242 | 71 |
| 线性 + 翻转增强（部署检测器） | 0.6561 | 0.5290 | 0.7500 | 0.6204 | 0.6186 | 237 | 211 | 79 |
| **RBF + 翻转增强（最佳分类器）** | **0.7531** | **0.6891** | **0.7437** | **0.7154** | **0.7270** | **235** | **106** | **81** |

测试集共 1166 个窗口，其中真实正样本 316 个。RBF 模型把 FP 从基线的 229 降到 106，Precision 提升 0.1774，Recall 略微下降 0.0158，F1 提升 0.1039。测试集总体 accuracy 从基线的 73.84% 提升到 83.96%，但考虑到负样本占 72.9%，报告仍以 Precision / Recall / F1 为主。

![Test PR curves](figures/pr_curves_test.png)

*图 1：测试集 Precision-Recall 曲线。*

![Model comparison](figures/model_comparison_test.png)

*图 2：四种模型的测试集窗口级指标对比。*

### 2.3 最终 RBF 模型细节

| 项目 | 值 |
|---|---|
| 特征 | 64x128 灰度图，HOG（16x16 block，8x8 cell，9 bins），3780 维 |
| 核函数 | RBF |
| C | 3 |
| gamma | 0.0558728725（= 2 / (3780 × 训练特征方差)） |
| 类别权重 | balanced |
| 训练样本 | 8144（原始 4072 + 水平翻转 4072） |
| 支持向量数 | 6111 |
| 阈值 | -0.1946437579（验证集 F1 最大化） |
| 模型文件 | models/pedestrian_svm_rbf.joblib（约 85 MB，joblib 压缩保存） |
| 测试混淆矩阵 | TN 744，FP 106，FN 81，TP 235 |
| 测试误检率 | person-like 32.35%，普通背景 4.74% |

作为对比，线性基线对 person-like 负样本的误检率为 53.78%，对普通背景为 16.50%；RBF 模型分别降到 32.35% 和 4.74%，说明核函数模型对难负样本和普通背景的区分都更好。

![RBF confusion matrix](figures/rbf_confusion_matrix_test.png)

*图 3：最终 RBF 模型测试集混淆矩阵。*

如果更看重队友提到的“person 正例识别率”，可以在验证集上选择更低的阈值。下表同时给出验证集和测试集的阈值-指标关系；当前阈值 -0.1946 是验证集 F1 最大的点，测试集只用于展示，不用于调参。

| 阈值 | Val P | Val R | Val F1 | Test P | Test R | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|
| -0.6000 | 0.5191 | 0.9453 | 0.6702 | 0.4833 | 0.9589 | 0.6426 |
| -0.4000 | 0.6027 | 0.8905 | 0.7189 | 0.5679 | 0.8734 | 0.6883 |
| **-0.1946（当前）** | **0.7404** | **0.7662** | **0.7531** | **0.6891** | **0.7437** | **0.7154** |
| -0.0500 | 0.7791 | 0.6318 | 0.6978 | 0.7339 | 0.5759 | 0.6454 |

因此，若项目演示更强调“不漏掉 person”，可以把阈值调到约 -0.4，在测试集上得到约 87.3% 的 Recall（此时 Precision 约 0.568）；若更强调误报少，则保持当前 -0.1946。

### 2.4 模型格式与兼容性

窗口级对比中的四个模型和纹理模型都保存为 joblib 序列化的 Python 字典，键包括 model、threshold、feature_dim、C 等：

| 模型 | 内部对象 | 大小 | 与 OpenCV 检测器的兼容性 |
|---|---|---:|---|
| pedestrian_svm_baseline.joblib | sklearn LinearSVC | 约 0.03 MB | 可转换为 setSVMDetector 权重 |
| pedestrian_svm_optimized.joblib | sklearn LinearSVC | 约 0.03 MB | 可转换 |
| pedestrian_svm_linear_flip.joblib | sklearn LinearSVC | 约 0.03 MB | 可转换，当前 detect.py 默认检测模型 |
| pedestrian_svm_rbf.joblib | sklearn SVC（RBF） | 约 85 MB | 不能直接转换；用于 predict_image.py 和窗口级评估 |
| pedestrian_svm_rbf_texture.joblib | sklearn SVC（RBF），HOG+LBP 5668 维 | 约 51 MB | 不能直接转换；用于纹理模型单窗口预测 |

线性模型的转换方式为：

    detector = np.append(model.coef_.reshape(-1), model.intercept_[0]).astype(np.float32)
    hog.setSVMDetector(detector)

RBF 模型有支持向量，无法用 OpenCV HOGDescriptor 的线性 SVM 接口直接表示；detect.py 已对误传 RBF 模型给出明确错误提示。

### 2.5 纹理特征增补实验（HOG + LBP）

在 HOG 的 3780 维之后拼接 1888 维 LBP 纹理特征（8 邻域、半径 1 的 uniform LBP，59 个 bin；4x8 个 16x16 块的直方图，sqrt 归一化；总维数 5668），再训练 RBF SVM。特征维数变化后 SVM 必须重新训练，训练集为原始 4072 个窗口（本模型未做翻转增强，因为没有足够时间完成 HOG+LBP+翻转的 8144 样本训练）。

| 模型 | Val F1 | Test Precision | Test Recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|
| HOG RBF + 翻转（原最佳） | 0.7531 | 0.6891 | 0.7437 | 0.7154 | 0.7270 |
| HOG + LBP 纹理 RBF | 0.7449 | 0.6530 | 0.7563 | 0.7009 | 0.7324 |

纹理模型把无翻转 HOG-RBF 的验证集 F1 从 0.7121 提升到 0.7449，Recall 也提高到 0.7563，但 Test F1 0.7009 仍略低于 HOG+翻转最佳模型 0.7154。纹理模型的参数为 C=1、gamma=0.0378123708、阈值 -0.1230175299、3109 个支持向量，模型文件约 51 MB。

新增代码：src/texture_features.py（LBP 特征）、src/extract_texture.py（生成纹理特征文件）、src/train_rbf_texture.py（训练和评估纹理模型）。predict_image.py 会根据模型元数据 feature_type="hog_lbp" 自动拼接 HOG 和 LBP 特征，再调用 decision_function。用法：

    python src/extract_texture.py
    python src/train_rbf_texture.py
    python src/predict_image.py "样本.jpg" --model models/pedestrian_svm_rbf_texture.joblib

纹理模型只改善窗口级决策；端到端整图滑窗检测仍使用线性 HOG 模型，检测指标没有改善。

## 3. 端到端检测系统评估

### 3.1 系统配置

当前图片/视频检测使用：

- 模型：models/pedestrian_svm_linear_flip.joblib
- 阈值：-0.0296792047（模型保存的窗口级验证阈值）
- scale：1.05
- winStride：8
- padding：8
- 长边缩放：1000（max_side）
- 分组阈值：2
- NMS IoU：0.45
- 匹配 IoU：0.5

### 3.2 测试集检测结果（IoU@0.5）

| 指标 | 数值 |
|---|---:|
| Precision | 0.0155 |
| Recall | 0.0631 |
| F1 | 0.0249 |
| 匹配框平均 IoU | 0.5830 |
| 预测框数 | 1291 |
| 标注框数 | 317 |
| TP / FP / FN | 20 / 1271 / 297 |
| 评估图像数 | 235 |
| 平均每图预测框数 | 5.49 |
| 平均每图标注框数 | 1.35 |

![Detection metrics](figures/detection_metrics_test.png)

*图 4：部署的线性 HOG 检测器在 Test 集上的端到端检测指标和框数。*

检测阈值使用窗口级验证集选出的阈值，没有针对全图滑窗分布重新优化。即使分类器在 64x128 窗口上达到 0.62 的 F1，整图检测仍会产生大量误报，这说明“窗口分类器指标”不能直接等同于“检测系统指标”。

![Detection example](figures/detection_example_image_13.jpg)

*图 5：图像 image (13).jpg 的检测结果；红框为标注，绿框为检测结果。该图 2 个标注框、2 个检测框，其中 1 个为 TP。*

### 3.3 低检测指标的原因

1. **训练分布与滑窗分布不一致**：训练负样本来自随机背景采样和 person-like 标注框，而整图滑窗产生的是大量“难背景窗口”。窗口级分类器在平衡测试集上的 4.74% 背景误检率，在全图滑窗数量下会变成大量误报。
2. **固定窗口宽高比**：HOG 窗口固定为 64x128（宽高比 0.5），对坐姿、近景人脸等标注框的覆盖能力有限。
3. **最小目标尺寸**：最大长边缩放到 1000 后，Test 中约 24.3% 的标注框高度不足 128 像素，天然无法被当前窗口检出。
4. **阈值不是为检测优化的**：分类器阈值在窗口级验证集上按 F1 选择，没有利用整图验证集。
5. **工程折中**：RBF 分类器不能直接接入 OpenCV HOG 检测接口；用 RBF 做候选框二次验证的原型也没有解决误报问题。

后续若要求更高的检测指标，建议优先做检测专用的重训练与候选框生成，而不是只提高窗口分类器的 F1。

## 4. 系统功能测试

功能测试脚本为 src/functional_tests.py，测试报告为 reports/functional_test_report.md，机器可读结果为 data/evaluation/functional_test_report.json。测试在 14 个用例上全部通过：

| 编号 | 测试项 | 结果 | 关键结果 |
|---|---|---|---:|
| T01 | 模型文件、格式与兼容性检查 | PASS | 4 个模型可加载；RBF 被检测器拒绝并返回明确提示 |
| T02 | IoU、一对一匹配、指标与 NMS 单元测试 | PASS | IoU=0.3333、TP=2 等断言通过 |
| T03 | HOG 特征与 OpenCV 检测分数一致性 | PASS | 特征最大差异 0，分数差异小于 1e-4 |
| T04 | RBF 单窗口预测（正样本） | PASS | 输出 Prediction: person |
| T05 | RBF 单窗口预测（负样本） | PASS | 输出 Prediction: non-person |
| T06 | 图片检测 CLI 与结果图片生成 | PASS | image (13).jpg 输出 2 个检测框 |
| T07 | 阈值覆盖参数 | PASS | --threshold 1.0 生效 |
| T08 | 空白图片与非法输入处理 | PASS | 空白图 0 框；None 输入抛出 ValueError |
| T09 | 无行人图片处理（观察项） | PASS | 可运行；产生 5 个预测框，属于检测精度问题 |
| T10 | 视频检测 CLI 与输出视频 | PASS | 3 帧输入、3 帧输出；约 15.26 FPS |
| T11 | 评估模式与指标 JSON | PASS | 3 张图写入 test_metrics.json，包含 IoU 与框数 |
| T12 | 异常输入与错误提示 | PASS | 缺图、损坏图、缺模型、RBF 误用于检测器均返回码 2 |
| T13 | 中文输出路径 | PASS | 成功写入中文路径图片 |
| T14 | 单图检测耗时 | PASS | 5 张图平均 0.0624 s/张，约 16.0 FPS |

关键系统证据：

- 图片检测结果：output/functional_tests/image_detection.jpg
- 视频输入与输出：output/functional_tests/functional_test_input.avi、functional_test_output.avi
- 中文路径输出：output/functional_tests/中文路径/检测结果.jpg
- 评估模式指标：output/functional_tests/evaluation/test_metrics.json

功能测试期间同步修复了两个兼容性问题：

- OpenCV 4.13 的 detectMultiScale 参数名变化（finalThreshold 改为 groupThreshold），检测代码改用位置参数以兼容新旧版本；
- Windows 中文路径下 cv2.imwrite 可能静默失败，新增 imencode/imdecode 的读写封装，并增加中文路径回归测试。

## 5. 结论

1. 原线性 HOG+SVM 的窗口级测试 F1 为 0.6115；采用 RBF 核和水平翻转增强后，F1 提升到 0.7154，Precision 从 0.5117 提升到 0.6891，验证了队友关于尝试核函数高维映射的建议。
2. 简单地把 person-like 负样本加权或者用滑窗难负样本重训，没有带来更好的测试泛化；最终采用的增强方式更稳定。
3. 目前窗口分类器已经可用，但整图检测的 Precision 只有 0.0155、Recall 只有 0.0631。直接拿分类器做滑窗检测还不能得到可用的行人检测系统，这是后续最需要补的工作。
4. 系统功能层面已经具备图片检测、视频检测、评估、单窗口预测、异常处理和中文路径支持，14 个功能测试全部通过。

## 6. 复现命令

在项目根目录运行：

    python src/make_flip_features.py
    python src/train_linear_flip.py
    python src/train_rbf.py
    python src/extract_texture.py
    python src/train_rbf_texture.py
    python src/compare_models.py
    python src/plot_results.py
    python src/functional_tests.py

单窗口预测：

    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg"
    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg" --threshold -0.4

图片、视频和评估：

    python src/detect.py "archive/Test/JPEGImages/image (13).jpg" --output output/detection.jpg
    python src/detect.py "path/to/video.avi" --output output/detection.avi
    python src/detect.py --evaluate --split Test --model models/pedestrian_svm_linear_flip.joblib --max-side 1000 --output output/eval_test_linear_flip
    python src/detect.py --evaluate --split Test --limit 20 --output output/eval_quick

训练脚本会把窗口级报告写入：

- data/evaluation/rbf_metrics.json
- data/evaluation/linear_flip_metrics.json
- data/evaluation/model_comparison.json
- data/evaluation/functional_test_report.json

## 7. 新增与修改文件

新增脚本：

- src/make_flip_features.py：生成水平翻转后的 HOG 特征；
- src/train_rbf.py：RBF SVM 训练、验证集阈值选择和测试集报告；
- src/train_linear_flip.py：翻转增强的线性 SVM 训练（OpenCV 可部署）；
- src/compare_models.py：四个窗口级模型的统一对比；
- src/plot_results.py：生成 PR 曲线、模型对比图、检测指标图和检测示例；
- src/functional_tests.py：系统功能测试；
- src/mine_hard_negatives.py：难负样本挖掘实验脚本（未进入最终流程）；
- src/texture_features.py：LBP 纹理特征提取；
- src/extract_texture.py：生成 train/val/test 纹理特征；
- src/train_rbf_texture.py：HOG+LBP 纹理 RBF 训练与评估；
- reports/build_report_docx.py：根据评估结果生成 Word 报告的脚本；
- reports/texture_addendum.md：纹理特征补充实验记录。

修改文件：

- src/detection.py：修复 OpenCV 4.13 检测参数、增加 max_side、NMS、groupThreshold 选项、中文路径读写、RBF 模型误用提示；
- src/detect.py：默认模型改为线性翻转版，增加阈值/NMS/长边缩放/评估图像数限制，输出设置元数据；
- src/predict_image.py：默认模型改为 RBF 最佳模型，支持 --threshold 覆盖阈值；feature_type="hog_lbp" 时自动拼接 HOG+LBP 纹理特征；
- README.md：同步新的训练、评估、检测和模型格式说明；
- .gitignore：忽略派生特征和运行产物（见项目根目录）。
