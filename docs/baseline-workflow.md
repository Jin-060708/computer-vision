# 行人检测课程设计

本项目使用 HOG（方向梯度直方图）提取图像特征，并使用线性 SVM 区分行人与非行人。数据预处理会从 VOC 格式标注中裁出行人正样本，并采集普通背景和 `person-like` 两类负样本。两类负样本训练时使用相同的非行人标签；训练后会分别统计它们的误检率。

## 项目结构

```text
计算机视觉课程设计/
├── archive/                    # VOC 数据集：Train、Val、Test
│   ├── Train/Annotations/
│   ├── Train/JPEGImages/
│   ├── Val/Annotations/
│   ├── Val/JPEGImages/
│   ├── Test/Annotations/
│   └── Test/JPEGImages/
├── src/
│   ├── prepare_samples.py       # 从标注裁剪并保存训练样本
│   ├── inspect_samples.py       # 查看样本、生成预览图
│   ├── extract_hog.py           # 提取并保存 HOG 特征
│   ├── count_negative_groups.py # 按来源统计正负样本
│   └── train_svm.py             # 搜索参数、评估并保存 SVM
├── data/
│   ├── samples/                 # 按 train、val、test 和正负类存储裁剪图片
│   ├── features/                # train.npz、val.npz、test.npz
│   ├── errors/                  # 测试误检和漏检记录
│   └── previews/                # 样本预览图
└── models/
    └── pedestrian_svm_baseline.joblib
```

`archive/` 下数据集的目录名应为 `Train`、`Val`、`Test`，每个划分须包含 `Annotations/` 和 `JPEGImages/`。脚本中的路径均相对于项目根目录；请从项目根目录运行命令。

## 环境

建议使用 Python 3.10 或更新版本。在项目根目录运行：

```powershell
python -m pip install -r requirements.txt
```

## 运行流程

### 1. 生成正负样本

```powershell
python src/prepare_samples.py
```

脚本读取 `archive/` 中的 VOC XML 标注和原图，将行人框裁剪为 `64 × 128` 正样本。负样本包括：

- **普通背景**：从图像中随机采样，并排除与已标注目标框相交的窗口。
- **`person-like`**：从标注为 `person-like` 的目标框裁剪，作为容易误判为行人的负样本；与真实行人框相交的样本会跳过。

样本写入 `data/samples/{train,val,test}/{positive,negative}/`。重新运行该脚本时，它会先清理上述目录中以前生成的 JPG 文件，再生成样本。

### 2. 检查样本（可选）

```powershell
python src/inspect_samples.py
```

脚本会打印样本数量和尺寸，在 `data/previews/` 保存每个划分的预览图，并尝试显示图窗。

### 3. 提取 HOG 特征

```powershell
python src/extract_hog.py
```

使用灰度图和 OpenCV HOG 参数提取每张样本图片的 **3780 维**特征。三个 `.npz` 文件分别包含：

- `X`：形状为 `(样本数, 3780)` 的 `float32` 特征矩阵。
- `y`：分类标签，行人为 `1`，普通背景和 `person-like` 非行人为 `-1`。
- `paths`：每条特征对应的样本图片路径。当前训练程序从文件名读取负样本来源，以便按组评估。

如果只改变特征提取代码而没有重新运行样本生成步骤，请确保 `data/samples/` 已存在且内容完整。

### 4. 统计负样本来源（可选）

```powershell
python src/count_negative_groups.py
```

根据特征文件中对应的样本路径分别统计行人、普通背景、`person-like` 以及负样本总数，并检查样本来源与标签是否匹配。

### 5. 训练并评估 SVM

```powershell
python src/train_svm.py
```

训练程序使用 `LinearSVC`，搜索 `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}`，并用 `class_weight="balanced"` 平衡正负两个类别。它在验证集上按 F1 选择模型和决策阈值，最后使用保留的测试集评估，并将误检、漏检样本路径写入 `data/errors/`。模型、选定阈值和相关参数保存到 `models/pedestrian_svm_baseline.joblib`。

## 当前样本统计

以下是仓库现有 `data/samples/` 和 `data/features/` 的统计。重新生成样本后，数量可能变化。

| 划分 | 行人正样本 | `person-like` 负样本 | 普通背景负样本 | 负样本总数 |
|---|---:|---:|---:|---:|
| 训练集 | 1,095 | 935 | 2,042 | 2,977 |
| 验证集 | 201 | 123 | 383 | 506 |
| 测试集 | 316 | 238 | 612 | 850 |

**两种负样本会合并为同一个 SVM 负类，不会训练成两个分类类别。** 保留来源的目的是分别评估误报情况；不需要拆开 HOG 特征文件。

## 视频流检测

此项目中已有样本生成、HOG 特征提取和 SVM 训练脚本，但 `src/` 目前不包含实时视频流检测脚本。保存的 SVM 是后续图像或视频检测的分类器；实时检测还需要实现视频帧读取、滑动窗口或候选框生成、同一 HOG 参数提取、阈值判断和检测框合并，并使用 `models/pedestrian_svm_baseline.joblib` 中保存的阈值。实际视频上的误报与漏检情况应另行验证。

## 注意事项

- 保持 train、val、test 数据划分独立，不要用测试集选择参数或阈值。
- HOG 特征和训练时的图像尺寸、灰度转换及预处理应与后续检测保持一致。
- `archive/` 和处理后的 `data/` 已提交到仓库。原始数据压缩包 `archive.zip` 超过 GitHub 单文件大小限制，因此未提交；`models/` 中的训练模型可通过运行训练脚本重新生成。
