# HOG + SVM 行人检测系统

这是一个使用传统计算机视觉和机器学习实现的行人检测项目：先提取 HOG（方向梯度直方图）特征，再训练线性 SVM 分类器，最后在图像金字塔上滑动窗口，合并重复的检测框。整个流程不使用深度学习模型或 GPU。

项目自带 `archive/Train`、`archive/Val` 和 `archive/Test` 数据及 VOC XML 行人框。`person` 与 `person-like` 标注都作为正样本；训练只使用 Train，评估默认使用 Val，Test 留作最终效果检查。

仓库原有的 `src/` 样本分类流程、`data/` 特征和样本继续保留，使用方法见 [原有基线训练流程](docs/baseline-workflow.md)。该流程将 `person-like` 作为负样本，与本页滑动窗口检测器的默认标签策略不同；两套模型需分别训练和使用。下文区域候选检测器只将 `person` 作为正样本。

## 安装与运行

在项目根目录的 PowerShell 中运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 检查数据集路径和行人框数量
python -m pedestrian_detector dataset-info

# 使用整个训练集训练，模型保存至 models/pedestrian_hog_svm.joblib
python -m pedestrian_detector train

# 在验证集上报告 AP@0.5、精确率、召回率和 F1
python -m pedestrian_detector evaluate
```

完整训练会逐张提取 HOG 特征，并默认进行一轮困难负样本挖掘；预计比小规模测试运行更久。临时试跑可以限制训练图片数并关掉挖掘：

```powershell
python -m pedestrian_detector train --max-train-images 24 --hard-negative-rounds 0 --output models/smoke_test.joblib
```

默认使用完整数据，也可以指定其他数据目录和模型位置：

```powershell
python -m pedestrian_detector train --dataset archive --output models/pedestrian_hog_svm.joblib
python -m pedestrian_detector evaluate --model models/pedestrian_hog_svm.joblib --split test
```

## 检测图片、视频与摄像头

图片检测会保存带框的结果图；视频和摄像头检测会保存可播放的标注视频。加上 `--show` 可在窗口中预览，窗口内按 `q` 结束视频检测。

```powershell
# 图片
python -m pedestrian_detector detect --input "archive/Test/JPEGImages/image (1).jpg"

# 视频
python -m pedestrian_detector detect --input input.mp4 --output outputs/result.mp4

# 摄像头（通常设备编号为 0）
python -m pedestrian_detector detect --camera 0 --show --output outputs/camera.mp4
```

未指定 `--output` 时，图片或视频结果写入 `outputs` 文件夹。检测默认使用 `--threshold 1.25`，以减少低分误报；调低到 `0.5` 或 `0` 可提高召回率，调高则只保留更有把握的框。默认金字塔步长 `--scale 1.1` 兼顾速度和尺度覆盖；值调得更接近 1 会搜索更多尺寸并降低检测速度。大图片和视频帧会先等比例缩放至最长边不超过 `--max-dimension 960`，再将框映射回原图；调大此参数可保留远处小行人细节，但会降低处理速度。摄像头示例会持续录制至按 `q` 结束。

## 训练与评估方法

每个人物标注框裁剪为 64 × 128 检测窗口并提取 3,780 维 HOG 描述子。模型使用 `sklearn.svm.LinearSVC` 学习正样本与背景窗口的线性分类边界，然后将权重接入 OpenCV `HOGDescriptor`，以多尺度滑动窗口在整张图片中搜索；检测窗口按分类分数排序，再通过 IoU 非极大值抑制删除重复框。训练集同时采样未覆盖行人标注的随机背景框，并可从错误检测中收集困难负样本继续训练。

评估逐图片将检测框和人物标注按 IoU ≥ 0.5 进行一对一匹配，输出 AP@0.5、精确率、召回率和 F1。`evaluate` 默认将检测阈值设为 -1，以便计算 AP 曲线，并使用 `--scale 1.25` 与 800 像素长边上限加快完整切分评估；结果会报告此次检测的尺度和分数门槛。模型没有预设精度：完成本机训练后运行 `evaluate`，实际输出的指标才是该模型的测量结果。

## 传统机器学习的整图目标检测

`region_detector.py` 对整图生成不同大小和宽高比的区域候选，用 HOG、LBP、HSV 颜色直方图的 SVM 判断候选框，用 Ridge 回归修正中心点和宽高，最后用 NMS 输出多个 `(x1, y1, x2, y2)` 行人框。正样本只取 XML `person`，将雕像、玩偶等 `person-like` 标签排除：

```powershell
python region_detector.py train
python region_detector.py detect --input "archive/Test/JPEGImages/image (1).jpg" --threshold 1.5
python region_detector.py detect --input input.mp4 --output outputs/input_region.mp4 --threshold 1.5
python region_detector.py evaluate --split val --threshold 1.5 --output reports/region_val_metrics.json
```

完整验证结果保存在 `reports/region_val_metrics.json`，独立测试结果保存在 `reports/region_test_metrics.json`。提高 `--threshold` 可以减少误检，降低它可以提高召回率。传统区域候选方法的定位精度通常低于端到端深度检测器。

## 项目结构

```text
pedestrian_detector/   标注读取、HOG/SVM、评估和命令行工具
region_detector.py     整图区域候选、特征分类、框回归和 NMS 检测器
tests/                 自动化单元测试
archive/               已提供的 Train / Val / Test 数据集
models/                本地训练生成的模型
outputs/               检测结果图片和视频
requirements.txt       Python 依赖
```

运行自动化检查：

```powershell
python -m unittest discover -s tests -v
```
