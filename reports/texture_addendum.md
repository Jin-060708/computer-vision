# 纹理特征（HOG + LBP）补充实验

本补充记录在原有 HOG 特征之外加入 LBP 纹理特征后，窗口级 SVM 分类器的结果。原最终报告中的 HOG+RBF+翻转模型仍是总体最佳窗口分类器；本实验是纹理方向的可选项。

## 做法

- 在 64x128 灰度窗口上计算 8 邻域、半径 1 的 uniform LBP（59 个 bin）。
- 把窗口划分为 4x8 个 16x16 的块，每块统计 59 维直方图并做 sqrt 归一化，拼接成 1888 维纹理特征。
- 特征向量 = HOG（3780 维） + LBP（1888 维） = 5668 维，直接送入 RBF SVM 的 decision_function 做决策。
- 纹理模型未使用水平翻转增强（HOG+LBP+翻转的 8144 样本训练在 CPU 上超过 10 分钟未完成）。

新增代码：

- src/texture_features.py：LBP 纹理提取
- src/extract_texture.py：生成 data/features/{train,val,test}_texture.npz
- src/train_rbf_texture.py：训练并评估 HOG+LBP RBF
- src/predict_image.py：根据模型元数据 feature_type 自动拼接 HOG 和纹理特征

## 结果（窗口级）

| 模型 | Val F1 | Test Precision | Test Recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|
| HOG RBF + 翻转（原最佳） | 0.7531 | 0.6891 | 0.7437 | 0.7154 | 0.7270 |
| HOG + LBP 纹理 RBF | 0.7449 | 0.6530 | 0.7563 | 0.7009 | 0.7324 |

纹理模型的验证集 F1 比无翻转的 HOG RBF（0.7121）高约 0.033，但测试 F1 0.7009 仍略低于 HOG+翻转最佳模型。纹理模型提升了 Recall（0.7563）和 AP（0.7324），但 Precision 降到 0.6530。

模型参数：C=1，gamma=0.0378123708（= 2 / (5668 × 训练特征方差)），阈值 -0.1230175299（验证集 F1 最大化），3109 个支持向量，模型文件约 51 MB。

## 用法

    python src/extract_texture.py
    python src/train_rbf_texture.py
    python src/predict_image.py "data/samples/test/positive/样本文件名.jpg" --model models/pedestrian_svm_rbf_texture.joblib

纹理模型只用于窗口级 SVM 决策。端到端整图滑窗检测仍使用原来的线性 HOG 模型，检测指标没有变化；纹理分支没有解决滑窗检测的瓶颈。
