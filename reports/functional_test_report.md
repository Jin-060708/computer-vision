# 行人检测系统功能测试报告

- 生成时间：2026-12-16T21:05:33+08:00
- Python：3.14.6，OpenCV：4.13.0
- 汇总：14 / 14 通过
- 部署检测模型：pedestrian_svm_linear_flip.joblib；单窗口最佳分类模型：pedestrian_svm_rbf.joblib

| 编号 | 测试项 | 结果 | 耗时(s) | 关键结果 |
|---|---|---|---:|---|
| T01 | 模型文件与格式检查 | PASS | 2.824 | 检查通过 |
| T02 | 指标与匹配单元测试 | PASS | 0.000 | 检查通过 |
| T03 | HOG 特征与 OpenCV 检测分数一致性 | PASS | 0.075 | 检查通过 |
| T04 | RBF 模型单窗口预测（正样本） | PASS | 0.695 | 检查通过 |
| T05 | RBF 模型单窗口预测（负样本） | PASS | 0.772 | 检查通过 |
| T06 | 图片检测 CLI 与结果图片生成 | PASS | 0.034 | box_count=2 |
| T07 | 阈值覆盖参数 | PASS | 0.024 | 检查通过 |
| T08 | 空白图片与非法输入处理 | PASS | 0.026 | blank_box_count=0 |
| T09 | 无行人图片处理（观察项） | PASS | 0.108 | predicted_boxes=5 |
| T10 | 视频检测 CLI 与输出视频 | PASS | 0.254 | processing_fps=15.26 |
| T11 | 评估模式与指标 JSON | PASS | 0.283 | images_evaluated=3 |
| T12 | 异常输入与错误提示 | PASS | 0.707 | 检查通过 |
| T13 | 中文输出路径 | PASS | 0.028 | size_bytes=110617 |
| T14 | 单图检测耗时 | PASS | 0.326 | average_seconds=0.06238 |

## 证据文件

- E:\computer-vision-main\output\functional_tests\evaluation\test_metrics.json
- E:\computer-vision-main\output\functional_tests\functional_test_input.avi
- E:\computer-vision-main\output\functional_tests\functional_test_output.avi
- E:\computer-vision-main\output\functional_tests\image_detection.jpg
- E:\computer-vision-main\output\functional_tests\image_detection_high_threshold.jpg
- E:\computer-vision-main\output\functional_tests\中文路径\检测结果.jpg

## 说明

- T09 的无行人图片仅用于验证流程健壮性；其中的预测框数量反映检测精度局限，不是功能性失败。
- 检测阈值来自模型在验证集上选定的窗口级阈值；图像/视频/评估模式使用同一部署检测器。
- RBF 模型是分类最佳模型，不能转换为 OpenCV HOG 检测器；CLI 会给出明确错误提示。

完整机器可读结果见 data/evaluation/functional_test_report.json。
