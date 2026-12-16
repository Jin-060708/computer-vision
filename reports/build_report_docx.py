import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUTPUT = REPORTS / "final_report.docx"
CJK_FONT = "Microsoft YaHei"


def set_style_font(style, size=None, bold=None, color=None):
    font = style.font
    font.name = CJK_FONT
    if size is not None:
        font.size = Pt(size)
    if bold is not None:
        font.bold = bold
    if color is not None:
        font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), CJK_FONT)
    rfonts.set(qn("w:hAnsi"), CJK_FONT)
    rfonts.set(qn("w:eastAsia"), CJK_FONT)


def shade_cell(cell, color="D9E2F3"):
    tcpr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), color)
    tcpr.append(shading)


def add_table(doc, headers, rows, widths=None, font_size=8.5, header_color="D9E2F3"):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    header_cells = table.rows[0].cells
    for index, header in enumerate(headers):
        header_cells[index].text = str(header)
        shade_cell(header_cells[index], header_color)
        for paragraph in header_cells[index].paragraphs:
            for run in paragraph.runs:
                run.font.bold = True
                run.font.size = Pt(font_size)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
            for paragraph in cells[index].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    return table


def add_caption(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(90, 90, 90)
    return paragraph


def add_figure(doc, path, caption, width=Inches(6.0)):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=width)
    add_caption(doc, caption)


def add_bullets(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)


def add_code_block(doc, lines):
    for line in lines:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.5)
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(9)
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:ascii"), "Consolas")
        rfonts.set(qn("w:hAnsi"), "Consolas")
        rfonts.set(qn("w:eastAsia"), "Consolas")


def add_labeled_paragraph(doc, label, text):
    paragraph = doc.add_paragraph()
    paragraph.add_run(label).bold = True
    paragraph.add_run(text)
    return paragraph


def main():
    comparison = json.loads((ROOT / "data" / "evaluation" / "model_comparison.json").read_text(encoding="utf-8"))
    functional = json.loads((ROOT / "data" / "evaluation" / "functional_test_report.json").read_text(encoding="utf-8"))
    detection = json.loads((ROOT / "output" / "eval_test_linear_flip" / "test_metrics.json").read_text(encoding="utf-8"))
    rbf = json.loads((ROOT / "data" / "evaluation" / "rbf_metrics.json").read_text(encoding="utf-8"))

    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)

    for style_name, size in (("Normal", 10.5), ("Title", 26), ("Subtitle", 14), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5), ("List Bullet", 10.5)):
        try:
            style = doc.styles[style_name]
        except KeyError:
            continue
        set_style_font(style, size=size, bold=(style_name.startswith("Heading") or style_name in ("Title", "Subtitle")))
    set_style_font(doc.styles["Normal"], size=10.5)

    title = doc.add_paragraph("基于 OpenCV 的行人检测系统", style="Title")
    subtitle = doc.add_paragraph("模型改进、评估与系统测试报告", style="Subtitle")
    doc.add_paragraph("")
    metadata = doc.add_paragraph()
    metadata.add_run("生成日期：2026-12-16\n项目目录：E:/computer-vision-main\n运行环境：Python 3.14.6（Anaconda）、OpenCV 4.13.0、scikit-learn 1.9.0、NumPy 2.4.6").font.size = Pt(9.5)
    metadata.runs[0].font.color.rgb = RGBColor(90, 90, 90)

    doc.add_heading("摘要", level=1)
    add_bullets(doc, [
        "窗口级最佳模型：HOG + RBF-SVM + 水平翻转增强。测试集 Precision 0.6891，Recall 0.7437，F1 0.7154，AP 0.7270；相比原线性基线 F1 0.6115，提升约 0.104（17.0%）。",
        "部署检测模型：HOG + 线性 SVM + 水平翻转增强。窗口级测试 Precision 0.5290，Recall 0.7500，F1 0.6204；可直接转换为 OpenCV HOGDescriptor 的 SVM 权重。",
        "端到端检测（Test，IoU@0.5）：Precision 0.0155，Recall 0.0631，F1 0.0249，匹配框平均 IoU 0.583，预测框 1291，标注框 317，TP 20，FP 1271，FN 297。滑窗检测精度仍是系统的主要短板。",
        "系统功能测试 14/14 通过，覆盖模型加载、指标单元测试、单窗口预测、图片检测、视频检测、评估模式、异常输入、中文路径和速度测试。",
    ])
    doc.add_paragraph("说明：窗口级指标衡量“行人窗口 / 非行人窗口”分类器；IoU 和检测框数量衡量整图滑窗检测。两类指标分别给出，不能混用。")

    doc.add_heading("1. 任务与数据集", level=1)
    doc.add_heading("1.1 数据划分", level=2)
    doc.add_paragraph("数据来自 archive 下的 Train / Val / Test 三个 VOC 风格划分。正样本和负样本数来自 data/features 中实际使用的 64x128 样本；person 标注框数包含小目标、困难目标等，因此与样本数略有差异。")
    add_table(doc, ["划分", "图像数", "person 标注框", "正样本", "person-like", "背景负样本"], [
        ["Train", "944", "1103", "1095", "935", "2042"],
        ["Val", "160", "203", "201", "123", "383"],
        ["Test", "235", "317", "316", "238", "612"],
    ], widths=[2.0, 1.8, 2.7, 1.8, 1.9, 2.2])
    doc.add_paragraph("Test 集共有 1166 个样本窗口，其中正样本 316 个、负样本 850 个（负样本占 72.9%）。数据包含站姿、坐姿、近景人脸和多人场景，标注框宽高比变化较大。在 Test 的 317 个 person 标注框中，93.1% 的宽高比落在 [0.222, 1.125] 内；如果先把长边缩放到 1000 像素，约 24.3% 的标注框高度不足 128 像素。")
    doc.add_heading("1.2 两种评估口径", level=2)
    add_labeled_paragraph(doc, "窗口级评估：", "从标注框裁出正/负样本，统一缩放到 64x128，提取 3780 维 HOG 特征。阈值在验证集上按 F1 最大化选择，测试集只用于最终报告。报告 Precision、Recall、F1、AP、TP/FP/FN 和分组误检率。")
    add_labeled_paragraph(doc, "端到端检测评估：", "整图做 HOG 多尺度滑窗，经 OpenCV 分组和 NMS 得到检测框；按 IoU≥0.5 做一对一贪心匹配。报告 Precision、Recall、F1、匹配框平均 IoU、预测框数、标注框数和 TP/FP/FN。")

    doc.add_heading("2. 模型训练与窗口级结果", level=1)
    doc.add_heading("2.1 训练流程与改进", level=2)
    add_bullets(doc, [
        "基线：HOG 3780 维 + LinearSVC，C=0.001，class_weight=balanced，阈值在验证集上选择。",
        "person-like 负样本加权：给 person-like 负样本更高权重，测试集 F1 0.6102，略低于基线 0.6115，未采用。",
        "RBF 核 SVM：在同一组 HOG 特征上改用 RBF 核。验证集搜索 C 和 gamma 后，最终 RBF 模型取 C=3、gamma=2/(特征维数×特征方差)。",
        "水平翻转增强：把训练集从 4072 个样本扩展到 8144 个；验证集和测试集保持原图。最终 RBF 模型验证集 F1 达到 0.7531。",
        "未采用：滑窗难负样本重训（测试集 F1 曾降到约 0.660）、测试时翻转增强、RBF 候选框二次验证（20 张验证图上的检测 F1 仅约 0.077）。",
    ])
    doc.add_paragraph("队友提出的“背景和 person-like 都当作负例时线性模型较难分开”在实验中得到印证：简单提高 person-like 权重或直接加入滑窗难负样本都会让泛化变差。最终采用容量更大的 RBF 核与数据增强，分类器指标提升更稳定。")
    doc.add_heading("2.2 测试集窗口级对比", level=2)
    add_table(doc, ["模型", "Val F1", "Test P", "Test R", "Test F1", "Test AP", "TP", "FP", "FN"], [
        ["线性基线", "0.6238", "0.5117", "0.7595", "0.6115", "0.6184", "240", "229", "76"],
        ["线性 + person-like 加权", "0.6252", "0.5031", "0.7753", "0.6102", "0.6238", "245", "242", "71"],
        ["线性 + 翻转增强（部署）", "0.6561", "0.5290", "0.7500", "0.6204", "0.6186", "237", "211", "79"],
        ["RBF + 翻转增强（最佳）", "0.7531", "0.6891", "0.7437", "0.7154", "0.7270", "235", "106", "81"],
    ], widths=[3.3, 1.4, 1.3, 1.3, 1.3, 1.4, 1.0, 1.0, 1.0], font_size=8.0)
    doc.add_paragraph("RBF 模型将 FP 从基线的 229 降到 106，Precision 提升 0.1774，Recall 略微下降 0.0158，F1 提升 0.1039。测试集总体 accuracy 从 73.84% 提升到 83.96%，但负样本占 72.9%，因此仍以 Precision/Recall/F1 为主。")
    add_figure(doc, FIGURES / "pr_curves_test.png", "图 1：测试集 Precision-Recall 曲线。")
    add_figure(doc, FIGURES / "model_comparison_test.png", "图 2：四种模型的测试集窗口级指标对比。")

    doc.add_heading("2.3 最终 RBF 模型细节", level=2)
    add_table(doc, ["项目", "值"], [
        ["特征", "64x128 灰度图，HOG（16x16 block，8x8 cell，9 bins），3780 维"],
        ["核函数 / 参数", "RBF，C=3，gamma=0.0558728725"],
        ["类别权重 / 训练样本", "balanced；训练集 8144（原始 4072 + 水平翻转 4072）"],
        ["支持向量数 / 阈值", "6111；-0.1946437579（验证集 F1 最大化）"],
        ["模型文件", "models/pedestrian_svm_rbf.joblib（约 85 MB，joblib 压缩保存）"],
        ["测试混淆矩阵", "TN 744，FP 106，FN 81，TP 235"],
        ["测试误检率", "person-like 32.35%，普通背景 4.74%"],
    ], widths=[5.0, 11.0], font_size=8.5)
    doc.add_paragraph("作为对比，线性基线对 person-like 负样本的误检率为 53.78%，对普通背景为 16.50%；RBF 模型分别降到 32.35% 和 4.74%，说明核函数模型对难负样本和普通背景的区分都更好。")
    add_figure(doc, FIGURES / "rbf_confusion_matrix_test.png", "图 3：最终 RBF 模型测试集混淆矩阵。", width=Inches(4.4))
    doc.add_paragraph("如果更看重队友提到的 person 正例识别率，可以把阈值调低。下表中测试集数据只用于展示阈值-指标关系，不用于调参；当前阈值是按验证集 F1 选出的。")
    add_table(doc, ["阈值", "Val P", "Val R", "Val F1", "Test P", "Test R", "Test F1"], [
        ["-0.6000", "0.5191", "0.9453", "0.6702", "0.4833", "0.9589", "0.6426"],
        ["-0.4000", "0.6027", "0.8905", "0.7189", "0.5679", "0.8734", "0.6883"],
        ["-0.1946（当前）", "0.7404", "0.7662", "0.7531", "0.6891", "0.7437", "0.7154"],
        ["-0.0500", "0.7791", "0.6318", "0.6978", "0.7339", "0.5759", "0.6454"],
    ], widths=[2.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], font_size=8.5)
    doc.add_paragraph("若演示更强调“不漏掉 person”，可将 predict_image.py 的阈值调到约 -0.4，得到约 87.3% 的 Recall；若更强调误报少，保持 -0.1946。")

    doc.add_heading("2.4 模型格式与兼容性", level=2)
    add_table(doc, ["模型", "内部对象", "大小", "与 OpenCV 检测器兼容性"], [
        ["pedestrian_svm_baseline.joblib", "sklearn LinearSVC", "约 0.03 MB", "可转换为 setSVMDetector 权重"],
        ["pedestrian_svm_optimized.joblib", "sklearn LinearSVC", "约 0.03 MB", "可转换"],
        ["pedestrian_svm_linear_flip.joblib", "sklearn LinearSVC", "约 0.03 MB", "可转换；当前 detect.py 默认检测模型"],
        ["pedestrian_svm_rbf.joblib", "sklearn SVC（RBF）", "约 85 MB", "不能直接转换；用于 predict_image.py 和窗口级评估"],
    ], widths=[5.7, 3.8, 2.0, 4.5], font_size=8.0)
    doc.add_paragraph("线性模型转换为 OpenCV 权重的方式：")
    add_code_block(doc, [
        "detector = np.append(model.coef_.reshape(-1), model.intercept_[0]).astype(np.float32)",
        "hog.setSVMDetector(detector)",
    ])
    doc.add_paragraph("RBF 模型包含支持向量，无法用 OpenCV HOGDescriptor 的线性 SVM 接口直接表示；detect.py 已对误传 RBF 模型给出明确错误提示。")

    doc.add_heading("3. 端到端检测系统评估", level=1)
    doc.add_heading("3.1 系统配置", level=2)
    doc.add_paragraph("当前图片/视频检测使用 models/pedestrian_svm_linear_flip.joblib，阈值 -0.0296792047（模型保存的窗口级验证阈值），scale=1.05，winStride=8，padding=8，长边缩放 max_side=1000，分组阈值=2，NMS IoU=0.45，匹配 IoU=0.5。")
    doc.add_heading("3.2 测试集检测结果（IoU@0.5）", level=2)
    counts = detection["box_counts"]
    add_table(doc, ["指标", "数值"], [
        ["Precision", f"{detection['precision']:.4f}"],
        ["Recall", f"{detection['recall']:.4f}"],
        ["F1", f"{detection['f1']:.4f}"],
        ["匹配框平均 IoU", f"{detection['mean_iou']:.4f}"],
        ["预测框数", str(counts["predicted"])],
        ["标注框数", str(counts["ground_truth"])],
        ["TP / FP / FN", f"{counts['true_positive']} / {counts['false_positive']} / {counts['false_negative']}"],
        ["评估图像数", str(detection["images_evaluated"])],
        ["平均每图预测框数", f"{counts['predicted'] / detection['images_evaluated']:.2f}"],
        ["平均每图标注框数", f"{counts['ground_truth'] / detection['images_evaluated']:.2f}"],
    ], widths=[6.0, 5.0], font_size=9)
    add_figure(doc, FIGURES / "detection_metrics_test.png", "图 4：部署的线性 HOG 检测器在 Test 集上的端到端检测指标和框数。")
    add_figure(doc, FIGURES / "detection_example_image_13.jpg", "图 5：image (13).jpg 的检测结果；红框为标注，绿框为检测结果。该图 2 个标注框、2 个检测框，其中 1 个为 TP。", width=Inches(4.2))
    doc.add_heading("3.3 低检测指标的原因", level=2)
    add_bullets(doc, [
        "训练分布与滑窗分布不一致：训练负样本来自随机背景采样和 person-like 标注框，而整图滑窗产生大量难背景窗口，4.74% 的背景误检率在全图滑窗数量下会放大成大量误报。",
        "固定窗口宽高比：HOG 窗口固定为 64x128（宽高比 0.5），对坐姿、近景人脸等标注框覆盖有限。",
        "最小目标尺寸：最大长边缩放到 1000 后，Test 中约 24.3% 的标注框高度不足 128 像素，无法被当前窗口检出。",
        "阈值不是为检测优化的：分类器阈值在窗口级验证集上按 F1 选择，没有利用整图验证集。",
        "工程折中：RBF 分类器不能直接接入 OpenCV HOG 检测接口；用 RBF 做候选框二次验证的原型也没有解决误报问题。",
    ])
    doc.add_paragraph("即使分类器在 64x128 窗口上达到 0.62 的 F1，整图检测仍会产生大量误报。这说明窗口分类器指标不能直接等同于检测系统指标；后续应优先做检测专用的重训练与候选框生成，而不是只提高窗口分类器的 F1。")

    doc.add_heading("4. 系统功能测试", level=1)
    doc.add_paragraph("功能测试脚本为 src/functional_tests.py，测试报告为 reports/functional_test_report.md，机器可读结果为 data/evaluation/functional_test_report.json。14 个用例全部通过。")
    case_rows = []
    for case in functional["cases"]:
        detail = case["details"] or {}
        if case["id"] == "T06":
            key = f"{detail.get('box_count')} 个检测框"
        elif case["id"] == "T10":
            key = f"{detail.get('input_frames')} 帧输入/{detail.get('output_frames')} 帧输出，约 {detail.get('processing_fps', 0):.2f} FPS"
        elif case["id"] == "T14":
            key = f"平均 {detail.get('average_seconds', 0):.4f} s/张"
        elif case["id"] == "T07":
            key = "阈值覆盖生效"
        elif case["id"] == "T11":
            key = f"{detail.get('images_evaluated')} 张图，含 IoU 与框数"
        else:
            key = "检查通过"
        case_rows.append([case["id"], case["name"], case["status"], key])
    add_table(doc, ["编号", "测试项", "结果", "关键结果"], case_rows, widths=[1.2, 7.1, 1.3, 6.2], font_size=8.0)
    doc.add_paragraph("测试期间修复了两个兼容性问题：OpenCV 4.13 的 detectMultiScale 参数名变化（finalThreshold 改为 groupThreshold），检测代码改用位置参数；Windows 中文路径下 cv2.imwrite 可能静默失败，新增 imencode/imdecode 读写封装并加入中文路径回归测试。")
    doc.add_paragraph("证据：output/functional_tests/image_detection.jpg；output/functional_tests/functional_test_input.avi 与 functional_test_output.avi；output/functional_tests/中文路径/检测结果.jpg；output/functional_tests/evaluation/test_metrics.json。")

    doc.add_heading("5. 结论", level=1)
    add_bullets(doc, [
        "原线性 HOG+SVM 的窗口级测试 F1 为 0.6115；采用 RBF 核和水平翻转增强后提升到 0.7154，Precision 从 0.5117 提升到 0.6891，验证了队友关于尝试核函数高维映射的建议。",
        "简单地把 person-like 负样本加权或者用滑窗难负样本重训，没有带来更好的测试泛化；最终采用的增强方式更稳定。",
        "窗口分类器已经可用，但整图检测的 Precision 只有 0.0155、Recall 只有 0.0631。直接拿分类器做滑窗检测还不能得到可用的行人检测系统，这是后续最需要补的工作。",
        "系统功能层面已经具备图片检测、视频检测、评估、单窗口预测、异常处理和中文路径支持，14 个功能测试全部通过。",
    ])

    doc.add_heading("6. 复现命令", level=1)
    add_code_block(doc, [
        "python src/make_flip_features.py",
        "python src/train_linear_flip.py",
        "python src/train_rbf.py",
        "python src/compare_models.py",
        "python src/plot_results.py",
        "python src/functional_tests.py",
    ])
    doc.add_paragraph("单窗口预测、图片/视频检测和评估：")
    add_code_block(doc, [
        'python src/predict_image.py "data/samples/test/positive/样本文件名.jpg"',
        'python src/predict_image.py "data/samples/test/positive/样本文件名.jpg" --threshold -0.4',
        'python src/detect.py "archive/Test/JPEGImages/image (13).jpg" --output output/detection.jpg',
        'python src/detect.py "path/to/video.avi" --output output/detection.avi',
        "python src/detect.py --evaluate --split Test --model models/pedestrian_svm_linear_flip.joblib --max-side 1000 --output output/eval_test_linear_flip",
    ])

    doc.save(OUTPUT)
    check = Document(OUTPUT)
    print("saved", OUTPUT)
    print("paragraphs", len(check.paragraphs), "tables", len(check.tables), "images", len(check.inline_shapes))
    print("headings", [p.text for p in check.paragraphs if p.style.name.startswith("Heading")][:20])


if __name__ == "__main__":
    main()
