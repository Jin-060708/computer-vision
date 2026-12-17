"""局部二值模式（LBP）纹理特征。

为 64x128 行人窗口提供 HOG 之外的纹理描述。特征按 16x16 图像块统计
59 维 uniform LBP 直方图，每个分裂拼接 4x8 个块的直方图。
"""

import cv2
import numpy as np

GRID_COLS = 4
GRID_ROWS = 8
NUM_BINS = 59


def _build_uniform_lut():
    lut = np.full(256, NUM_BINS - 1, dtype=np.int32)
    uniform_codes = []
    for code in range(256):
        bits = [(code >> bit) & 1 for bit in range(8)]
        transitions = sum(bits[index] != bits[(index + 1) % 8] for index in range(8))
        if transitions <= 2:
            uniform_codes.append(code)
    for index, code in enumerate(uniform_codes):
        lut[code] = index
    return lut


UNIFORM_LUT = _build_uniform_lut()
TEXTURE_DIM = GRID_COLS * GRID_ROWS * NUM_BINS


def _lbp_codes(gray):
    image = gray.astype(np.int16)
    padded = cv2.copyMakeBorder(image, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    height, width = image.shape
    code = np.zeros((height, width), dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        code |= ((neighbor >= image).astype(np.uint8) << bit)
    return code


def extract_texture_feature(image, grid_cols=GRID_COLS, grid_rows=GRID_ROWS, use_sqrt=True):
    """输入 BGR 或灰度 64x128 行人窗口，返回 LBP 纹理特征向量。"""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if gray.shape != (128, 64):
        gray = cv2.resize(gray, (64, 128), interpolation=cv2.INTER_AREA)
    bins = UNIFORM_LUT[_lbp_codes(gray)]
    cell_h = gray.shape[0] // grid_rows
    cell_w = gray.shape[1] // grid_cols
    features = []
    for row in range(grid_rows):
        for col in range(grid_cols):
            cell = bins[row * cell_h : (row + 1) * cell_h, col * cell_w : (col + 1) * cell_w]
            hist = np.bincount(cell.ravel(), minlength=NUM_BINS).astype(np.float32)
            hist = hist / max(float(hist.sum()), 1.0)
            if use_sqrt:
                hist = np.sqrt(hist)
            features.append(hist)
    return np.concatenate(features).astype(np.float32)
