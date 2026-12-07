"""
OpenCV preprocessing for phone/scanner images of Arabic documents.

Pipeline:
    1. grayscale + upscale small images (Tesseract likes ~300 dpi text)
    2. illumination correction (divide by a heavy blur -> removes shadows/gradients)
    3. denoise
    4. deskew (estimated from the dominant angle of text blobs)
    5. adaptive binarisation
    6. remove long horizontal/vertical ruling lines that confuse OCR
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PreprocessResult:
    image: np.ndarray                      # final binary image fed to Tesseract
    skew_angle: float                      # degrees that were corrected
    steps: dict[str, np.ndarray] = field(default_factory=dict)  # intermediate images for the UI


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def _upscale(gray: np.ndarray, min_width: int = 1600) -> np.ndarray:
    h, w = gray.shape[:2]
    if w >= min_width:
        return gray
    scale = min_width / w
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _normalise_illumination(gray: np.ndarray) -> np.ndarray:
    k = max(31, (gray.shape[1] // 30) | 1)
    background = cv2.medianBlur(gray, k if k < 255 else 255)
    norm = cv2.divide(gray, background, scale=255)
    return cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)


def estimate_skew(gray: np.ndarray) -> float:
    """Return the skew angle in degrees (positive = counter-clockwise)."""
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    # Merge characters into horizontal text-line blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, gray.shape[1] // 40), 3))
    blobs = cv2.dilate(inv, kernel, iterations=2)
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles, weights = [], []
    for c in contours:
        (_, _), (w, h), a = cv2.minAreaRect(c)
        if w < h:
            w, h = h, w
            a += 90
        if w < gray.shape[1] * 0.08 or w / max(h, 1) < 4:
            continue  # ignore small / non-line blobs
        if a > 45:
            a -= 90
        elif a < -45:
            a += 90
        angles.append(a)
        weights.append(w)
    if not angles:
        return 0.0
    angle = float(np.average(angles, weights=weights))
    return angle if abs(angle) < 15 else 0.0


def _rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.1:
        return gray
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _remove_lines(binary: np.ndarray) -> np.ndarray:
    """binary: white background, black text. Removes long rules / table borders."""
    inv = 255 - binary
    h_len = max(40, binary.shape[1] // 12)
    v_len = max(40, binary.shape[0] // 12)
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)))
    lines = cv2.dilate(horiz | vert, np.ones((3, 3), np.uint8))
    return cv2.bitwise_or(binary, lines)


def preprocess(img: np.ndarray, remove_lines: bool = True, keep_steps: bool = True) -> PreprocessResult:
    steps: dict[str, np.ndarray] = {}
    gray = _upscale(_to_gray(img))
    if keep_steps:
        steps["grayscale"] = gray

    even = _normalise_illumination(gray)
    den = cv2.fastNlMeansDenoising(even, None, h=12, templateWindowSize=7, searchWindowSize=21)
    if keep_steps:
        steps["denoised"] = den

    angle = estimate_skew(den)
    straight = _rotate(den, angle)
    if keep_steps:
        steps["deskewed"] = straight

    binary = cv2.adaptiveThreshold(
        straight, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15
    )
    if remove_lines:
        binary = _remove_lines(binary)
    binary = cv2.medianBlur(binary, 3)
    if keep_steps:
        steps["binary"] = binary

    return PreprocessResult(image=binary, skew_angle=round(angle, 2), steps=steps)


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Upload a PNG, JPG, TIFF or BMP file.")
    return img
