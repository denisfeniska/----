"""Предобработка изображения перед поиском монет."""

from __future__ import annotations

from pathlib import Path

import cv2


def load_image(image_path: str | Path):
    """Считывает изображение с диска и проверяет, что оно действительно открылось."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Не удалось открыть изображение: {image_path}")

    return image


def resize_image_if_needed(image, max_side_px: int | None):
    """При необходимости уменьшает изображение и возвращает коэффициент обратного масштаба."""

    if max_side_px is None:
        return image, 1.0

    height, width = image.shape[:2]
    current_max_side = max(height, width)

    # Если изображение и так небольшое, оставляем его без изменений.
    if current_max_side <= max_side_px:
        return image, 1.0

    # Уменьшаем изображение равномерно по двум осям, чтобы не ломать геометрию монет.
    resize_ratio = max_side_px / current_max_side
    new_width = int(round(width * resize_ratio))
    new_height = int(round(height * resize_ratio))

    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # Этот коэффициент нужен, чтобы потом вернуть найденные радиусы и центры в масштаб исходника.
    scale_back_factor = 1.0 / resize_ratio
    return resized, scale_back_factor


def convert_to_grayscale(image):
    """Переводит цветное изображение в один канал яркости."""

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(gray_image, kernel_size: int):
    """Сглаживает шум и мелкие детали внутри монет перед поиском границ."""

    return cv2.GaussianBlur(gray_image, (kernel_size, kernel_size), 0)


def detect_edges(blurred_image, low_threshold: int, high_threshold: int):
    """Строит карту резких границ, из которой затем будут извлекаться контуры."""

    return cv2.Canny(blurred_image, low_threshold, high_threshold)


def build_foreground_mask(blurred_image):
    """Строит бинарную маску объектов на светлом однородном фоне."""

    # Для нашей baseline-версии фон предполагается светлым и простым,
    # поэтому инвертированный Otsu хорошо отделяет монеты как передний план.
    _, mask = cv2.threshold(
        blurred_image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Морфология решает две проблемы сразу:
    # 1. закрывает маленькие разрывы по краю монеты;
    # 2. убирает отдельные шумовые точки на фоне.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask
