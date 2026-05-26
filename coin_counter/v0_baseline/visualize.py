"""Визуализация найденных и классифицированных монет."""

from __future__ import annotations

import cv2

from .models import DetectedCoin


def _build_label(coin: DetectedCoin) -> str:
    """Формирует короткую подпись для конкретной монеты."""

    if coin.value is None:
        return "unknown"

    return coin.denomination_label or "coin"


def draw_detected_coins(image, detected_coins: list[DetectedCoin]):
    """Рисует окружности, центры и подписи поверх исходного изображения."""

    annotated_image = image.copy()

    for coin in detected_coins:
        # Зеленым рисуем уверенно распознанные монеты, красным - неопределенные.
        color = (0, 180, 0) if coin.value is not None else (0, 0, 255)
        center = (int(round(coin.center_x)), int(round(coin.center_y)))
        radius = int(round(coin.radius_px))
        label = _build_label(coin)

        cv2.circle(annotated_image, center, radius, color, 2)
        cv2.circle(annotated_image, center, 2, color, -1)

        text_x = max(0, center[0] - radius)
        text_y = max(20, center[1] - radius - 10)
        cv2.putText(
            annotated_image,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated_image
