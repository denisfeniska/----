"""Структуры данных для базовой версии пайплайна."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DenominationReference:
    """Эталонный радиус для одного номинала."""

    label: str
    value: int
    reference_radius_px: float
    tolerance_px: float | None = None
    color_group: str | None = None


@dataclass(frozen=True)
class DetectionSettings:
    """Параметры для поиска и фильтрации круглых объектов."""

    resize_max_side_px: int | None = None
    blur_kernel_size: int = 7
    canny_low_threshold: int = 50
    canny_high_threshold: int = 150
    min_radius_px: float = 20.0
    max_radius_px: float = 200.0
    min_area_px: float = 0.0
    max_area_px: float | None = None
    min_roundness: float = 0.7
    max_roundness: float = 1.2
    min_fill_ratio: float = 0.7
    max_fill_ratio: float = 1.2


@dataclass(frozen=True)
class ClassificationSettings:
    """Параметры для сопоставления радиуса с известными номиналами."""

    max_radius_delta_px: float = 2.5
    min_margin_to_second_match_px: float = 0.75


@dataclass(frozen=True)
class PipelineConfig:
    """Полная конфигурация базовой версии."""

    detection: DetectionSettings
    classification: ClassificationSettings
    denominations: list[DenominationReference]


@dataclass(frozen=True)
class CoinCandidate:
    """Геометрия объекта, который прошел фильтрацию как похожий на монету."""

    center_x: float
    center_y: float
    radius_px: float
    area_px: float
    perimeter_px: float
    roundness: float
    fill_ratio: float
    color_group: str | None = None
    mean_hue: float | None = None
    mean_saturation: float | None = None

    def scaled(self, factor: float) -> "CoinCandidate":
        """Возвращает копию кандидата, масштабированную обратно к исходному изображению."""

        return CoinCandidate(
            center_x=self.center_x * factor,
            center_y=self.center_y * factor,
            radius_px=self.radius_px * factor,
            area_px=self.area_px * (factor**2),
            perimeter_px=self.perimeter_px * factor,
            roundness=self.roundness,
            fill_ratio=self.fill_ratio,
            color_group=self.color_group,
            mean_hue=self.mean_hue,
            mean_saturation=self.mean_saturation,
        )


@dataclass(frozen=True)
class DetectedCoin:
    """Финальный результат по одному объекту после классификации."""

    center_x: float
    center_y: float
    radius_px: float
    area_px: float
    perimeter_px: float
    roundness: float
    fill_ratio: float
    denomination_label: str | None
    value: int | None
    radius_delta_px: float | None
    classification_status: str
    color_group: str | None = None


@dataclass(frozen=True)
class PipelineResult:
    """Сводный результат по всему изображению."""

    known_total_value: int
    exact_total_available: bool
    unknown_count: int
    detected_coins: list[DetectedCoin]


@dataclass(frozen=True)
class PipelineOutput:
    """Результат работы пайплайна вместе с полезными изображениями для отладки."""

    original_image: Any
    edges_image: Any
    result: PipelineResult


# Идея разделения структур такая:
# 1. `CoinCandidate` описывает объект после детекции, но до назначения номинала.
# 2. `DetectedCoin` описывает тот же объект уже после классификации.
# 3. `PipelineResult` собирает итог по всему изображению.
