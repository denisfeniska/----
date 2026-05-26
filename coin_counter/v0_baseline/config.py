"""Загрузка конфигурации пайплайна из JSON-файла."""

from __future__ import annotations

import json
from pathlib import Path

from .models import (
    ClassificationSettings,
    DenominationReference,
    DetectionSettings,
    PipelineConfig,
)


def _build_detection_settings(raw_detection: dict) -> DetectionSettings:
    """Собирает и валидирует параметры поиска контуров."""

    settings = DetectionSettings(
        resize_max_side_px=raw_detection.get("resize_max_side_px"),
        blur_kernel_size=raw_detection.get("blur_kernel_size", 7),
        canny_low_threshold=raw_detection.get("canny_low_threshold", 50),
        canny_high_threshold=raw_detection.get("canny_high_threshold", 150),
        min_radius_px=raw_detection.get("min_radius_px", 20.0),
        max_radius_px=raw_detection.get("max_radius_px", 200.0),
        min_area_px=raw_detection.get("min_area_px", 0.0),
        max_area_px=raw_detection.get("max_area_px"),
        min_roundness=raw_detection.get("min_roundness", 0.7),
        max_roundness=raw_detection.get("max_roundness", 1.2),
        min_fill_ratio=raw_detection.get("min_fill_ratio", 0.7),
        max_fill_ratio=raw_detection.get("max_fill_ratio", 1.2),
    )

    # Ядро размытия должно быть нечетным, иначе OpenCV не примет параметры.
    if settings.blur_kernel_size <= 0 or settings.blur_kernel_size % 2 == 0:
        raise ValueError("Параметр blur_kernel_size должен быть положительным нечетным числом.")

    return settings


def _build_classification_settings(raw_classification: dict) -> ClassificationSettings:
    """Собирает настройки классификации по эталонным радиусам."""

    return ClassificationSettings(
        max_radius_delta_px=raw_classification.get("max_radius_delta_px", 2.5),
        min_margin_to_second_match_px=raw_classification.get("min_margin_to_second_match_px", 0.75),
    )


def _build_denomination_references(raw_denominations: list[dict]) -> list[DenominationReference]:
    """Преобразует список словарей в объекты эталонных номиналов."""

    references: list[DenominationReference] = []

    for item in raw_denominations:
        # Каждый номинал хранит не только эталонный радиус,
        # но и дополнительную информацию для классификации по цветовой группе.
        references.append(
            DenominationReference(
                label=item["label"],
                value=item["value"],
                reference_radius_px=item["reference_radius_px"],
                tolerance_px=item.get("tolerance_px"),
                color_group=item.get("color_group"),
            )
        )

    return references


def load_pipeline_config(config_path: str | Path) -> PipelineConfig:
    """Читает JSON-конфиг и строит полную конфигурацию пайплайна."""

    path = Path(config_path)

    with path.open("r", encoding="utf-8") as file:
        raw_config = json.load(file)

    # Конфиг разбивается на три логических блока:
    # 1. параметры детекции;
    # 2. параметры классификации;
    # 3. эталонные характеристики конкретных номиналов.
    detection_settings = _build_detection_settings(raw_config.get("detection", {}))
    classification_settings = _build_classification_settings(raw_config.get("classification", {}))
    denomination_references = _build_denomination_references(raw_config.get("denominations", []))

    return PipelineConfig(
        detection=detection_settings,
        classification=classification_settings,
        denominations=denomination_references,
    )
