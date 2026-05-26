"""Полный пайплайн базовой версии: от изображения до итогового результата."""

from __future__ import annotations

from pathlib import Path

from .classify import classify_candidates
from .config import load_pipeline_config
from .detect import (
    assign_candidate_color_groups,
    find_coin_candidates,
    find_coin_candidates_with_hough,
    merge_candidate_sets,
)
from .models import PipelineOutput
from .preprocess import (
    apply_gaussian_blur,
    build_foreground_mask,
    convert_to_grayscale,
    detect_edges,
    load_image,
    resize_image_if_needed,
)


def run_pipeline(image_path: str | Path, config_path: str | Path) -> PipelineOutput:
    """Запускает все шаги baseline-решения на одном изображении."""

    config = load_pipeline_config(config_path)

    # Шаг 1. Загружаем изображение и при необходимости уменьшаем его.
    # Уменьшение используется только для ускорения: геометрия потом возвращается в исходный масштаб.
    original_image = load_image(image_path)
    working_image, scale_back_factor = resize_image_if_needed(
        original_image,
        config.detection.resize_max_side_px,
    )

    # Шаг 2. Предобработка подготавливает несколько представлений изображения:
    # 1. размытое grayscale для стабильной геометрии;
    # 2. edges для отладки;
    # 3. foreground_mask для поиска контуров монет.
    gray_image = convert_to_grayscale(working_image)
    blurred_image = apply_gaussian_blur(gray_image, config.detection.blur_kernel_size)
    edges_image = detect_edges(
        blurred_image,
        config.detection.canny_low_threshold,
        config.detection.canny_high_threshold,
    )
    foreground_mask = build_foreground_mask(blurred_image)

    # Шаг 3. Детекция монет.
    # Здесь мы совмещаем два источника кандидатов:
    # 1. круги из HoughCircles;
    # 2. контуры из бинарной маски.
    # Это дает более устойчивый результат, чем любой из способов по отдельности.
    hough_candidates = find_coin_candidates_with_hough(blurred_image, foreground_mask, config.detection)
    contour_candidates = find_coin_candidates(foreground_mask, config.detection)
    candidates = merge_candidate_sets(hough_candidates, contour_candidates)

    # Шаг 4. Если изображение уменьшалось, возвращаем координаты и радиусы в исходный размер.
    if scale_back_factor != 1.0:
        candidates = [candidate.scaled(scale_back_factor) for candidate in candidates]

    # Шаг 5. Для каждого кандидата добавляем простой цветовой признак.
    # Он нужен не для самой детекции, а для более надежной классификации.
    candidates = assign_candidate_color_groups(original_image, candidates)

    # Шаг 6. Назначаем номиналы и считаем итоговую сумму.
    result = classify_candidates(candidates, config.denominations, config.classification)
    return PipelineOutput(original_image=original_image, edges_image=edges_image, result=result)
