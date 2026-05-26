"""Поиск и геометрическая фильтрация кандидатов на монеты."""

from __future__ import annotations

import math

import cv2

from .models import CoinCandidate, DetectionSettings


def calculate_roundness(area_px: float, perimeter_px: float) -> float:
    """Считает метрику круглости: для идеального круга значение близко к 1."""

    if perimeter_px <= 0:
        return 0.0

    return (4.0 * math.pi * area_px) / (perimeter_px**2)


def calculate_fill_ratio(area_px: float, radius_px: float) -> float:
    """Считает, насколько хорошо контур заполняет свою минимальную описанную окружность."""

    if radius_px <= 0:
        return 0.0

    enclosing_circle_area = math.pi * (radius_px**2)
    return area_px / enclosing_circle_area


def is_candidate_geometry_valid(
    area_px: float,
    radius_px: float,
    roundness: float,
    fill_ratio: float,
    settings: DetectionSettings,
) -> bool:
    """Проверяет, похож ли объект на монету по простым геометрическим признакам."""

    # Радиус и площадь отсекают слишком маленькие шумы и слишком большие ложные области.
    if radius_px < settings.min_radius_px or radius_px > settings.max_radius_px:
        return False

    if area_px < settings.min_area_px:
        return False

    if settings.max_area_px is not None and area_px > settings.max_area_px:
        return False

    # Круглость и заполненность помогают отличить настоящую монету от рваных и вытянутых объектов.
    if roundness < settings.min_roundness or roundness > settings.max_roundness:
        return False

    if fill_ratio < settings.min_fill_ratio or fill_ratio > settings.max_fill_ratio:
        return False

    return True


def _build_circle_candidate(center_x: float, center_y: float, radius_px: float) -> CoinCandidate:
    """Строит кандидата по найденной окружности без вычисления контура."""

    area_px = math.pi * (radius_px**2)
    perimeter_px = 2.0 * math.pi * radius_px

    return CoinCandidate(
        center_x=float(center_x),
        center_y=float(center_y),
        radius_px=float(radius_px),
        area_px=float(area_px),
        perimeter_px=float(perimeter_px),
        roundness=1.0,
        fill_ratio=1.0,
        color_group=None,
        mean_hue=None,
        mean_saturation=None,
    )


def _calculate_mask_fill_ratio(binary_mask, center_x: float, center_y: float, radius_px: float) -> float:
    """Считает, какая доля окружности действительно занята foreground-объектом."""

    circle_mask = binary_mask.copy()
    circle_mask[:] = 0
    center = (int(round(center_x)), int(round(center_y)))
    radius = int(round(radius_px))

    if radius <= 0:
        return 0.0

    cv2.circle(circle_mask, center, radius, 255, -1)
    circle_area_px = cv2.countNonZero(circle_mask)

    if circle_area_px <= 0:
        return 0.0

    overlap_mask = cv2.bitwise_and(binary_mask, binary_mask, mask=circle_mask)
    overlap_area_px = cv2.countNonZero(overlap_mask)
    return overlap_area_px / circle_area_px


def _is_foreground_at_center(binary_mask, center_x: float, center_y: float) -> bool:
    """Проверяет, что центр окружности действительно лежит внутри монеты."""

    height, width = binary_mask.shape[:2]
    pixel_x = int(round(center_x))
    pixel_y = int(round(center_y))

    if pixel_x < 0 or pixel_x >= width or pixel_y < 0 or pixel_y >= height:
        return False

    return binary_mask[pixel_y, pixel_x] > 0


def find_coin_candidates(binary_image, settings: DetectionSettings) -> list[CoinCandidate]:
    """Ищет внешние контуры и оставляет только те, что по геометрии похожи на монеты."""

    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[CoinCandidate] = []

    for contour in contours:
        # Площадь и периметр нужны для последующих признаков круглости.
        area_px = cv2.contourArea(contour)
        perimeter_px = cv2.arcLength(contour, True)

        if area_px <= 0 or perimeter_px <= 0:
            continue

        # Минимальная описанная окружность - грубая, но удобная оценка размера монеты.
        (center_x, center_y), radius_px = cv2.minEnclosingCircle(contour)
        roundness = calculate_roundness(area_px, perimeter_px)
        fill_ratio = calculate_fill_ratio(area_px, radius_px)

        if not is_candidate_geometry_valid(area_px, radius_px, roundness, fill_ratio, settings):
            continue

        candidates.append(
            CoinCandidate(
                center_x=center_x,
                center_y=center_y,
                radius_px=radius_px,
                area_px=area_px,
                perimeter_px=perimeter_px,
                roundness=roundness,
                fill_ratio=fill_ratio,
                color_group=None,
                mean_hue=None,
                mean_saturation=None,
            )
        )

    # Сортировка упрощает отладку и делает вывод детерминированным.
    return sorted(candidates, key=lambda candidate: (candidate.center_y, candidate.center_x))


def find_coin_candidates_with_hough(blurred_image, foreground_mask, settings: DetectionSettings) -> list[CoinCandidate]:
    """Ищет монеты как окружности через HoughCircles."""

    min_radius_px = max(10, int(round(settings.min_radius_px)))
    max_radius_px = max(min_radius_px + 1, int(round(settings.max_radius_px)))
    min_distance_px = max(30, int(round(min_radius_px * 1.8)))
    param1 = max(80, settings.canny_high_threshold)
    candidates: list[CoinCandidate] = []

    # Один фиксированный `param2` обычно либо пропускает монеты, либо дает слишком много мусора.
    # Поэтому пробуем несколько уровней чувствительности и потом чистим результаты.
    for param2 in (30, 26, 22, 18):
        circles = cv2.HoughCircles(
            blurred_image,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_distance_px,
            param1=param1,
            param2=param2,
            minRadius=min_radius_px,
            maxRadius=max_radius_px,
        )

        if circles is None:
            continue

        for center_x, center_y, radius_px in circles[0]:
            if not _is_foreground_at_center(foreground_mask, center_x, center_y):
                continue

            mask_fill_ratio = _calculate_mask_fill_ratio(foreground_mask, center_x, center_y, radius_px)

            # Для правильной монеты круг должен быть в основном заполнен foreground-объектом.
            if mask_fill_ratio < 0.55:
                continue

            candidate = _build_circle_candidate(center_x, center_y, radius_px)
            candidates.append(
                CoinCandidate(
                    center_x=candidate.center_x,
                    center_y=candidate.center_y,
                    radius_px=candidate.radius_px,
                    area_px=candidate.area_px,
                    perimeter_px=candidate.perimeter_px,
                    roundness=candidate.roundness,
                    fill_ratio=mask_fill_ratio,
                    color_group=None,
                    mean_hue=None,
                    mean_saturation=None,
                )
            )

    return deduplicate_candidates(candidates)


def deduplicate_candidates(candidates: list[CoinCandidate]) -> list[CoinCandidate]:
    """Убирает почти совпадающие кандидаты, найденные разными способами."""

    unique_candidates: list[CoinCandidate] = []

    # Сначала сохраняем самые качественные кандидаты:
    # лучшее заполнение маски, хорошая круглость, затем уже размер.
    sorted_candidates = sorted(
        candidates,
        key=lambda item: (item.fill_ratio, item.roundness, -item.radius_px),
        reverse=True,
    )

    for candidate in sorted_candidates:
        is_duplicate = False

        for existing in unique_candidates:
            dx = candidate.center_x - existing.center_x
            dy = candidate.center_y - existing.center_y
            center_distance = math.hypot(dx, dy)
            allowed_distance = min(candidate.radius_px, existing.radius_px) * 0.45
            radius_delta = abs(candidate.radius_px - existing.radius_px)
            allowed_radius_delta = max(6.0, min(candidate.radius_px, existing.radius_px) * 0.18)

            if center_distance <= allowed_distance and radius_delta <= allowed_radius_delta:
                is_duplicate = True
                break

        if not is_duplicate:
            unique_candidates.append(candidate)

    return sorted(unique_candidates, key=lambda candidate: (candidate.center_y, candidate.center_x))


def merge_candidate_sets(
    primary_candidates: list[CoinCandidate],
    secondary_candidates: list[CoinCandidate],
) -> list[CoinCandidate]:
    """Объединяет два набора кандидатов и убирает дубликаты."""

    return deduplicate_candidates(primary_candidates + secondary_candidates)


def assign_candidate_color_groups(image, candidates: list[CoinCandidate]) -> list[CoinCandidate]:
    """Оценивает цветовую группу монеты: золотистая или серебристая."""

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colored_candidates: list[CoinCandidate] = []

    for candidate in candidates:
        mask = hsv_image[:, :, 0].copy()
        mask[:] = 0
        center = (int(round(candidate.center_x)), int(round(candidate.center_y)))
        inner_radius = max(5, int(round(candidate.radius_px * 0.55)))
        cv2.circle(mask, center, inner_radius, 255, -1)
        mean_hue, mean_saturation, _, _ = cv2.mean(hsv_image, mask=mask)

        # Внутренний круг берем меньше полной монеты, чтобы меньше захватывать тень по краю.
        # Для нашей задачи этого простого цветового признака уже достаточно, чтобы отделять
        # золотистые 10 рублей от серебристых 1, 2 и 5 рублей.
        if mean_saturation >= 35.0 and 8.0 <= mean_hue <= 40.0:
            color_group = "gold"
        else:
            color_group = "silver"

        colored_candidates.append(
            CoinCandidate(
                center_x=candidate.center_x,
                center_y=candidate.center_y,
                radius_px=candidate.radius_px,
                area_px=candidate.area_px,
                perimeter_px=candidate.perimeter_px,
                roundness=candidate.roundness,
                fill_ratio=candidate.fill_ratio,
                color_group=color_group,
                mean_hue=float(mean_hue),
                mean_saturation=float(mean_saturation),
            )
        )

    return colored_candidates
