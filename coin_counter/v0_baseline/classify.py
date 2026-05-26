"""Классификация найденных кандидатов по эталонным радиусам."""

from __future__ import annotations

from .models import (
    ClassificationSettings,
    CoinCandidate,
    DenominationReference,
    DetectedCoin,
    PipelineResult,
)


def classify_candidate(
    candidate: CoinCandidate,
    references: list[DenominationReference],
    settings: ClassificationSettings,
) -> DetectedCoin:
    """Сопоставляет радиус кандидата с ближайшим эталонным радиусом."""

    if not references:
        return DetectedCoin(
            center_x=candidate.center_x,
            center_y=candidate.center_y,
            radius_px=candidate.radius_px,
            area_px=candidate.area_px,
            perimeter_px=candidate.perimeter_px,
            roundness=candidate.roundness,
            fill_ratio=candidate.fill_ratio,
            denomination_label=None,
            value=None,
            radius_delta_px=None,
            classification_status="unknown_no_references",
            color_group=candidate.color_group,
        )

    # Сначала стараемся сравнивать монету только с номиналами той же цветовой группы.
    # Это сильно уменьшает конфликт между золотистыми и серебристыми монетами похожего размера.
    compatible_references = [
        reference
        for reference in references
        if candidate.color_group is None
        or reference.color_group is None
        or reference.color_group == candidate.color_group
    ]

    if compatible_references:
        references_to_rank = compatible_references
    else:
        references_to_rank = references

    # После отбора совместимых эталонов сравниваем только радиусы.
    ranked_matches: list[tuple[float, DenominationReference, float]] = []

    for reference in references_to_rank:
        delta_px = abs(candidate.radius_px - reference.reference_radius_px)
        tolerance_px = reference.tolerance_px or settings.max_radius_delta_px
        ranked_matches.append((delta_px, reference, tolerance_px))

    ranked_matches.sort(key=lambda item: item[0])
    best_delta_px, best_reference, best_tolerance_px = ranked_matches[0]

    # Если даже лучший эталон слишком далеко, монета остается неопределенной.
    if best_delta_px > best_tolerance_px:
        return DetectedCoin(
            center_x=candidate.center_x,
            center_y=candidate.center_y,
            radius_px=candidate.radius_px,
            area_px=candidate.area_px,
            perimeter_px=candidate.perimeter_px,
            roundness=candidate.roundness,
            fill_ratio=candidate.fill_ratio,
            denomination_label=None,
            value=None,
            radius_delta_px=best_delta_px,
            classification_status="unknown_out_of_tolerance",
            color_group=candidate.color_group,
        )

    if len(ranked_matches) > 1:
        second_best_delta_px = ranked_matches[1][0]
        margin_to_second_match_px = second_best_delta_px - best_delta_px

        # Если два номинала почти одинаково близки, лучше пометить объект как ambiguous.
        # Это безопаснее, чем наугад выбирать один из них.
        if margin_to_second_match_px < settings.min_margin_to_second_match_px:
            return DetectedCoin(
                center_x=candidate.center_x,
                center_y=candidate.center_y,
                radius_px=candidate.radius_px,
                area_px=candidate.area_px,
                perimeter_px=candidate.perimeter_px,
                roundness=candidate.roundness,
                fill_ratio=candidate.fill_ratio,
                denomination_label=None,
                value=None,
                radius_delta_px=best_delta_px,
                classification_status="unknown_ambiguous",
                color_group=candidate.color_group,
            )

    return DetectedCoin(
        center_x=candidate.center_x,
        center_y=candidate.center_y,
        radius_px=candidate.radius_px,
        area_px=candidate.area_px,
        perimeter_px=candidate.perimeter_px,
        roundness=candidate.roundness,
        fill_ratio=candidate.fill_ratio,
        denomination_label=best_reference.label,
        value=best_reference.value,
        radius_delta_px=best_delta_px,
        classification_status="classified",
        color_group=candidate.color_group,
    )


def classify_candidates(
    candidates: list[CoinCandidate],
    references: list[DenominationReference],
    settings: ClassificationSettings,
) -> PipelineResult:
    """Классифицирует все найденные кандидаты и считает итоговую сумму."""

    detected_coins = [classify_candidate(candidate, references, settings) for candidate in candidates]

    # В базовой версии суммируем только те монеты, которые определились уверенно.
    # Если хотя бы одна монета осталась unknown, итог уже нельзя считать точным.
    known_total_value = sum(coin.value for coin in detected_coins if coin.value is not None)
    unknown_count = sum(1 for coin in detected_coins if coin.value is None)

    return PipelineResult(
        known_total_value=known_total_value,
        exact_total_available=(unknown_count == 0),
        unknown_count=unknown_count,
        detected_coins=detected_coins,
    )
