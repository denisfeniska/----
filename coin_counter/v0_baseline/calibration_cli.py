"""CLI для калибровки reference_radius_px по отдельным эталонным фото."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2

from .preprocess import apply_gaussian_blur, convert_to_grayscale, load_image


@dataclass(frozen=True)
class SingleCoinCalibrationInput:
    """Описывает один входной эталон: путь к фото и метку номинала."""

    label: str
    value: int
    image_path: str


@dataclass(frozen=True)
class SingleCoinCalibrationResult:
    """Результат калибровки для одного номинала."""

    label: str
    value: int
    image_path: str
    center_x: float
    center_y: float
    reference_radius_px: float
    contour_area_px: float
    roundness: float
    fill_ratio: float


DEFAULT_INPUTS = [
    SingleCoinCalibrationInput(label="1rub", value=100, image_path="data/calibration/v0_baseline/1_etalon.png"),
    SingleCoinCalibrationInput(label="2rub", value=200, image_path="data/calibration/v0_baseline/2_etalon.png"),
    SingleCoinCalibrationInput(label="5rub", value=500, image_path="data/calibration/v0_baseline/5_etalon.png"),
    SingleCoinCalibrationInput(label="10rub", value=1000, image_path="data/calibration/v0_baseline/10_etalon.png"),
]


def _calculate_roundness(area_px: float, perimeter_px: float) -> float:
    """Считает круглость контура: у хорошей монеты значение должно быть близко к 1."""

    if perimeter_px <= 0:
        return 0.0

    return (4.0 * 3.141592653589793 * area_px) / (perimeter_px**2)


def _calculate_fill_ratio(area_px: float, radius_px: float) -> float:
    """Считает, насколько площадь контура заполняет описанную окружность."""

    if radius_px <= 0:
        return 0.0

    enclosing_circle_area = 3.141592653589793 * (radius_px**2)
    return area_px / enclosing_circle_area


def _build_coin_mask(image):
    """Строит бинарную маску монеты на светлом фоне."""

    gray_image = convert_to_grayscale(image)
    blurred_image = apply_gaussian_blur(gray_image, 7)

    # На эталонных снимках фон почти белый, поэтому удобно выделять монету через инвертированный Otsu.
    _, mask = cv2.threshold(
        blurred_image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _extract_main_contour(mask):
    """Находит самый крупный внешний контур, который и считается монетой."""

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("На изображении не найдено ни одного внешнего контура.")

    return max(contours, key=cv2.contourArea)


def calibrate_single_coin(reference: SingleCoinCalibrationInput) -> tuple[SingleCoinCalibrationResult, any, any]:
    """Оценивает reference_radius_px по фото с одной монетой."""

    image = load_image(reference.image_path)
    mask = _build_coin_mask(image)
    contour = _extract_main_contour(mask)

    contour_area_px = cv2.contourArea(contour)
    perimeter_px = cv2.arcLength(contour, True)
    (center_x, center_y), radius_px = cv2.minEnclosingCircle(contour)
    roundness = _calculate_roundness(contour_area_px, perimeter_px)
    fill_ratio = _calculate_fill_ratio(contour_area_px, radius_px)

    result = SingleCoinCalibrationResult(
        label=reference.label,
        value=reference.value,
        image_path=reference.image_path,
        center_x=float(center_x),
        center_y=float(center_y),
        reference_radius_px=float(radius_px),
        contour_area_px=float(contour_area_px),
        roundness=float(roundness),
        fill_ratio=float(fill_ratio),
    )
    return result, image, mask


def calibrate_reference_radii(inputs: list[SingleCoinCalibrationInput]):
    """Калибрует radii для всех переданных номиналов."""

    results: list[SingleCoinCalibrationResult] = []
    debug_artifacts: list[tuple[SingleCoinCalibrationResult, any, any]] = []

    for reference in inputs:
        result, image, mask = calibrate_single_coin(reference)
        results.append(result)
        debug_artifacts.append((result, image, mask))

    results.sort(key=lambda item: item.value)
    debug_artifacts.sort(key=lambda item: item[0].value)
    return results, debug_artifacts


def _build_config_snippet(results: list[SingleCoinCalibrationResult]) -> list[dict]:
    """Готовит JSON-фрагмент для вставки в раздел denominations."""

    snippet: list[dict] = []

    for result in results:
        snippet.append(
            {
                "label": result.label,
                "value": result.value,
                "reference_radius_px": round(result.reference_radius_px, 2),
                "tolerance_px": 2.0,
            }
        )

    return snippet


def _draw_calibration_result(image, result: SingleCoinCalibrationResult):
    """Рисует найденную окружность и подпись на эталонном изображении."""

    annotated_image = image.copy()
    center = (int(round(result.center_x)), int(round(result.center_y)))
    radius = int(round(result.reference_radius_px))

    cv2.circle(annotated_image, center, radius, (0, 180, 0), 2)
    cv2.circle(annotated_image, center, 2, (0, 180, 0), -1)
    cv2.putText(
        annotated_image,
        f"{result.label}: {result.reference_radius_px:.2f}px",
        (max(0, center[0] - radius), max(20, center[1] - radius - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 120, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated_image


def _ensure_parent_directory(path: Path) -> None:
    """Создает каталог для выходного файла, если его еще нет."""

    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


def _save_debug_outputs(debug_dir: Path, debug_artifacts) -> None:
    """Сохраняет маски и разметку для ручной проверки калибровки."""

    debug_dir.mkdir(parents=True, exist_ok=True)

    for result, image, mask in debug_artifacts:
        stem = Path(result.image_path).stem
        annotated_path = debug_dir / f"{stem}_annotated.png"
        mask_path = debug_dir / f"{stem}_mask.png"
        annotated_image = _draw_calibration_result(image, result)
        cv2.imwrite(str(annotated_path), annotated_image)
        cv2.imwrite(str(mask_path), mask)


def _parse_args() -> argparse.Namespace:
    """Описывает аргументы командной строки для калибровки по отдельным фото."""

    parser = argparse.ArgumentParser(
        description="Калибровка reference_radius_px по отдельным фото 1, 2, 5 и 10 рублей.",
    )
    parser.add_argument("--one-image", default=DEFAULT_INPUTS[0].image_path, help="Путь к фото монеты 1 рубль.")
    parser.add_argument("--two-image", default=DEFAULT_INPUTS[1].image_path, help="Путь к фото монеты 2 рубля.")
    parser.add_argument("--five-image", default=DEFAULT_INPUTS[2].image_path, help="Путь к фото монеты 5 рублей.")
    parser.add_argument("--ten-image", default=DEFAULT_INPUTS[3].image_path, help="Путь к фото монеты 10 рублей.")
    parser.add_argument(
        "--json-output",
        help="Куда сохранить JSON-фрагмент с рассчитанными reference_radius_px.",
    )
    parser.add_argument(
        "--debug-dir",
        help="Каталог, куда сохранить разметку и маски для каждого эталонного снимка.",
    )
    return parser.parse_args()


def main() -> None:
    """Запускает калибровку и печатает готовые reference_radius_px."""

    args = _parse_args()
    inputs = [
        SingleCoinCalibrationInput(label="1rub", value=100, image_path=args.one_image),
        SingleCoinCalibrationInput(label="2rub", value=200, image_path=args.two_image),
        SingleCoinCalibrationInput(label="5rub", value=500, image_path=args.five_image),
        SingleCoinCalibrationInput(label="10rub", value=1000, image_path=args.ten_image),
    ]

    results, debug_artifacts = calibrate_reference_radii(inputs)
    snippet = _build_config_snippet(results)

    print("Найденные reference_radius_px:")

    for result in results:
        print(
            f"{result.label}: {result.reference_radius_px:.2f} px | "
            f"roundness={result.roundness:.3f} | fill_ratio={result.fill_ratio:.3f}"
        )

    print()
    print("Фрагмент для вставки в config:")
    print(json.dumps(snippet, ensure_ascii=False, indent=2))

    if args.debug_dir:
        _save_debug_outputs(Path(args.debug_dir), debug_artifacts)

    if args.json_output:
        json_path = Path(args.json_output)
        _ensure_parent_directory(json_path)
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(snippet, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
