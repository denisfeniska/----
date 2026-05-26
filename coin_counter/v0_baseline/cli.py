"""CLI для запуска базовой версии из командной строки."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2

from .pipeline import run_pipeline
from .visualize import draw_detected_coins


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "v0_baseline" / "calibration.example.json"
)


def _format_money(value_in_kopecks: int) -> str:
    """Переводит сумму в копейках в человекочитаемую строку."""

    rubles, kopecks = divmod(value_in_kopecks, 100)

    if rubles and kopecks:
        return f"{rubles} rub {kopecks} kop"

    if rubles:
        return f"{rubles} rub"

    return f"{kopecks} kop"


def _ensure_parent_directory(path: Path) -> None:
    """Создает родительскую директорию перед сохранением файлов результата."""

    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


def _print_summary(result) -> None:
    """Печатает в консоль короткую сводку по обработанному изображению."""

    detected_count = len(result.detected_coins)
    classified_count = sum(1 for coin in result.detected_coins if coin.value is not None)

    print(f"Найдено кандидатов: {detected_count}")
    print(f"Уверенно распознано монет: {classified_count}")
    print(f"Неопознанных объектов: {result.unknown_count}")

    if result.exact_total_available:
        print(f"Итоговая сумма: {_format_money(result.known_total_value)} ({result.known_total_value} коп.)")
    else:
        print("Точная сумма недоступна: часть объектов осталась неопределенной.")
        print(
            "Сумма по уверенно распознанным монетам: "
            f"{_format_money(result.known_total_value)} ({result.known_total_value} коп.)"
        )


def _parse_args() -> argparse.Namespace:
    """Описывает аргументы командной строки."""

    parser = argparse.ArgumentParser(
        description="Базовая версия определения суммарного номинала монет по фотографии.",
    )
    parser.add_argument("--image", required=True, help="Путь к входному изображению.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Путь к JSON-конфигу с параметрами детекции и калибровкой радиусов.",
    )
    parser.add_argument(
        "--annotated-output",
        help="Куда сохранить изображение с разметкой найденных монет.",
    )
    parser.add_argument(
        "--edges-output",
        help="Куда сохранить карту границ после Canny.",
    )
    parser.add_argument(
        "--json-output",
        help="Куда сохранить результат в JSON-формате.",
    )
    return parser.parse_args()


def main() -> None:
    """Запускает пайплайн, печатает итог и при необходимости сохраняет артефакты."""

    args = _parse_args()
    output = run_pipeline(args.image, args.config)
    _print_summary(output.result)

    if args.annotated_output:
        annotated_path = Path(args.annotated_output)
        _ensure_parent_directory(annotated_path)
        annotated_image = draw_detected_coins(output.original_image, output.result.detected_coins)
        cv2.imwrite(str(annotated_path), annotated_image)

    if args.edges_output:
        edges_path = Path(args.edges_output)
        _ensure_parent_directory(edges_path)
        cv2.imwrite(str(edges_path), output.edges_image)

    if args.json_output:
        json_path = Path(args.json_output)
        _ensure_parent_directory(json_path)

        # В JSON сохраняем только чистые данные результата без массивов изображений.
        with json_path.open("w", encoding="utf-8") as file:
            json.dump(asdict(output.result), file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
