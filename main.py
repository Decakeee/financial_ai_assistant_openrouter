from __future__ import annotations

import argparse
import sys
from pathlib import Path

from financial_analysis import (
    answer_with_rules,
    build_prompt_context,
    calculate_metrics,
    load_financial_data,
)
from llm_client import ask_llm


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-ассистент для анализа финансовых показателей компании"
    )
    parser.add_argument(
        "--file",
        default="financial_data.csv",
        help="Путь к CSV-файлу с финансовыми данными",
    )
    return parser.parse_args()


def get_user_question() -> str:
    return input("Введите вопрос: ").strip()


def is_exit_command(question: str) -> bool:
    exit_commands = {"exit", "quit", "q", "выход"}
    return question.lower() in exit_commands


def answer_question(question: str, metrics_df) -> str:
    direct_answer = answer_with_rules(question, metrics_df)
    if direct_answer:
        return direct_answer

    context = build_prompt_context(metrics_df)
    return ask_llm(question, context)


def run_cli(file_path: str) -> None:
    metrics_df = calculate_metrics(load_financial_data(file_path))

    print("Финансовый AI-ассистент запущен.")
    print("Задайте вопрос по данным компании или введите 'exit' для выхода.\n")

    while True:
        question = get_user_question()

        if not question:
            print("Пожалуйста, введите непустой вопрос.\n")
            continue

        if is_exit_command(question):
            print("Работа завершена.")
            break

        try:
            answer = answer_question(question, metrics_df)
            print(f"\nОтвет:\n{answer}\n")
        except Exception as error:
            print(f"\nОшибка: {error}\n")


if __name__ == "__main__":
    arguments = parse_arguments()
    file_path = Path(arguments.file)

    if not file_path.exists():
        print(f"Файл не найден: {file_path}")
        sys.exit(1)

    run_cli(str(file_path))
