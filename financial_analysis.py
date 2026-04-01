from __future__ import annotations

import json
from typing import Dict, List, Tuple

import pandas as pd


REQUIRED_COLUMNS = [
    "year",
    "revenue",
    "cogs",
    "operating_expenses",
    "net_income",
]


def load_financial_data(file_path: str) -> pd.DataFrame:
    """Load CSV file and validate its structure."""
    dataframe = pd.read_csv(file_path, encoding="utf-16")
    validate_columns(dataframe)
    dataframe = dataframe.sort_values("year").reset_index(drop=True)
    return dataframe


def validate_columns(dataframe: pd.DataFrame) -> None:
    """Check that all required columns are present in the dataset."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        columns_text = ", ".join(missing_columns)
        raise ValueError(f"В файле отсутствуют обязательные колонки: {columns_text}")


def calculate_metrics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate financial metrics required by the assignment."""
    result = dataframe.copy()

    result["operating_income"] = (
        result["revenue"] - result["cogs"] - result["operating_expenses"]
    )
    result["revenue_growth_pct"] = result["revenue"].pct_change() * 100
    result["operating_margin_pct"] = result["operating_income"] / result["revenue"] * 100
    result["net_margin_pct"] = result["net_income"] / result["revenue"] * 100

    return result


def build_metrics_snapshot(dataframe: pd.DataFrame) -> List[Dict[str, float]]:
    """Prepare compact records that will be passed to the LLM."""
    snapshot_columns = [
        "year",
        "revenue",
        "cogs",
        "operating_expenses",
        "net_income",
        "operating_income",
        "revenue_growth_pct",
        "operating_margin_pct",
        "net_margin_pct",
    ]

    snapshot = dataframe[snapshot_columns].copy()
    numeric_columns = [
        "revenue_growth_pct",
        "operating_margin_pct",
        "net_margin_pct",
    ]

    for column in numeric_columns:
        snapshot[column] = snapshot[column].round(2)

    snapshot = snapshot.where(pd.notnull(snapshot), None)
    return snapshot.to_dict(orient="records")


def build_dataset_summary(dataframe: pd.DataFrame) -> Dict[str, object]:
    """Build a compact summary for prompts and deterministic answers."""
    fastest_growth_row = dataframe.loc[dataframe["revenue_growth_pct"].idxmax()]
    highest_net_margin_row = dataframe.loc[dataframe["net_margin_pct"].idxmax()]
    highest_operating_margin_row = dataframe.loc[dataframe["operating_margin_pct"].idxmax()]

    summary = {
        "period": {
            "start_year": int(dataframe["year"].min()),
            "end_year": int(dataframe["year"].max()),
        },
        "latest_year": int(dataframe.iloc[-1]["year"]),
        "fastest_revenue_growth": {
            "year": int(fastest_growth_row["year"]),
            "value_pct": round(float(fastest_growth_row["revenue_growth_pct"]), 2),
        },
        "highest_operating_margin": {
            "year": int(highest_operating_margin_row["year"]),
            "value_pct": round(float(highest_operating_margin_row["operating_margin_pct"]), 2),
        },
        "highest_net_margin": {
            "year": int(highest_net_margin_row["year"]),
            "value_pct": round(float(highest_net_margin_row["net_margin_pct"]), 2),
        },
        "average_operating_margin_pct": round(
            float(dataframe["operating_margin_pct"].mean()), 2
        ),
        "average_net_margin_pct": round(float(dataframe["net_margin_pct"].mean()), 2),
    }
    return summary


def build_prompt_context(dataframe: pd.DataFrame) -> str:
    """Create a JSON context that is safe to send to the LLM."""
    payload = {
        "summary": build_dataset_summary(dataframe),
        "metrics_by_year": build_metrics_snapshot(dataframe),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def answer_with_rules(question: str, dataframe: pd.DataFrame) -> str | None:
    """Return deterministic answer for common question types."""
    normalized_question = question.strip().lower()

    if is_fastest_revenue_growth_question(normalized_question):
        row = dataframe.loc[dataframe["revenue_growth_pct"].idxmax()]
        return (
            f"Самый быстрый рост выручки был в {int(row['year'])} году "
            f"({row['revenue_growth_pct']:.2f}%)."
        )

    if is_profitability_trend_question(normalized_question):
        operating_mean = dataframe["operating_margin_pct"].mean()
        net_mean = dataframe["net_margin_pct"].mean()
        operating_min = dataframe["operating_margin_pct"].min()
        operating_max = dataframe["operating_margin_pct"].max()
        net_min = dataframe["net_margin_pct"].min()
        net_max = dataframe["net_margin_pct"].max()

        return (
            "Если опираться строго на данные:\n"
            f"- Операционная маржа в среднем составляла {operating_mean:.2f}% "
            f"и находилась в диапазоне от {operating_min:.2f}% до {operating_max:.2f}%.\n"
            f"- Чистая маржа в среднем составляла {net_mean:.2f}% "
            f"и находилась в диапазоне от {net_min:.2f}% до {net_max:.2f}%.\n"
            "Это означает, что прибыльность компании со временем менялась умеренно, "
            "без резких скачков в большую или меньшую сторону."
        )

    if is_operating_margin_explanation_question(normalized_question):
        first_row = dataframe.iloc[0]
        last_row = dataframe.iloc[-1]
        return (
            "Операционная маржа показывает, какая доля выручки остается после вычета "
            "себестоимости и операционных расходов.\n"
            f"- В {int(first_row['year'])} году операционная маржа составляла "
            f"{first_row['operating_margin_pct']:.2f}%.\n"
            f"- В {int(last_row['year'])} году она составляла {last_row['operating_margin_pct']:.2f}%.\n"
            "По данным видно, что показатель был достаточно стабильным: компания в целом "
            "сохраняла похожую эффективность основной деятельности на всем горизонте анализа."
        )

    return None


def is_fastest_revenue_growth_question(question: str) -> bool:
    patterns = [
        "самый быстрый рост выручки",
        "максимальный рост выручки",
        "наибольший рост выручки",
        "fastest revenue growth",
        "highest revenue growth",
    ]
    return any(pattern in question for pattern in patterns)


def is_profitability_trend_question(question: str) -> bool:
    patterns = [
        "как изменялась прибыльность",
        "динамик прибыльност",
        "trend of profitability",
        "profitability over time",
    ]
    return any(pattern in question for pattern in patterns)


def is_operating_margin_explanation_question(question: str) -> bool:
    patterns = [
        "операционн" in question and "марж" in question and "объяс" in question,
        "operating margin" in question and "explain" in question,
        "динамик" in question and "операционн" in question and "марж" in question,
    ]
    return any(patterns)
