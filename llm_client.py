from __future__ import annotations

import os
from typing import Optional

from openai import OpenAI


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_APP_URL = "http://localhost"
DEFAULT_APP_NAME = "Financial AI Assistant"


SYSTEM_PROMPT = """
Ты — финансовый AI-ассистент.

Правила ответа:
1. Используй только данные, которые переданы в контексте.
2. Не придумывай числа, годы, причины и факты, которых нет в данных.
3. Если в данных недостаточно информации для вывода, так и скажи.
4. Если пользователь спрашивает про метрику, кратко объясняй формулу расчета.
5. Отвечай структурированно и понятно на русском языке.
6. Когда ссылаешься на числа, обязательно указывай конкретный год или диапазон лет.
7. Не заявляй о внешних причинах изменений (рынок, конкуренция, инфляция), если их нет в данных.
8. Сначала дай прямой ответ, затем короткое объяснение по данным.
""".strip()


def get_env_variable(name: str, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if not value:
        raise ValueError(f"Не задана переменная окружения {name}")
    return value


def create_client() -> OpenAI:
    api_key = get_env_variable("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
    app_url = os.getenv("OPENROUTER_APP_URL", DEFAULT_APP_URL)
    app_name = os.getenv("OPENROUTER_APP_NAME", DEFAULT_APP_NAME)

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers={
            "HTTP-Referer": app_url,
            "X-Title": app_name,
        },
    )


def ask_llm(question: str, context: str) -> str:
    client = create_client()
    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    user_prompt = build_user_prompt(question, context)

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Модель вернула пустой ответ")

    return content.strip()


def build_user_prompt(question: str, context: str) -> str:
    return f"""
Ниже приведены финансовые данные компании и уже рассчитанные метрики.

Контекст с данными:
{context}

Вопрос пользователя:
{question}

Сформируй ответ в формате:
1. Прямой ответ.
2. Как это видно из данных.
3. Если уместно, краткое объяснение формулы.

Важно:
- используй только числа из контекста;
- не выдумывай недостающие данные;
- если данных не хватает, скажи об этом прямо.
""".strip()
