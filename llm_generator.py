"""
LLM-АГЕНТ-ГЕНЕРАТОР (Claude).
В отличие от слепого перебора, агент РАССУЖДАЕТ: придумывает экономическую
гипотезу про рынок и сам переводит её в наш DSL-сигнал {feature, op, threshold}.

Structured output гарантирует, что ответ — строго в нашем формате, а не свободный текст.
"""
import os
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel
import anthropic

load_dotenv()  # подхватывает ключ из файла .env

# --- какие признаки агенту разрешено использовать (наши, из features.py) ---
ALLOWED = ["return_1d", "momentum_10", "price_vs_ma30"]

# --- форма ответа: агент ОБЯЗАН вернуть именно это (structured output) ---
class Hypothesis(BaseModel):
    rationale: str                                        # экономическое обоснование (зачем)
    feature: Literal["return_1d", "momentum_10", "price_vs_ma30"]
    op: Literal[">", "<"]
    threshold: float

class Hypotheses(BaseModel):
    hypotheses: List[Hypothesis]

SYSTEM = """Ты — квант-исследователь в систематическом хедж-фонде.
Твоя задача: предлагать ФАЛЬСИФИЦИРУЕМЫЕ гипотезы о механизмах рынка биткоина
(дневные свечи BTC/USDT), каждую — в виде торгового сигнала на нашем DSL.

Доступные признаки (только эти):
- return_1d:     дневная доходность, доля (напр. 0.02 = +2% за день). Диапазон порога ~[-0.06, 0.06].
- momentum_10:   доходность за 10 дней, доля. Диапазон порога ~[-0.15, 0.15].
- price_vs_ma30: насколько цена выше/ниже 30-дневной средней, доля. Диапазон ~[-0.15, 0.15].

Сигнал = {feature, op (">" или "<"), threshold}. Смысл: "быть в рынке (купить), когда feature op threshold".

Требования:
- Каждая гипотеза должна опираться на конкретный механизм (моментум/стадность, разворот после
  перепроданности, следование тренду и т.п.), а не на случайность.
- В поле rationale кратко (1-2 предложения) объясни ЭКОНОМИЧЕСКУЮ логику.
- Предлагай РАЗНЫЕ идеи (разные признаки и направления), а не вариации одной.
- Будь скептичен: это кандидаты на проверку, а не готовые истины."""

def generate(n: int = 5, memory_note: str = None) -> List[Hypothesis]:
    """
    Просит у Claude n гипотез и возвращает их как список объектов.
    memory_note (необязательно): текст про прошлый опыт — что уже пробовали и провалили.
    """
    client = anthropic.Anthropic()  # ключ берётся из окружения (.env)

    user_msg = f"Предложи {n} разных фальсифицируемых гипотез про BTC."
    if memory_note:
        user_msg += (
            "\n\nВот что уже проверено и какие были результаты "
            "(is = Sharpe в выборке, oos = Sharpe вне выборки; выживает только если оба > 0.5):\n"
            + memory_note +
            "\n\nНе повторяй уже проверенные пороги. Предложи ДРУГИЕ идеи или другие пороги. "
            "В rationale объясни, почему прошлые подходы могли провалиться и какой НОВЫЙ угол ты пробуешь."
        )

    resp = client.messages.parse(
        model="claude-opus-4-8",
        max_tokens=4000,
        system=SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
        output_format=Hypotheses,
    )
    # сколько токенов потратили (полезно следить за расходом)
    u = resp.usage
    print(f"[потрачено токенов: вход {u.input_tokens}, выход {u.output_tokens}]\n")
    return resp.parsed_output.hypotheses

def main():
    # дружелюбная проверка ключа
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key or key.startswith("сюда"):
        print("Ключ не задан. Открой файл .env и впиши свой ключ Anthropic после '='.")
        return

    try:
        hyps = generate(5)
    except anthropic.AuthenticationError:
        print("Ключ неверный. Проверь .env — там должен быть рабочий ключ Anthropic.")
        return

    print("=== Гипотезы от LLM-агента ===\n")
    for i, h in enumerate(hyps, 1):
        signal = {"feature": h.feature, "op": h.op, "threshold": h.threshold}
        print(f"{i}. {h.rationale}")
        print(f"   -> сигнал: {signal}\n")

if __name__ == "__main__":
    main()
