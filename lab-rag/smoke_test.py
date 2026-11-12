"""Проверка и прогрев системы (загружает модели в память).

python smoke_test.py
python smoke_test.py "Кто изобрёл перцептрон?"
"""
import sys

from rag_answer_lab import rag_answer

sys.stdout.reconfigure(encoding="utf-8")

question = sys.argv[1] if len(sys.argv) > 1 else "Кто предложил метод случайного леса?"
result = rag_answer(question, 3)

print("Вопрос:", question)
print("Ответ:", result["answer"])
print("Источники:", result["sources"])
print(f"Время: {result['time']:.1f} с (первый запрос дольше — модели загружаются в память)")
