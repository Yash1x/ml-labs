import csv
import statistics

from rag_answer_lab import rag_answer


TESTS = [
    {
        "question": "Что такое переобучение модели?",
        "expected_keywords": [
            "обуч",
            "обобщ",
        ],
    },
    {
        "question": "Для чего используется разделение данных на обучающую и тестовую выборки?",
        "expected_keywords": [
            "обуч",
            "тест",
        ],
    },
    {
        "question": "Что такое градиентный спуск?",
        "expected_keywords": [
            "градиент",
        ],
    },

    # Добавьте свои вопросы:
    #
    # {
    #     "question": "...",
    #     "expected_keywords": ["...", "..."],
    # },
]


def keyword_score(answer, keywords):
    """
    Очень простая учебная метрика.
    Возвращает долю ключевых слов, найденных в ответе.
    """
    answer = answer.lower()

    if not keywords:
        return 0.0

    found = sum(
        1 for keyword in keywords
        if keyword.lower() in answer
    )

    return found / len(keywords)


def evaluate(k=5):
    results = []

    for number, test in enumerate(TESTS, start=1):
        result = rag_answer(
            question=test["question"],
            k=k,
        )

        score = keyword_score(
            result["answer"],
            test["expected_keywords"],
        )

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": score,
            "time": result["time"],
        }

        results.append(row)

        print("=" * 70)
        print(f"Вопрос {number}: {test['question']}")
        print(f"Ответ: {result['answer']}")
        print(f"Score: {score:.2f}")
        print(f"Time: {result['time']:.2f} sec")

    return results


def save_csv(results, filename="rag_results.csv"):
    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "number",
                "question",
                "answer",
                "score",
                "time",
            ],
        )

        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    for k in [1, 3, 5, 10]:
        print("\n\n")
        print("#" * 70)
        print(f"TOP-K = {k}")
        print("#" * 70)

        results = evaluate(k=k)

        avg_score = statistics.mean(
            item["score"] for item in results
        )
        avg_time = statistics.mean(
            item["time"] for item in results
        )

        print("\n=== ИТОГО ===")
        print(f"Top-K: {k}")
        print(f"Средний score: {avg_score:.2f}")
        print(f"Среднее время: {avg_time:.2f} sec")

        save_csv(
            results,
            filename=f"rag_results_k{k}.csv",
        )
