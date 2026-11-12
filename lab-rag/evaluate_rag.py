"""Автоматический прогон контрольных вопросов на ТЕКУЩЕМ индексе.

Метрики:
  keyword_score  — доля ожидаемых ключевых слов в ответе (учебная метрика препода)
  Recall@K (hit) — попал ли хотя бы один чанк из нужного документа в Top-K
  MRR            — 1 / позиция первого чанка из нужного документа (0, если не найден)
  отказы         — на вопросах без ответа: корректный отказ vs галлюцинация;
                   на вопросах с ответом: ложный отказ
"""
import csv
import os
import statistics
import sys

from questions import NO_ANSWER_TESTS, TESTS
from rag_answer_lab import rag_answer

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

REFUSAL_MARKERS = [
    "контексте ответа нет",
    "ответа нет",
    "нет ответа",
    "не содержит",
    "отсутству",
    "нет информации",
    "не указан",
]

FIELDS = [
    "number", "type", "question", "expected_source", "answer",
    "keyword_score", "hit", "rr", "refused", "sources",
    "prompt_tokens", "retrieval_time", "llm_time", "time",
]


def keyword_score(answer, keywords):
    answer = answer.lower()
    if not keywords:
        return 0.0
    found = sum(1 for keyword in keywords if keyword.lower() in answer)
    return found / len(keywords)


def is_refusal(answer):
    answer = answer.lower()
    return any(marker in answer for marker in REFUSAL_MARKERS)


def reciprocal_rank(context_rows, expected_source):
    for rank, (title, _chunk, _content, _distance) in enumerate(context_rows, start=1):
        if title == expected_source:
            return 1.0 / rank
    return 0.0


def evaluate(k=5, verbose=True):
    results = []
    cases = [("answerable", t) for t in TESTS] + [("no_answer", t) for t in NO_ANSWER_TESTS]

    for number, (kind, test) in enumerate(cases, start=1):
        result = rag_answer(question=test["question"], k=k)
        answer = result["answer"]
        expected_source = test.get("expected_source")

        if kind == "answerable":
            score = keyword_score(answer, test["expected_keywords"])
            rr = reciprocal_rank(result["context"], expected_source)
            hit = 1 if rr > 0 else 0
        else:
            score, rr, hit = "", "", ""

        row = {
            "number": number,
            "type": kind,
            "question": test["question"],
            "expected_source": expected_source or "",
            "answer": answer,
            "keyword_score": score,
            "hit": hit,
            "rr": rr,
            "refused": int(is_refusal(answer)),
            "sources": result["sources"],
            "prompt_tokens": result["prompt_tokens"],
            "retrieval_time": round(result["retrieval_time"], 3),
            "llm_time": round(result["llm_time"], 3),
            "time": round(result["time"], 3),
        }
        results.append(row)

        if verbose:
            print("=" * 70)
            print(f"[K={k}] Вопрос {number} ({kind}): {test['question']}")
            print(f"Ответ: {answer[:300]}")
            print(f"score={score} hit={hit} refused={row['refused']} "
                  f"time={row['time']:.2f}s tokens={row['prompt_tokens']}")

    return results


def summarize(results):
    ans = [r for r in results if r["type"] == "answerable"]
    no = [r for r in results if r["type"] == "no_answer"]
    return {
        "avg_keyword_score": round(statistics.mean(r["keyword_score"] for r in ans), 3),
        "recall_at_k": round(statistics.mean(r["hit"] for r in ans), 3),
        "mrr": round(statistics.mean(r["rr"] for r in ans), 3),
        "false_refusals": int(sum(r["refused"] for r in ans)),
        "correct_refusals": int(sum(r["refused"] for r in no)),
        "hallucinations": int(sum(1 - r["refused"] for r in no)),
        "no_answer_total": len(no),
        "avg_time": round(statistics.mean(r["time"] for r in results), 2),
        "avg_retrieval_time": round(statistics.mean(r["retrieval_time"] for r in results), 3),
        "avg_llm_time": round(statistics.mean(r["llm_time"] for r in results), 2),
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in results)),
    }


def save_csv(results, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    # python evaluate_rag.py        -> Top-K = 1, 3, 5, 10 (как у преподавателя)
    # python evaluate_rag.py 3      -> только Top-K = 3 (быстрая демонстрация, ~1.5 мин)
    ks = [int(arg) for arg in sys.argv[1:]] or [1, 3, 5, 10]
    for k in ks:
        print("\n" + "#" * 70 + f"\nTOP-K = {k}\n" + "#" * 70)
        results = evaluate(k=k)
        summary = summarize(results)
        print("\n=== ИТОГО ===")
        for key, value in summary.items():
            print(f"{key}: {value}")
        save_csv(results, os.path.join(RESULTS_DIR, f"rag_results_k{k}.csv"))
