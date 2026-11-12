"""Полный прогон экспериментов: chunk_size, overlap, Top-K.

Для каждой пары (chunk_size, overlap) база переиндексируется заново,
затем на ней прогоняются все нужные Top-K.

Результаты:
  results/runs/cs{chunk}_ov{overlap}_k{K}.csv — ответы по каждому вопросу
  results/summary.csv                          — сводная таблица
  results/summary.md                           — та же таблица в Markdown для отчёта

Запуск: python run_experiments.py
"""
import csv
import json
import os
import sys
import time
from collections import OrderedDict

from create_rag_lab import index_folder
from evaluate_rag import RESULTS_DIR, evaluate, save_csv, summarize

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

# (эксперимент, chunk_size, overlap, top_k)
EXPERIMENTS = [
    ("1. chunk_size", 400, 200, 5),
    ("1. chunk_size", 800, 200, 5),
    ("1. chunk_size", 1200, 200, 5),
    ("2. overlap", 800, 50, 5),
    ("2. overlap", 800, 100, 5),
    ("2. overlap", 800, 200, 5),
    ("3. top_k", 800, 200, 1),
    ("3. top_k", 800, 200, 3),
    ("3. top_k", 800, 200, 5),
    ("3. top_k", 800, 200, 10),
    ("форма из задания", 400, 50, 1),
    ("форма из задания", 400, 50, 3),
    ("форма из задания", 800, 200, 5),
    ("форма из задания", 1200, 200, 10),
]

DEMO_CONFIG = (800, 200)  # конфигурация, в которой база остаётся после прогона

SUMMARY_FIELDS = [
    "experiment", "chunk_size", "overlap", "top_k", "n_chunks", "index_time",
    "avg_keyword_score", "recall_at_k", "mrr",
    "false_refusals", "correct_refusals", "hallucinations", "no_answer_total",
    "avg_time", "avg_retrieval_time", "avg_llm_time", "avg_prompt_tokens",
]


META_PATH = os.path.join(RESULTS_DIR, "index_meta.json")


def run_path(cs, ov, k):
    return os.path.join(RESULTS_DIR, "runs", f"cs{cs}_ov{ov}_k{k}.csv")


def load_meta():
    if os.path.exists(META_PATH):
        with open(META_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_meta(meta):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_csv(path):
    """Читает уже посчитанный прогон (продолжение после сбоя)."""
    numeric = {"keyword_score", "hit", "rr", "refused", "prompt_tokens",
               "retrieval_time", "llm_time", "time"}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    for row in rows:
        for key in numeric:
            if row[key] != "":
                row[key] = float(row[key])
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    # группируем прогоны по индексу, чтобы переиндексировать каждую конфигурацию один раз
    by_index = OrderedDict()
    for _name, cs, ov, k in EXPERIMENTS:
        by_index.setdefault((cs, ov), [])
        if k not in by_index[(cs, ov)]:
            by_index[(cs, ov)].append(k)

    cache = {}
    meta = load_meta()
    for (cs, ov), ks in by_index.items():
        todo = [k for k in ks if not os.path.exists(run_path(cs, ov, k))]
        if todo:
            print(f"\n{'#' * 70}\nИНДЕКСАЦИЯ chunk_size={cs}, overlap={ov}\n{'#' * 70}", flush=True)
            started = time.perf_counter()
            n_chunks = index_folder(DOCS_DIR, cs, ov)
            meta[f"{cs}_{ov}"] = {"n_chunks": n_chunks,
                                  "index_time": round(time.perf_counter() - started, 1)}
            save_meta(meta)

        for k in ks:
            path = run_path(cs, ov, k)
            if os.path.exists(path):
                print(f"--- cs={cs} ov={ov} K={k}: уже посчитан, беру из {os.path.basename(path)}")
                results = load_csv(path)
            else:
                print(f"\n--- прогон cs={cs} ov={ov} K={k} ---", flush=True)
                results = evaluate(k=k, verbose=False)
                save_csv(results, path)
            summary = summarize(results)
            summary.update(meta.get(f"{cs}_{ov}", {"n_chunks": "", "index_time": ""}))
            cache[(cs, ov, k)] = summary
            print(summary, flush=True)

    rows = []
    for name, cs, ov, k in EXPERIMENTS:
        rows.append({"experiment": name, "chunk_size": cs, "overlap": ov, "top_k": k,
                     **cache[(cs, ov, k)]})

    with open(os.path.join(RESULTS_DIR, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    md_cols = ["experiment", "chunk_size", "overlap", "top_k", "n_chunks",
               "avg_keyword_score", "recall_at_k", "mrr", "correct_refusals",
               "hallucinations", "false_refusals", "avg_time", "avg_prompt_tokens"]
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(md_cols) + " |\n")
        f.write("|" + "---|" * len(md_cols) + "\n")
        for row in rows:
            f.write("| " + " | ".join(str(row[c]) for c in md_cols) + " |\n")

    print(f"\nПереиндексация в демо-конфигурацию {DEMO_CONFIG}")
    index_folder(DOCS_DIR, *DEMO_CONFIG)
    print("\nГотово: results/summary.csv, results/summary.md, results/runs/*.csv")


if __name__ == "__main__":
    main()
