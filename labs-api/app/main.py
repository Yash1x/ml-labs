"""labs-api — все лабораторные как OpenAI-совместимые «модели».

Open WebUI подключается сюда как к обычному OpenAI API (OPENAI_API_BASE_URLS)
и показывает каждую лабу как отдельную модель:

    GET  /v1/models              — список лаб
    POST /v1/chat/completions    — вопрос в лабу (stream и обычный режим)

Подключены:
    lab-rag     — RAG по документам (код из ../lab-rag/rag_answer_lab.py)
    lab-voice   — тот же RAG, но короткий ответ для озвучки (голос: Whisper → RAG → F5-TTS в Open WebUI)
    lab-vision  — YOLO11n + ответ на вопрос по картинке (vision.py)
    lab-avatar  — короткий RAG-ответ → F5-TTS (голос) → Wav2Lip (губы) → видео в чате (сервис speech)
"""
import base64
import io
import json
import os
import sys
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

sys.path.insert(0, os.getenv("LAB_RAG_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "lab-rag")))
from rag_answer_lab import (CHAT_MODEL, OLLAMA_URL, REFUSAL_TEXT, ask_ollama,  # noqa: E402
                            chat_options, rag_answer, retrieve_context)

import requests  # noqa: E402
from PIL import Image  # noqa: E402

import vision  # noqa: E402

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
SPEECH_URL = os.getenv("SPEECH_URL", "http://speech:9000")
SPEECH_PUBLIC_URL = os.getenv("SPEECH_PUBLIC_URL", "http://localhost:9000")

MODELS = {
    "lab-rag": "Лаба 1 · RAG",
    "lab-voice": "Лаба 2 · Голос",
    "lab-vision": "Лаба 3 · Зрение",
    "lab-avatar": "Лаба 4 · Аватар",
}

app = FastAPI(title="ml-labs API")


# ---------------------------------------------------------------- utils

def last_user_text(messages):
    """Текст последнего сообщения пользователя (content — строка или список частей)."""
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return " ".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            ).strip()
    return ""


def format_rag_answer(result):
    """Ответ + источники + найденные фрагменты (раскрывающийся блок) в Markdown."""
    lines = [result["answer"], "", "**Источники:**"]
    for i, (title, chunk, _content, distance) in enumerate(result["context"], start=1):
        lines.append(f"{i}. {title}, фрагмент {chunk} — расстояние {distance:.3f}")

    lines += ["", "<details>", f"<summary>Найденные фрагменты (Top-{len(result['context'])})</summary>", ""]
    for title, chunk, content, distance in result["context"]:
        snippet = content[:600].replace("\n", " ")
        lines += [f"**{title}, фрагмент {chunk}** (расстояние {distance:.3f})", "", f"> {snippet}…", ""]
    lines.append("</details>")

    lines += [
        "",
        f"_Время: {result['time']:.1f} с (поиск {result['retrieval_time']:.2f} с, "
        f"модель {result['llm_time']:.1f} с), токенов в промпте: {result['prompt_tokens']}_",
    ]
    return "\n".join(lines)


def last_user_image(messages):
    """Последняя картинка пользователя: часть content вида image_url с data-URI."""
    for message in reversed(messages or []):
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
                if url.startswith("data:"):
                    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    return None


def vision_answer(img, question):
    dets = vision.detect(img)
    counts = vision.counts_of(dets)
    question = question or "Что на этой картинке? Если есть животные, скажи сколько."
    facts = "\n".join(f"- {vision.COCO_RU[c][0]}: {n}" for c, n in counts.most_common()) or "- (ничего)"
    answer, source = vision.plain_answer(counts), "шаблон"
    if counts:
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json={
                "model": CHAT_MODEL, "stream": False, "think": False, "options": chat_options(),
                "messages": [
                    {"role": "system", "content": (
                        "Тебе дан точный список объектов на фото, собранный детектором. Ответь на вопрос "
                        "пользователя одним коротким предложением по-русски. Повтори количества как есть, "
                        "ничего не прибавляй и не пропускай, не упоминай объекты, которых нет в списке.")},
                    {"role": "user", "content": f"Вопрос: {question}\nОбъекты:\n{facts}"},
                ]}, timeout=120)
            r.raise_for_status()
            llm = r.json()["message"]["content"].strip()
            if vision.acceptable(llm, counts):
                answer, source = llm, "qwen, проверено по детекциям"
        except Exception:
            pass
    badges = " ".join(f"`{n} × {vision.COCO_RU[c][0]}`" for c, n in counts.most_common())
    lines = [answer, "", badges or "_объектов не найдено_", "",
             f"![детекции]({vision.draw(img, dets)})", "",
             f"_Детектор YOLO11n: {len(dets)} объектов (порог уверенности {vision.CONF_THRES}); ответ: {source}._"]
    return "\n".join(lines)


def voice_answer(question):
    """RAG для озвучки: те же найденные фрагменты, но ответ 1–3 предложения, без разметки и списков."""
    rows = retrieve_context(question, k=RAG_TOP_K)
    context = "\n\n".join(content for _t, _c, content, _d in rows)
    system = ("Ты голосовой ассистент. Отвечай по-русски только по контексту, 1–3 коротких предложения, "
              "без списков, без разметки, без ссылок — ответ будет зачитан вслух. Сразу называй факт. "
              f"Если ответа в контексте нет, скажи: «{REFUSAL_TEXT}»")
    answer, _tokens = ask_ollama(system, f"Контекст:\n{context}\n\nВопрос: {question}")
    return answer


def avatar_answer(question):
    """Лаба 4: короткий ответ (как в голосовой лабе) → говорящее видео.
    speech сам освобождает видеопамять: выгружает qwen, синтезирует голос, рисует губы."""
    t0 = time.perf_counter()
    text = voice_answer(question)
    t_llm = time.perf_counter() - t0
    r = requests.post(f"{SPEECH_URL}/v1/avatar", json={"input": text}, timeout=900)
    if r.status_code != 200:
        raise RuntimeError(f"speech: HTTP {r.status_code} {r.text[:300]}")
    v = r.json()
    return "\n".join([
        f"<video>{SPEECH_PUBLIC_URL}{v['url']}</video>",
        "",
        text,
        "",
        f"_qwen {t_llm:.1f} с → голос F5-TTS {v['tts_seconds']} с → губы Wav2Lip {v['lipsync_seconds']} с; "
        f"видео {v['seconds']:.1f} с, {v['size']}, {v['frames']} кадров (25 fps)._",
    ])


async def run_lab(model, messages):
    question = last_user_text(messages)

    if model == "lab-voice":
        if not question:
            return "Скажи что-нибудь или напиши вопрос."
        try:
            return await run_in_threadpool(voice_answer, question)
        except Exception as exc:
            return f"Ошибка: {exc}"

    if model == "lab-avatar":
        if not question:
            return "Задай вопрос по материалам курса — аватар ответит видео со своим голосом."
        try:
            return await run_in_threadpool(avatar_answer, question)
        except Exception as exc:
            return f"⚠️ Ошибка аватара: {exc}"

    if model == "lab-vision":
        try:
            img = last_user_image(messages)
        except Exception:   # битый или неподдерживаемый файл
            img = None
        if img is None:
            return "Прикрепи картинку (скрепка слева от поля ввода) и задай вопрос, например «сколько котят?»."
        try:
            return await run_in_threadpool(vision_answer, img, question)
        except Exception as exc:
            return f"⚠️ Ошибка зрения: {exc}"

    if not question:
        return "Напиши вопрос текстом."

    if model == "lab-rag":
        try:
            result = await run_in_threadpool(rag_answer, question, RAG_TOP_K)
        except Exception as exc:  # Ollama/БД недоступны — показываем причину в чате
            return f"⚠️ Ошибка RAG: {exc}"
        return format_rag_answer(result)

    raise HTTPException(status_code=404, detail=f"Неизвестная лаба: {model}")


def completion_chunk(cid, model, delta, finish_reason=None):
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


# ---------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {"ok": True, "models": list(MODELS)}


@app.get("/v1/models")
@app.get("/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": 0, "owned_by": "ml-labs", "name": name}
            for mid, name in MODELS.items()
        ],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = body.get("model", "")
    if model not in MODELS:
        raise HTTPException(status_code=404, detail=f"Неизвестная лаба: {model}")

    text = await run_lab(model, body.get("messages", []))
    cid = f"chatcmpl-{uuid.uuid4().hex}"

    if body.get("stream"):
        def events():
            for delta, finish in (
                ({"role": "assistant"}, None),
                ({"content": text}, None),
                ({}, "stop"),
            ):
                yield f"data: {json.dumps(completion_chunk(cid, model, delta, finish), ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
