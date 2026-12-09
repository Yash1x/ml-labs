"""speech — распознавание и синтез речи для лабы 2, OpenAI-совместимый API.

    POST /v1/audio/transcriptions   faster-whisper (Whisper)         — как OpenAI STT
    POST /v1/audio/speech           F5-TTS, русский чекпоинт          — как OpenAI TTS
    GET  /v1/models, /v1/audio/voices, /health

Open WebUI подключается сюда через AUDIO_STT_* / AUDIO_TTS_* (см. webui.env).

Голоса — пары файлов в voices/: <id>.wav (5–15 с, один говорящий) + <id>.txt (точный текст записи).
Если голоса нет — берётся образец из пакета f5-tts (английский; русский текст он тоже прочитает,
но с акцентом). Свой голос: положи voices/default.wav + voices/default.txt.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE_TYPE", "int8" if WHISPER_DEVICE == "cpu" else "float16")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "ru")
TTS_DEVICE = os.getenv("TTS_DEVICE", "cuda")
TTS_REPO = os.getenv("TTS_REPO", "Misha24-10/F5-TTS_RUSSIAN")
TTS_CKPT = os.getenv("TTS_CKPT", "F5TTS_v1_Base_v2/model_last_inference.safetensors")
TTS_VOCAB = os.getenv("TTS_VOCAB", "F5TTS_v1_Base/vocab.txt")
TTS_NFE = int(os.getenv("TTS_NFE_STEP", "24"))
CHUNK_CHARS = int(os.getenv("TTS_CHUNK_CHARS", "200"))
VOICES = Path(os.getenv("VOICES_DIR", Path(__file__).parent / "voices"))

app = FastAPI(title="ml-labs speech")
_lock = threading.Lock()
_whisper = None
_tts = None


def get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
    return _whisper


def get_tts():
    global _tts
    if _tts is None:
        from huggingface_hub import hf_hub_download
        from f5_tts.api import F5TTS
        ckpt = hf_hub_download(TTS_REPO, TTS_CKPT)
        vocab = hf_hub_download(TTS_REPO, TTS_VOCAB)
        _tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab, device=TTS_DEVICE)
    return _tts


def voice_files(voice: str):
    """(wav, текст) голоса; запасной путь: voice → default → образец из пакета f5-tts."""
    for name in (voice, "default"):
        wav, txt = VOICES / f"{name}.wav", VOICES / f"{name}.txt"
        if wav.exists():
            return str(wav), txt.read_text(encoding="utf-8").strip() if txt.exists() else ""
    import f5_tts.api  # f5_tts — namespace-пакет без __file__, путь берём от модуля api
    ref = Path(f5_tts.api.__file__).parent / "infer" / "examples" / "basic" / "basic_ref_en.wav"
    return str(ref), "Some call me nature, others call me mother nature."


_MD = re.compile(r"(\*\*|__|`|#+\s|!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)|<[^>]+>)")


def numbers_to_words(text: str) -> str:
    """«1958» → «тысяча девятьсот пятьдесят восемь»: F5-TTS плохо читает цифры.
    Падеж не согласуется (num2words даёт именительный), но так разборчивее, чем цифры."""
    try:
        from num2words import num2words
    except ImportError:
        return text

    def repl(m):
        s = m.group(0).replace(",", ".")
        try:
            return num2words(float(s) if "." in s else int(s), lang="ru")
        except Exception:
            return m.group(0)

    return re.sub(r"\d+(?:[.,]\d+)?", repl, text)


def clean_text(text: str) -> str:
    text = _MD.sub(lambda m: m.group(2) or " ", text)
    text = numbers_to_words(text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str, limit: int) -> list[str]:
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?…])\s+", text):
        if len(cur) + len(sent) + 1 <= limit:
            cur = f"{cur} {sent}".strip()
        else:
            if cur:
                parts.append(cur)
            cur = sent
    if cur:
        parts.append(cur)
    return parts


@app.get("/health")
def health():
    return {"status": "ok", "whisper": WHISPER_MODEL, "tts": f"{TTS_REPO}/{TTS_CKPT}", "tts_device": TTS_DEVICE}


@app.get("/v1/models")
@app.get("/models")
def models():
    return {"object": "list", "data": [{"id": "whisper-1", "object": "model"}, {"id": "f5-tts", "object": "model"}]}


@app.get("/v1/audio/voices")
def voices():
    found = sorted(p.stem for p in VOICES.glob("*.wav"))
    return {"voices": [{"id": v, "name": v} for v in (found or ["default"])]}


@app.post("/v1/audio/transcriptions")
@app.post("/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str = Form("whisper-1"),
                         language: str | None = Form(None)):
    data = await file.read()
    if len(data) < 200:
        raise HTTPException(400, "запись слишком короткая")
    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        segments, info = get_whisper().transcribe(path, language=language or WHISPER_LANGUAGE,
                                                  beam_size=1, vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
    finally:
        os.unlink(path)
    return {"text": text, "language": info.language, "duration": info.duration}


class SpeechRequest(BaseModel):
    input: str
    model: str = "f5-tts"
    voice: str = "default"
    speed: float = 1.0
    response_format: str = "wav"


@app.post("/v1/audio/speech")
@app.post("/audio/speech")
def speech(req: SpeechRequest):
    text = clean_text(req.input)
    if not text:
        raise HTTPException(400, "пустой текст")
    ref_wav, ref_text = voice_files(req.voice)
    tts = get_tts()
    pieces, sr = [], 24000
    with _lock:  # один синтез за раз: на одной видеокарте параллель не ускоряет
        for chunk in split_sentences(text, CHUNK_CHARS):
            wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=chunk,
                                   nfe_step=TTS_NFE, speed=req.speed, remove_silence=False)
            pieces += [np.asarray(wav, dtype=np.float32), np.zeros(int(0.12 * sr), dtype=np.float32)]
    buf = io.BytesIO()
    sf.write(buf, np.concatenate(pieces), sr, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")
