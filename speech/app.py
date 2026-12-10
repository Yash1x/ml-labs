"""speech — распознавание и синтез речи для лабы 2, OpenAI-совместимый API.

    POST /v1/audio/transcriptions   faster-whisper (Whisper)         — как OpenAI STT
    POST /v1/audio/speech           F5-TTS, русский чекпоинт          — как OpenAI TTS
    POST /v1/avatar                 лаба 4: текст → F5-TTS → Wav2Lip → MP4 (см. avatar.py)
    GET  /media/<file>.mp4          готовые видео аватара
    GET  /v1/models, /v1/audio/voices, /health

Видеопамять (ноутбук, 4 ГБ): qwen (Ollama) занимает ~3,7 ГБ, поэтому GPU делится по очереди.
Перед синтезом речи/видео сервис выгружает модели из Ollama (keep_alive=0), переносит F5-TTS
и Wav2Lip на GPU, а после ответа возвращает их в оперативную память и чистит кэш CUDA.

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
from fastapi.responses import FileResponse, Response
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
OLLAMA_URL = os.getenv("OLLAMA_URL", "")          # чтобы освобождать GPU перед синтезом
GPU_OFFLOAD = os.getenv("GPU_OFFLOAD", "1") == "1"  # 1 — держать модели в ОЗУ между запросами
MEDIA = Path(os.getenv("MEDIA_DIR", "/root/.cache/avatar/media"))
MEDIA_KEEP = int(os.getenv("MEDIA_KEEP", "30"))   # сколько последних видео хранить

app = FastAPI(title="ml-labs speech")
_lock = threading.Lock()
_whisper = None
_tts = None
_w2l = None
_face = None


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
        free_ollama()
        _tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=ckpt, vocab_file=vocab, device=TTS_DEVICE)
        _tts.target_device = TTS_DEVICE
        offload()
    return _tts


def free_ollama():
    """Выгрузить модели Ollama из видеопамяти (на 4 ГБ qwen и F5-TTS вместе не помещаются)."""
    if not (OLLAMA_URL and TTS_DEVICE.startswith("cuda")):
        return
    import requests
    try:
        for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", []):
            if m.get("size_vram", 0) > 0:
                requests.post(f"{OLLAMA_URL}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30)
    except Exception as exc:  # Ollama недоступна — просто пробуем дальше
        print("free_ollama:", exc, flush=True)


def to_device(dev: str):
    if _tts is not None:
        _tts.ema_model.to(dev)
        _tts.vocoder.to(dev)
        _tts.device = dev
    if _w2l is not None:
        _w2l.to(dev)


def onload():
    """Взять видеокарту: выгрузить qwen, перенести наши модели на GPU."""
    if TTS_DEVICE.startswith("cuda"):
        free_ollama()
        to_device(TTS_DEVICE)


def offload():
    """Отдать видеокарту: модели в ОЗУ, кэш CUDA очистить."""
    if GPU_OFFLOAD and TTS_DEVICE.startswith("cuda"):
        import torch
        to_device("cpu")
        torch.cuda.empty_cache()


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


def prepare_voice():
    """Если есть сырая запись голоса (media/voice_raw.*) и нет voices/default.wav — сделать его:
    моно 24 кГц, тишина по краям обрезана, не длиннее 12 с (F5-TTS лучше всего с 5–12 с)."""
    target = VOICES / "default.wav"
    raw = sorted(Path(os.getenv("VOICE_RAW_DIR", "/app/media")).glob("voice_raw.*"))
    if target.exists() or not raw:
        return
    import subprocess
    VOICES.mkdir(parents=True, exist_ok=True)
    trim = "silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw[0]), "-af", trim, "-ac", "1", "-ar", "24000",
                    "-t", "12", str(target)], check=True)
    print("голос подготовлен:", target, flush=True)


@app.on_event("startup")
def _startup():
    try:
        prepare_voice()
    except Exception as exc:
        print("prepare_voice:", exc, flush=True)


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
    with _lock:  # один синтез за раз: на одной видеокарте параллель не ускоряет
        wav, sr = synthesize(text, req.voice, req.speed)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return Response(buf.getvalue(), media_type="audio/wav")


def synthesize(text: str, voice: str = "default", speed: float = 1.0):
    """Текст (уже очищенный) → (wav float32, 24000). Вызывать под _lock."""
    ref_wav, ref_text = voice_files(voice)
    tts = get_tts()
    pieces, sr = [], 24000
    onload()
    try:
        for chunk in split_sentences(text, CHUNK_CHARS):
            wav, sr, _ = tts.infer(ref_file=ref_wav, ref_text=ref_text, gen_text=chunk,
                                   nfe_step=TTS_NFE, speed=speed, remove_silence=False)
            pieces += [np.asarray(wav, dtype=np.float32), np.zeros(int(0.12 * sr), dtype=np.float32)]
    finally:
        offload()
    return np.concatenate(pieces), sr


# ------------------------------------------------------------------ лаба 4: аватар

class AvatarRequest(BaseModel):
    input: str
    voice: str = "default"


def get_avatar():
    """Wav2Lip и видео лица с рамками (рамки считаются один раз и кэшируются)."""
    global _w2l, _face
    import avatar
    if _w2l is None:
        _w2l = avatar.load_wav2lip()
    if _face is None:
        _face = avatar.load_face_video(TTS_DEVICE)
    return avatar, _w2l, _face


@app.post("/v1/avatar")
def make_avatar(req: AvatarRequest):
    """Текст → голос (F5-TTS) → говорящее видео (Wav2Lip). Отдаёт ссылку на MP4."""
    import time
    import uuid
    from scipy.signal import resample_poly
    text = clean_text(req.input)
    if not text:
        raise HTTPException(400, "пустой текст")
    t0 = time.perf_counter()
    with _lock:
        wav, sr = synthesize(text, req.voice)
        t_tts = time.perf_counter() - t0
        MEDIA.mkdir(parents=True, exist_ok=True)
        vid = uuid.uuid4().hex[:12]
        audio_path, out_path = MEDIA / f"{vid}.wav", MEDIA / f"{vid}.mp4"
        sf.write(audio_path, wav, sr)
        onload()
        try:
            avatar, model, face = get_avatar()
            model.to(TTS_DEVICE)
            info = avatar.render(model, face, resample_poly(wav, 2, 3).astype(np.float32),
                                 audio_path, out_path, TTS_DEVICE)
        finally:
            offload()
            audio_path.unlink(missing_ok=True)
    answers = [p for p in MEDIA.glob("*.mp4") if p.name != IDLE_NAME]
    for old in sorted(answers, key=lambda p: p.stat().st_mtime)[:-MEDIA_KEEP]:
        old.unlink(missing_ok=True)
    total = time.perf_counter() - t0
    return {"file": out_path.name, "url": f"/media/{out_path.name}", "text": text,
            "tts_seconds": round(t_tts, 1), "lipsync_seconds": round(total - t_tts, 1),
            "total_seconds": round(total, 1), **info}


IDLE_NAME = "idle.mp4"


def ensure_idle() -> Path:
    """Видео «покоя» для живого аватара: лицо молчит, 25 fps, туда-обратно (без скачка при зацикливании),
    тот же размер, что у видео-ответов, без звука. Делается один раз из AVATAR_VIDEO."""
    import subprocess
    target = MEDIA / IDLE_NAME
    src = Path(os.getenv("AVATAR_VIDEO", "/app/media/face_raw.mp4"))
    if target.exists() and target.stat().st_mtime >= src.stat().st_mtime:
        return target
    MEDIA.mkdir(parents=True, exist_ok=True)
    side = os.getenv("AVATAR_MAX_SIDE", "960")
    scale = (f"scale='if(gt(iw,ih),min({side},iw),-2)':'if(gt(iw,ih),-2,min({side},ih))'")
    graph = f"[0:v]fps=25,{scale},split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]"
    tmp = MEDIA / "idle.tmp.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", graph, "-map", "[v]", "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(target)
    return target


@app.get("/media/{name}")
def media(name: str):
    if name == IDLE_NAME:
        return FileResponse(ensure_idle(), media_type="video/mp4")
    path = MEDIA / Path(name).name
    if path.suffix != ".mp4" or not path.exists():
        raise HTTPException(404, "нет такого видео")
    return FileResponse(path, media_type="video/mp4")
