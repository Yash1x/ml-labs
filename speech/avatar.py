"""Лаба 4 · Аватар: Wav2Lip «оживляет» видео лица под звук.

Идея Wav2Lip: генератор получает кадр лица 96×96, у которого закрыта нижняя половина,
плюс тот же кадр целиком (как образец внешности) и кусок мел-спектрограммы звука
длиной 0,2 с (16 мел-кадров). Он дорисовывает рот так, чтобы губы совпали со звуком.
Синхронность при обучении оценивал отдельный «эксперт» SyncNet — поэтому губы попадают в звук.

Что делается здесь:
1. Один раз: видео лица → 25 кадров/с → поиск лица детектором S3FD → сглаженные рамки
   (кэшируется в CACHE_DIR, пересчёт только если видео поменялось).
2. На каждый ответ: звук (WAV от F5-TTS) → 16 кГц → мел-спектрограмма (параметры как при
   обучении Wav2Lip) → на каждый кадр видео 25 fps свой отрезок мела → Wav2Lip → вклейка рта
   обратно в кадр с мягкой границей → ffmpeg собирает MP4 (H.264 + AAC).

Видео проигрывается «туда-обратно» (кадры 0…N, N…0), чтобы на стыке не было скачка.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "wav2lip"))

W2L_REPO = os.getenv("W2L_REPO", "camenduru/Wav2Lip")
W2L_CKPT = os.getenv("W2L_CKPT", "checkpoints/wav2lip_gan.pth")
S3FD_CKPT = os.getenv("S3FD_CKPT", "checkpoints/s3fd-619a316812.pth")
FACE_VIDEO = Path(os.getenv("AVATAR_VIDEO", "/app/media/face_raw.mp4"))
CACHE_DIR = Path(os.getenv("AVATAR_CACHE", "/root/.cache/avatar"))
MAX_SIDE = int(os.getenv("AVATAR_MAX_SIDE", "960"))   # длинная сторона кадра на выходе
FPS = 25
IMG = 96            # Wav2Lip работает с лицом 96×96
MEL_STEP = 16       # 16 мел-кадров = 0,2 с звука на один видеокадр
BATCH = int(os.getenv("W2L_BATCH", "64"))
PADS = (0, 10, 0, 0)   # сверху, снизу, слева, справа: +10 px снизу, чтобы подбородок попал в рамку


# ------------------------------------------------------------------ мел-спектрограмма
# Параметры — из hparams.py Wav2Lip (на них модель обучалась, менять нельзя).
SR, N_FFT, HOP, WIN, N_MELS = 16000, 800, 200, 800, 80
FMIN, FMAX, PREEMPH = 55, 7600, 0.97
MIN_DB, REF_DB, MAX_ABS = -100, 20, 4.0
_mel_basis = None


def melspectrogram(wav16k: np.ndarray) -> np.ndarray:
    import librosa
    from scipy import signal
    global _mel_basis
    if _mel_basis is None:
        _mel_basis = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    y = signal.lfilter([1, -PREEMPH], [1], wav16k)
    spec = np.abs(librosa.stft(y=y, n_fft=N_FFT, hop_length=HOP, win_length=WIN))
    db = 20 * np.log10(np.maximum(10 ** (MIN_DB / 20), _mel_basis @ spec)) - REF_DB
    return np.clip(2 * MAX_ABS * (db - MIN_DB) / (-MIN_DB) - MAX_ABS, -MAX_ABS, MAX_ABS)


def mel_chunks(mel: np.ndarray) -> list[np.ndarray]:
    """На каждый видеокадр (1/25 с) — окно мела из 16 кадров, начиная с его времени."""
    step = 80.0 / FPS   # мел-кадров на видеокадр (80 мел-кадров в секунду при hop=200 и 16 кГц)
    chunks, i = [], 0
    while True:
        start = int(i * step)
        if start + MEL_STEP > mel.shape[1]:
            chunks.append(mel[:, mel.shape[1] - MEL_STEP:])
            return chunks
        chunks.append(mel[:, start:start + MEL_STEP])
        i += 1


# ------------------------------------------------------------------ видео лица и рамки

class FaceVideo:
    """Кадры видео лица (BGR, 25 fps) и рамка лица на каждом кадре."""

    def __init__(self, frames: list[np.ndarray], boxes: np.ndarray):
        self.frames, self.boxes = frames, boxes

    @property
    def size(self):
        h, w = self.frames[0].shape[:2]
        return w, h


def _video_key(path: Path) -> str:
    st = path.stat()
    return hashlib.md5(f"{path.name}:{st.st_size}:{st.st_mtime_ns}:{MAX_SIDE}".encode()).hexdigest()[:12]


def read_frames(path: Path) -> list[np.ndarray]:
    """ffmpeg сам поворачивает вертикальное видео с телефона, приводит к 25 fps и уменьшает."""
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    st = probe["streams"][0]
    w, h = st["width"], st["height"]
    rot = 0
    for sd in st.get("side_data_list", []) or []:
        rot = int(sd.get("rotation", 0) or 0)
    if rot in (90, -90, 270, -270):
        w, h = h, w
    k = min(1.0, MAX_SIDE / max(w, h))
    ow, oh = int(w * k) // 2 * 2, int(h * k) // 2 * 2
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={FPS},scale={ow}:{oh}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (ow * oh * 3)
    arr = np.frombuffer(raw, dtype=np.uint8)[: n * ow * oh * 3].reshape(n, oh, ow, 3)
    return [f.copy() for f in arr]


def smooth(boxes: np.ndarray, t: int = 5) -> np.ndarray:
    out = boxes.astype(np.float64).copy()
    for i in range(len(boxes)):
        out[i] = boxes[max(0, i - t // 2): i + t // 2 + 1].mean(axis=0)
    return out


def detect_faces(frames, device) -> np.ndarray:
    import face_detection
    from huggingface_hub import hf_hub_download
    os.environ["S3FD_PATH"] = hf_hub_download(W2L_REPO, S3FD_CKPT)
    det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=device)
    boxes, last = [], None
    bs = 8
    for i in range(0, len(frames), bs):
        for r in det.get_detections_for_batch(np.array(frames[i:i + bs])):
            if r is None:
                if last is None:
                    continue
                r = last
            last = r
            boxes.append(r)
    del det
    if not boxes:
        raise RuntimeError("на видео не найдено лицо — нужно видео, где лицо смотрит в камеру")
    while len(boxes) < len(frames):     # если на первых кадрах лица не было — берём первую найденную рамку
        boxes.insert(0, boxes[0])
    h, w = frames[0].shape[:2]
    py1, py2, px1, px2 = PADS
    rects = np.array([[max(0, y1 - py1), min(h, y2 + py2), max(0, x1 - px1), min(w, x2 + px2)]
                      for x1, y1, x2, y2 in boxes])
    return smooth(rects).astype(int)


def load_face_video(device: str) -> FaceVideo:
    if not FACE_VIDEO.exists():
        raise RuntimeError(f"нет видео лица: {FACE_VIDEO}")
    frames = read_frames(FACE_VIDEO)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"boxes_{_video_key(FACE_VIDEO)}.npy"
    if cache.exists():
        boxes = np.load(cache)
    else:
        boxes = detect_faces(frames, device)
        np.save(cache, boxes)
    # туда-обратно, чтобы зацикленное видео не дёргалось на стыке
    return FaceVideo(frames + frames[::-1], np.concatenate([boxes, boxes[::-1]]))


# ------------------------------------------------------------------ генерация

def load_wav2lip():
    import torch
    from huggingface_hub import hf_hub_download
    from models import Wav2Lip
    ckpt = torch.load(hf_hub_download(W2L_REPO, W2L_CKPT), map_location="cpu")
    state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    model = Wav2Lip()
    model.load_state_dict(state)   # strict: если архитектура не совпала — упадём сразу
    return model.eval()


def _feather(h: int, w: int) -> np.ndarray:
    """Маска вклейки: верхняя часть лица остаётся оригинальной, к низу — сгенерированный рот,
    по краям мягкий переход, чтобы не было видно квадрата."""
    ys = np.linspace(0, 1, h)[:, None]
    xs = np.linspace(0, 1, w)[None, :]
    vert = np.clip((ys - 0.35) / 0.2, 0, 1)                    # сверху 0 → с 55 % высоты 1
    edge = np.minimum(np.minimum(xs, 1 - xs), 1 - ys) / 0.12   # 12 % по краям — плавно
    return (vert * np.clip(edge, 0, 1))[..., None].astype(np.float32)


def render(model, face: FaceVideo, wav16k: np.ndarray, audio_path: Path, out_path: Path, device: str) -> dict:
    import cv2
    import torch

    mels = mel_chunks(melspectrogram(wav16k))
    n = len(mels)
    w, h = face.size
    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS),
         "-i", "-", "-i", str(audio_path), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
         str(out_path)], stdin=subprocess.PIPE)
    try:
        for s in range(0, n, BATCH):
            idx = [(s + j) % len(face.frames) for j in range(min(BATCH, n - s))]
            crops = []
            for i in idx:
                y1, y2, x1, x2 = face.boxes[i]
                crops.append(cv2.resize(face.frames[i][y1:y2, x1:x2], (IMG, IMG)))
            crops = np.asarray(crops)
            masked = crops.copy()
            masked[:, IMG // 2:] = 0
            img = np.concatenate([masked, crops], axis=3).transpose(0, 3, 1, 2) / 255.0
            mel = np.asarray(mels[s:s + len(idx)])[:, None]
            with torch.no_grad():
                pred = model(torch.from_numpy(mel).float().to(device), torch.from_numpy(img).float().to(device))
            pred = (pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.0).astype(np.float32)
            for p, i in zip(pred, idx):
                frame = face.frames[i].copy()
                y1, y2, x1, x2 = face.boxes[i]
                hh, ww = y2 - y1, x2 - x1
                gen = cv2.resize(p, (ww, hh))
                m = _feather(hh, ww)
                frame[y1:y2, x1:x2] = (gen * m + frame[y1:y2, x1:x2] * (1 - m)).astype(np.uint8)
                ff.stdin.write(frame.tobytes())
    finally:
        ff.stdin.close()
        ff.wait()
    if ff.returncode != 0:
        raise RuntimeError("ffmpeg не смог собрать видео")
    return {"frames": n, "seconds": n / FPS, "size": f"{w}x{h}"}
