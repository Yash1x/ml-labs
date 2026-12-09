"""Лаба 3 «Зрение»: детекция объектов YOLO11n (ONNX) + ответ на вопрос по картинке.

Конвейер:
  картинка → YOLO11n (onnxruntime, без torch) → список объектов и их количество
  → qwen формулирует ответ одной фразой → ПРОВЕРКА кодом → ответ.
Источник истины — детектор, LLM только формулирует. Если в ответе LLM не все объекты/числа
из детекций или есть лишний объект, отдаём шаблонный ответ (anti-hallucination).
"""
from __future__ import annotations

import base64
import io
import os
import re
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

MODEL_PATH = os.getenv("YOLO_MODEL_PATH", os.path.join(os.path.dirname(__file__), "..", "models", "yolo11n.onnx"))
CONF_THRES, IOU_THRES, SIZE = 0.30, 0.50, 640

COCO_EN = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
           "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag "
           "tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
           "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot "
           "hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
           "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier "
           "toothbrush").split()
# (единственное, родительный ед., родительный мн.) — для «1 кошка, 2 кошки, 5 кошек»
COCO_RU = [
    ("человек", "человека", "человек"), ("велосипед", "велосипеда", "велосипедов"), ("машина", "машины", "машин"),
    ("мотоцикл", "мотоцикла", "мотоциклов"), ("самолёт", "самолёта", "самолётов"), ("автобус", "автобуса", "автобусов"),
    ("поезд", "поезда", "поездов"), ("грузовик", "грузовика", "грузовиков"), ("лодка", "лодки", "лодок"),
    ("светофор", "светофора", "светофоров"), ("гидрант", "гидранта", "гидрантов"), ("знак стоп", "знака стоп", "знаков стоп"),
    ("паркомат", "паркомата", "паркоматов"), ("скамейка", "скамейки", "скамеек"), ("птица", "птицы", "птиц"),
    ("кошка", "кошки", "кошек"), ("собака", "собаки", "собак"), ("лошадь", "лошади", "лошадей"),
    ("овца", "овцы", "овец"), ("корова", "коровы", "коров"), ("слон", "слона", "слонов"), ("медведь", "медведя", "медведей"),
    ("зебра", "зебры", "зебр"), ("жираф", "жирафа", "жирафов"), ("рюкзак", "рюкзака", "рюкзаков"),
    ("зонт", "зонта", "зонтов"), ("сумка", "сумки", "сумок"), ("галстук", "галстука", "галстуков"),
    ("чемодан", "чемодана", "чемоданов"), ("фрисби", "фрисби", "фрисби"), ("лыжи", "пары лыж", "пар лыж"),
    ("сноуборд", "сноуборда", "сноубордов"), ("мяч", "мяча", "мячей"), ("воздушный змей", "воздушных змея", "воздушных змеев"),
    ("бейсбольная бита", "бейсбольные биты", "бейсбольных бит"), ("бейсбольная перчатка", "бейсбольные перчатки", "бейсбольных перчаток"),
    ("скейтборд", "скейтборда", "скейтбордов"), ("доска для серфинга", "доски для серфинга", "досок для серфинга"),
    ("теннисная ракетка", "теннисные ракетки", "теннисных ракеток"), ("бутылка", "бутылки", "бутылок"),
    ("бокал", "бокала", "бокалов"), ("чашка", "чашки", "чашек"), ("вилка", "вилки", "вилок"), ("нож", "ножа", "ножей"),
    ("ложка", "ложки", "ложек"), ("миска", "миски", "мисок"), ("банан", "банана", "бананов"), ("яблоко", "яблока", "яблок"),
    ("бутерброд", "бутерброда", "бутербродов"), ("апельсин", "апельсина", "апельсинов"), ("брокколи", "брокколи", "брокколи"),
    ("морковь", "моркови", "морковок"), ("хот-дог", "хот-дога", "хот-догов"), ("пицца", "пиццы", "пицц"),
    ("пончик", "пончика", "пончиков"), ("торт", "торта", "тортов"), ("стул", "стула", "стульев"), ("диван", "дивана", "диванов"),
    ("растение в горшке", "растения в горшке", "растений в горшках"), ("кровать", "кровати", "кроватей"),
    ("стол", "стола", "столов"), ("унитаз", "унитаза", "унитазов"), ("телевизор", "телевизора", "телевизоров"),
    ("ноутбук", "ноутбука", "ноутбуков"), ("мышь", "мыши", "мышей"), ("пульт", "пульта", "пультов"),
    ("клавиатура", "клавиатуры", "клавиатур"), ("телефон", "телефона", "телефонов"), ("микроволновка", "микроволновки", "микроволновок"),
    ("духовка", "духовки", "духовок"), ("тостер", "тостера", "тостеров"), ("раковина", "раковины", "раковин"),
    ("холодильник", "холодильника", "холодильников"), ("книга", "книги", "книг"), ("часы", "часов", "часов"),
    ("ваза", "вазы", "ваз"), ("ножницы", "ножниц", "ножниц"), ("плюшевый мишка", "плюшевых мишки", "плюшевых мишек"),
    ("фен", "фена", "фенов"), ("зубная щётка", "зубные щётки", "зубных щёток"),
]
assert len(COCO_EN) == len(COCO_RU) == 80

_session = None


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"нет весов YOLO: {MODEL_PATH} (см. scripts/export_yolo.ps1)")
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _session


def plural(idx: int, n: int) -> str:
    one, few, many = COCO_RU[idx]
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} {one}" if n != 1 else one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} {few}"
    return f"{n} {many}"


def _letterbox(img: Image.Image):
    w, h = img.size
    scale = SIZE / max(w, h)
    nw, nh = round(w * scale), round(h * scale)
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    pad_x, pad_y = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, scale, pad_x, pad_y


def _nms(boxes, scores, iou_thres):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][iou < iou_thres]
    return keep


def detect(img: Image.Image) -> list[dict]:
    img = img.convert("RGB")
    x, scale, pad_x, pad_y = _letterbox(img)
    sess = _get_session()
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]   # (84, 8400): 4 координаты + 80 классов
    if out.shape[0] != 84:
        out = out.T
    cxcywh, cls_scores = out[:4].T, out[4:].T
    cls = cls_scores.argmax(1)
    conf = cls_scores.max(1)
    m = conf >= CONF_THRES
    cxcywh, cls, conf = cxcywh[m], cls[m], conf[m]
    boxes = np.stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                      cxcywh[:, 0] + cxcywh[:, 2] / 2, cxcywh[:, 1] + cxcywh[:, 3] / 2], 1)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    w, h = img.size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    dets = []
    for c in np.unique(cls):  # NMS по каждому классу отдельно
        idx = np.where(cls == c)[0]
        for k in _nms(boxes[idx], conf[idx], IOU_THRES):
            j = idx[k]
            dets.append({"cls": int(c), "label": COCO_RU[c][0], "label_en": COCO_EN[c],
                         "confidence": float(conf[j]), "box": boxes[j].round(1).tolist()})
    return sorted(dets, key=lambda d: -d["confidence"])[:30]


def draw(img: Image.Image, dets: list[dict]) -> str:
    """Картинка с рамками → data-URI (JPEG), чтобы показать прямо в чате."""
    orig_w = img.size[0]
    img = img.convert("RGB").copy()
    img.thumbnail((900, 900))
    k = img.size[0] / orig_w          # рамки посчитаны в координатах исходной картинки
    d = ImageDraw.Draw(img)
    for det in dets:
        x1, y1, x2, y2 = det["box"]
        d.rectangle([x1 * k, y1 * k, x2 * k, y2 * k], outline=(255, 64, 64), width=3)
        d.text((x1 * k + 4, y1 * k + 2), f"{det['label_en']} {det['confidence']:.2f}", fill=(255, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def counts_of(dets: list[dict]) -> Counter:
    return Counter(d["cls"] for d in dets)


def plain_answer(counts: Counter) -> str:
    """Шаблонный (детерминированный) ответ — запасной вариант."""
    if not counts:
        return "На картинке не нашлось знакомых мне объектов."
    return "На картинке: " + ", ".join(plural(c, n) for c, n in counts.most_common()) + "."


_NUM_WORDS = {1: ("один", "одна", "одно", "одного", "одну"), 2: ("два", "две", "двое", "двух"), 3: ("три", "трое", "трех"),
              4: ("четыре", "четверо", "четырех"), 5: ("пять", "пятеро"), 6: ("шесть",), 7: ("семь",),
              8: ("восемь",), 9: ("девять",), 10: ("десять",)}
_ALIASES = {0: ("чело", "люд")}  # «человек» / «люди»


def _stems(c: int) -> tuple:
    return _ALIASES.get(c, (COCO_RU[c][0].lower().replace("ё", "е")[:4],))


def acceptable(answer: str, counts: Counter) -> bool:
    """Ответ LLM принимается, если:
    - нет объектов, которых не нашёл детектор (галлюцинации);
    - каждое число в ответе равно количеству какого-то найденного объекта;
    - упомянут хотя бы один найденный объект.
    Так допускается ответ на узкий вопрос («сколько людей?» → «4 человека»)."""
    text = answer.lower().replace("ё", "е")
    if not any(any(st in text for st in _stems(c)) for c in counts):
        return False
    allowed_numbers = set(counts.values())
    for num in re.findall(r"\b\d+\b", text):
        if int(num) not in allowed_numbers:
            return False
    for n, words in _NUM_WORDS.items():
        if n not in allowed_numbers and any(re.search(rf"\b{w}\b", text) for w in words):
            return False
    for c in range(80):
        if c not in counts:
            stem = COCO_RU[c][0].lower().replace("ё", "е")
            if len(stem) >= 5 and re.search(r"\b" + re.escape(stem[:5]), text):
                return False
    return True