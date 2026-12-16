"""Скриншоты лаб 1–4 в Open WebUI для отчёта. Стек должен быть запущен (docker compose up -d).
Запуск: python report/capture_labs.py  → report/img/lab*.png"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)
URL = "http://localhost:3000"
BUS = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "bus.jpg")


def close_popups(page):
    for _ in range(3):
        dlg = page.locator("[role=dialog], [aria-modal=true]")
        if not dlg.count():
            break
        btns = dlg.first.locator("button")
        if btns.count():
            btns.last.click(force=True)
            page.wait_for_timeout(600)
        else:
            page.keyboard.press("Escape")


def _old_close_popups(page):
    for _ in range(3):
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)
    for label in ("Okay, Let's Go!", "Хорошо, поехали!"):
        btn = page.get_by_text(label)
        if btn.count():
            btn.first.click()


def open_lab(page, title):
    page.get_by_text(title, exact=True).first.click()
    page.wait_for_timeout(2500)
    close_popups(page)


def ask(page, text, wait_text, timeout=180):
    box = page.locator("#chat-input")
    box.click()
    page.keyboard.type(text, delay=20)
    page.keyboard.press("Enter")
    page.get_by_text(wait_text).first.wait_for(timeout=timeout * 1000)
    page.wait_for_timeout(2500)


with sync_playwright() as p:
    br = p.chromium.launch()
    import json, urllib.request
    ver = json.load(urllib.request.urlopen(URL + "/api/version"))["version"]
    page = br.new_page(viewport={"width": 1440, "height": 950})
    page.add_init_script(f"localStorage.setItem('version', '{ver}'); localStorage.setItem('sidebar', 'true')")
    page.goto(URL)
    page.wait_for_timeout(6000)
    close_popups(page)
    page.screenshot(path=str(IMG / "lab0_interface.png"))

    open_lab(page, "Лаба 1 · RAG")
    ask(page, "Кто предложил метод случайного леса?", "Источники")
    page.screenshot(path=str(IMG / "lab1_rag.png"))
    open_lab(page, "Лаба 1 · RAG")
    ask(page, "Какая столица Австралии?", "Источники")
    page.screenshot(path=str(IMG / "lab1_refusal.png"))

    open_lab(page, "Лаба 2 · Голос")
    ask(page, "Что такое переобучение?", "переобуч", timeout=120)
    page.wait_for_timeout(3000)
    page.screenshot(path=str(IMG / "lab2_voice.png"))

    open_lab(page, "Лаба 3 · Зрение")
    page.locator("input[type=file]").first.set_input_files(BUS)
    page.wait_for_timeout(2500)
    ask(page, "Сколько здесь людей?", "Детектор YOLO11n")
    page.screenshot(path=str(IMG / "lab3_vision.png"), full_page=True)

    open_lab(page, "Лаба 4 · Аватар")
    page.wait_for_timeout(3000)
    page.screenshot(path=str(IMG / "lab4_idle.png"))
    ask(page, "Что такое нейронная сеть?", "Wav2Lip", timeout=300)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(IMG / "lab4_avatar.png"))
    br.close()
print("ok:", sorted(x.name for x in IMG.glob("lab*.png")))
