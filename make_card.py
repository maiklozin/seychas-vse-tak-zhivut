"""Собирает карточку актёра для блока «Наши герои».

Берёт фото и вставляет его ВНУТРЬ того же золотого багета, что и остальные
карточки (багет вырезан со слайда «Наши герои» партнёрской презентации).
Так новые фото не выбиваются из ряда.

Запуск:  python make_card.py <фото> <имя-файла-без-расширения>
Пример:  python make_card.py "C:/.../photo.jpg" cast-sysoeva
"""
import sys
import numpy as np
from PIL import Image

DONOR = "assets/_frame-donor.jpg"            # донор багета (кадр со слайда), 588x1056
FRAME = (23, 11, 560, 1023)                  # золотая линия багета
INNER = (27, 16, 556, 1018)                  # поле внутри багета


def subject_box(im):
    """Находит человека по насыщенности: фон студии серый, кожа и одежда — нет."""
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    h, w, _ = a.shape
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)            # серый фон даёт почти ноль
    m = sat > 0.30                           # тёплые стены и пол отсекаются
    cols, rows = m.sum(axis=0), m.sum(axis=1)
    if cols.max() == 0 or rows.max() == 0:
        return 0, 0, w, h
    xs = np.where(cols > cols.max() * 0.12)[0]   # порог от пика, а не от размера кадра
    ys = np.where(rows > rows.max() * 0.12)[0]
    if len(xs) < 2 or len(ys) < 2:
        return 0, 0, w, h
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def grade(im):
    """Подгоняет светлую студийную съёмку под тёмный театральный ряд:
    гасит яркость, уводит в тепло и притемняет края. Лицо и цвет платья
    остаются узнаваемыми — меняется только общий тон."""
    a = np.asarray(im).astype(np.float32) / 255.0
    a = a ** 1.42                                   # общая экспозиция вниз
    a *= np.array([1.10, 0.99, 0.84], np.float32)   # в тепло, как свет свечей
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) ** 0.5
    a *= np.clip(1.06 - 0.42 * r, 0.42, 1.0)[..., None]     # виньетка
    a = (a - 0.5) * 1.10 + 0.5                      # чуть контраста
    return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


def make(src, out_name):
    photo = Image.open(src).convert("RGB")
    donor = Image.open(DONOR).convert("RGB")
    W, H = donor.size
    iw, ih = INNER[2] - INNER[0], INNER[3] - INNER[1]
    aspect = iw / ih

    x0, y0, x1, y1 = subject_box(photo)
    cx = (x0 + x1) / 2
    # берём фигуру от макушки вниз, с небольшим запасом сверху
    top = max(0, y0 - int((y1 - y0) * 0.06))
    ch = min(photo.height - top, int((y1 - top) * 0.84))   # по бедро, как на остальных карточках
    cw = ch * aspect
    if cw > photo.width:                      # кадр шире исходника — режем по ширине
        cw = photo.width
        ch = int(cw / aspect)
    left = int(min(max(0, cx - cw / 2), photo.width - cw))
    crop = grade(photo.crop((left, top, left + int(cw), top + ch)).resize((iw, ih), Image.LANCZOS))

    # багет и всё, что снаружи поля, берём у донора — ставим поверх фото
    a = np.asarray(donor).astype(int)
    yy, xx = np.mgrid[0:H, 0:W]
    outside = (xx < INNER[0]) | (xx >= INNER[2]) | (yy < INNER[1]) | (yy >= INNER[3])
    # засечки живут только по углам — там и берём донора, иначе по краям
    # пролезают свечи с его фона
    cor = (((xx - FRAME[0]) ** 2 + (yy - FRAME[1]) ** 2 < 70 ** 2) |
           ((xx - FRAME[2]) ** 2 + (yy - FRAME[1]) ** 2 < 70 ** 2) |
           ((xx - FRAME[0]) ** 2 + (yy - FRAME[3]) ** 2 < 70 ** 2) |
           ((xx - FRAME[2]) ** 2 + (yy - FRAME[3]) ** 2 < 70 ** 2))
    gold = (a[..., 0] > 90) & (a[..., 0] - a[..., 2] > 35)
    mask = outside | (gold & cor)             # багет + уголки-засечки сохраняются

    res = donor.copy()
    res.paste(crop, (INNER[0], INNER[1]))
    res = Image.composite(donor, res, Image.fromarray((mask * 255).astype(np.uint8), "L"))
    path = f"assets/{out_name}.jpg"
    res.save(path, quality=90, optimize=True)
    print(f"{out_name}: фигура {x0},{y0}-{x1},{y1} -> {path}")


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2])
