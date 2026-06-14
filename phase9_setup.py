"""
phase9_setup.py — Фінальна підготовка проєкту Voice of Tone
Виконується один раз: генерує іконки, перевіряє логування.
"""

import io
import logging
import logging.handlers
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Примусово UTF-8 для stdout на Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR   = PROJECT_ROOT / "assets"
LOGS_DIR     = PROJECT_ROOT / "logs"
LOG_FILE     = LOGS_DIR / "app.log"

ICON_SIZE    = (64, 64)

# ── Параметри іконок ──────────────────────────────────────────────────────────
ICONS: list[dict] = [
    {
        "filename":   "icon_idle.png",
        "label":      "idle",
        "bg_color":   (30,  30,  40,  255),   # темно-синій фон
        "dot_color":  (66,  135, 245, 255),   # яскраво-синій
        "ring_color": (100, 160, 255, 200),   # світліший обідок
        "symbol":     "M",                    # Microphone
        "desc":       "Очікування (синій)",
    },
    {
        "filename":   "icon_recording.png",
        "label":      "recording",
        "bg_color":   (40,  20,  20,  255),   # темно-червоний фон
        "dot_color":  (220, 50,  50,  255),   # яскраво-червоний
        "ring_color": (255, 100, 100, 200),   # рожевий обідок
        "symbol":     "●",                    # Record dot
        "desc":       "Запис (червоний)",
    },
    {
        "filename":   "icon_processing.png",
        "label":      "processing",
        "bg_color":   (40,  35,  10,  255),   # темно-жовтий фон
        "dot_color":  (245, 158, 11,  255),   # бурштиновий
        "ring_color": (255, 200, 80,  200),   # жовтий обідок
        "symbol":     "◆",                    # Processing diamond
        "desc":       "Обробка (помаранчевий)",
    },
    {
        "filename":   "icon_error.png",
        "label":      "error",
        "bg_color":   (35,  15,  40,  255),   # темно-фіолетовий фон
        "dot_color":  (147, 51,  234, 255),   # фіолетовий
        "ring_color": (190, 110, 255, 200),   # світло-фіолетовий обідок
        "symbol":     "!",                    # Error
        "desc":       "Помилка (фіолетовий)",
    },
]


def _draw_icon(params: dict) -> Image.Image:
    """
    Малює одну іконку 64×64 з прозорим фоном (RGBA).

    Шари (знизу вгору):
      1. Прозорий фон
      2. Темне заповнене коло — основа
      3. Градієнтний блиск (кілька кіл зі спадаючою прозорістю)
      4. Основний колір іконки (трохи менший еліпс)
      5. Тонкий яскравий обідок
      6. Символ по центру білого кольору
    """
    size   = ICON_SIZE
    img    = Image.new("RGBA", size, (0, 0, 0, 0))   # повністю прозорий фон
    draw   = ImageDraw.Draw(img)

    cx, cy = size[0] // 2, size[1] // 2
    r      = 28   # радіус основного кола

    # ── Шар 1: тінь ───────────────────────────────────────────────────────────
    for offset in range(4, 0, -1):
        alpha = 40 + offset * 15
        draw.ellipse(
            [cx - r + offset, cy - r + offset + 2,
             cx + r + offset, cy + r + offset + 2],
            fill=(0, 0, 0, alpha),
        )

    # ── Шар 2: основне темне коло ─────────────────────────────────────────────
    bg = params["bg_color"]
    draw.ellipse(
        [cx - r, cy - r, cx + r, cy + r],
        fill=bg,
    )

    # ── Шар 3: основний колір (трохи менший) ──────────────────────────────────
    dc = params["dot_color"]
    r2 = r - 3
    draw.ellipse(
        [cx - r2, cy - r2, cx + r2, cy + r2],
        fill=dc,
    )

    # ── Шар 4: внутрішній блиск (верхня третина) ──────────────────────────────
    # Симулює glossy-ефект без gradient через кілька напівпрозорих еліпсів
    gloss_r = r2 - 4
    for i in range(6):
        alpha_g = 120 - i * 18
        offset_y = -gloss_r // 2 + i * 2
        draw.ellipse(
            [cx - gloss_r + 4 + i, cy - gloss_r + offset_y,
             cx + gloss_r - 4 - i, cy + offset_y + 6],
            fill=(255, 255, 255, max(0, alpha_g)),
        )

    # ── Шар 5: зовнішній обідок ──────────────────────────────────────────────
    rc = params["ring_color"]
    draw.ellipse(
        [cx - r, cy - r, cx + r, cy + r],
        outline=rc,
        width=2,
    )

    # ── Шар 6: тонкий внутрішній обідок ──────────────────────────────────────
    draw.ellipse(
        [cx - r + 3, cy - r + 3, cx + r - 3, cy + r - 3],
        outline=(255, 255, 255, 60),
        width=1,
    )

    # ── Шар 7: символ по центру ───────────────────────────────────────────────
    symbol = params["symbol"]
    try:
        # Пробуємо системний шрифт з підтримкою Unicode
        font = ImageFont.truetype("seguisym.ttf", 22)   # Segoe UI Symbol
    except (IOError, OSError):
        try:
            font = ImageFont.truetype("arial.ttf", 22)
        except (IOError, OSError):
            font = ImageFont.load_default()

    # Якщо символ не підтримується шрифтом — fallback на ASCII
    try:
        bbox = draw.textbbox((0, 0), symbol, font=font)
    except Exception:
        symbol = params.get("label", "?")[0].upper()
        bbox   = draw.textbbox((0, 0), symbol, font=font)

    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = cx - tw // 2 - bbox[0]
    ty = cy - th // 2 - bbox[1]

    # Тінь тексту
    draw.text((tx + 1, ty + 1), symbol, fill=(0, 0, 0, 160), font=font)
    # Основний текст
    draw.text((tx, ty), symbol, fill=(255, 255, 255, 240), font=font)

    return img


def task_9_1_generate_icons() -> None:
    """Task 9.1: генерує та зберігає 4 PNG-іконки у assets/."""
    print("\n── Task 9.1: Генерація іконок ─────────────────────────────")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    for params in ICONS:
        path = ASSETS_DIR / params["filename"]
        img  = _draw_icon(params)
        img.save(str(path), "PNG", optimize=True)
        size_kb = path.stat().st_size / 1024
        print(f"  [OK] {params['filename']:25s}  {size_kb:.1f} KB  — {params['desc']}")

    print(f"\n  Всього: {len(ICONS)} іконок у {ASSETS_DIR}")


def task_9_2_verify_logging() -> None:
    """Task 9.2: перевіряє та ініціалізує logs/app.log."""
    print("\n── Task 9.2: Перевірка логування ──────────────────────────")
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Налаштовуємо ротаційний лог як у main.py
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler = logging.handlers.RotatingFileHandler(
        filename    = str(LOG_FILE),
        maxBytes    = 5 * 1024 * 1024,
        backupCount = 3,
        encoding    = "utf-8",
    )
    handler.setFormatter(formatter)

    test_logger = logging.getLogger("phase9.setup")
    test_logger.setLevel(logging.DEBUG)
    test_logger.addHandler(handler)

    # Пишемо стартові записи
    test_logger.info("=" * 55)
    test_logger.info("Voice of Tone — першочерговий запис логу")
    test_logger.info("=" * 55)

    import json
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from modules.config_manager import load_config, load_env
        load_env()
        cfg = load_config()
        test_logger.info("Config завантажено: %s", json.dumps(cfg, ensure_ascii=False, indent=2))
    except Exception as exc:
        test_logger.warning("Config не завантажено: %s", exc)

    test_logger.info("Іконки: %s", [p["filename"] for p in ICONS])
    test_logger.info("Логування налаштовано успішно.")
    handler.flush()
    handler.close()

    log_size = LOG_FILE.stat().st_size
    print(f"  [OK] {LOG_FILE}")
    print(f"       Розмір: {log_size} байт")
    print(f"       Ротація: 5 MB × 3 резервні копії")


def task_9_3_print_instructions() -> None:
    """Task 9.3: фінальна інструкція для користувача."""
    env_path    = PROJECT_ROOT / ".env"
    config_path = PROJECT_ROOT / "config.json"
    main_path   = PROJECT_ROOT / "main.py"

    instructions = f"""
╔══════════════════════════════════════════════════════════════╗
║          VOICE OF TONE — ГОТОВИЙ ДО ЗАПУСКУ                 ║
╚══════════════════════════════════════════════════════════════╝

КРОК 1 — Вставити API-ключ Gemini
──────────────────────────────────
  Відкрий файл:  {env_path}

  Знайди рядок:  GEMINI_API_KEY=your_gemini_api_key_here
  Замін на:      GEMINI_API_KEY=AIzaSy...  (твій реальний ключ)

  Отримати ключ: https://aistudio.google.com/app/apikey

КРОК 2 — Запустити утиліту
───────────────────────────
  Команда:  python main.py

  Або з логуванням у консоль:
            python -u main.py 2>&1 | tee logs/console.log

КРОК 3 — Тестування голосом
────────────────────────────
  1. Знайди іконку Voice of Tone у системному треї (правий нижній кут)
  2. Натисни  Ctrl + Shift + Space  -> почнеться запис (іконка стане ЧЕРВОНОЮ)
  3. Промов кілька слів українською мовою
  4. Натисни  Ctrl + Shift + Space  -> зупинка запису
     (іконка стане ПОМАРАНЧЕВОЮ під час обробки)
  5. Через ~2-5 секунд текст з'явиться у буфері обміну
     та автоматично вставиться туди, де стоїть твій курсор

ГАРЯЧІ КЛАВІШІ
───────────────
  Ctrl + Shift + Space   Старт / Зупинка запису
  Ctrl + Shift + X       Скасування запису (без обробки)
  Ctrl + Shift + A       Вмикання / Вимикання AI-корекції

НАЛАШТУВАННЯ
─────────────
  Файл конфігурації: {config_path}
    - whisper.model_size  : "tiny" | "base" | "small" | "medium" | "large"
    - whisper.device      : "cpu" | "cuda"  (cuda = GPU прискорення)
    - language.input      : "uk" | "en" | "ru" | ...
    - clipboard.auto_paste: true / false
    - clipboard.paste_delay_ms: 150

ЛОГИ
─────
  {LOG_FILE}

ПРИМІТКИ
─────────
  • Перший запуск з model_size=medium завантажить ~1.5 GB
    (один раз, потім кешується)
  • Якщо тиша у записі — Whisper поверне порожній рядок
  • Якщо Gemini API недоступний — текст вставляється БЕЗ корекції

╔══════════════════════════════════════════════════════════════╗
║  python main.py  — і говори!                                 ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(instructions)


def verify_project_structure() -> None:
    """Фінальна верифікація структури проєкту."""
    print("\n── Верифікація структури проєкту ──────────────────────────")

    required = [
        PROJECT_ROOT / "main.py",
        PROJECT_ROOT / "config.json",
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "modules" / "__init__.py",
        PROJECT_ROOT / "modules" / "config_manager.py",
        PROJECT_ROOT / "modules" / "audio_recorder.py",
        PROJECT_ROOT / "modules" / "transcriber.py",
        PROJECT_ROOT / "modules" / "ai_corrector.py",
        PROJECT_ROOT / "modules" / "clipboard_handler.py",
        PROJECT_ROOT / "modules" / "hotkey_manager.py",
        PROJECT_ROOT / "modules" / "tray_app.py",
        PROJECT_ROOT / "assets"  / "icon_idle.png",
        PROJECT_ROOT / "assets"  / "icon_recording.png",
        PROJECT_ROOT / "assets"  / "icon_processing.png",
        PROJECT_ROOT / "assets"  / "icon_error.png",
        PROJECT_ROOT / "logs"    / "app.log",
    ]

    all_ok = True
    for path in required:
        exists = path.exists()
        size   = f"{path.stat().st_size:>8} B" if exists else "        "
        status = "[OK]" if exists else "[!!]"
        rel    = path.relative_to(PROJECT_ROOT)
        print(f"  {status} {size}  {rel}")
        if not exists:
            all_ok = False

    print()
    if all_ok:
        print("  Всі файли присутні. Проєкт готовий до запуску!")
    else:
        print("  УВАГА: деякі файли відсутні. Перевір вивід вище.")


if __name__ == "__main__":
    print("=" * 62)
    print("  Voice of Tone — Фаза 9: Фінальна підготовка")
    print("=" * 62)

    task_9_1_generate_icons()
    task_9_2_verify_logging()
    verify_project_structure()
    task_9_3_print_instructions()

    print("=" * 62)
    print("  Фаза 9 завершена.")
    print("=" * 62)
