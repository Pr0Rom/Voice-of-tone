"""
modules/tray_app.py
────────────────────
Відповідає за:
  • Системний трей-іконку (pystray.Icon)
  • Динамічну зміну іконки за станом (IDLE/RECORDING/PROCESSING/ERROR)
  • Контекстне меню (статус, AI toggle, налаштування, вихід)
  • Windows Toast-сповіщення через icon.notify()
  • Автогенерацію кольорових PNG-іконок якщо assets/ порожня

Архітектурна примітка:
  pystray.Icon.run() блокує поточний потік і вимагає main thread на
  деяких платформах. Тому TrayApp надає два режими запуску:
    • run()          — блокуючий (для main thread у main.py)
    • run_detached() — неблокуючий (трей у фоновому потоці)
"""

import io
import logging
import os
import subprocess
import sys
import threading
from enum import Enum, auto
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont
import pystray
from pystray import Icon, Menu, MenuItem

# Примусово UTF-8 для stdout на Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Шляхи ────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ASSETS_DIR   = _PROJECT_ROOT / "assets"
_CONFIG_PATH  = _PROJECT_ROOT / "config.json"
_LOG_PATH     = _PROJECT_ROOT / "logs" / "app.log"

# ── Параметри іконки ──────────────────────────────────────────────────────────
_ICON_SIZE: tuple[int, int] = (64, 64)

# Кольори для кожного стану (RGBA)
_STATE_COLORS: dict[str, tuple[int, int, int, int]] = {
    "IDLE":       (70,  130, 180, 255),   # steel blue
    "RECORDING":  (220, 50,  50,  255),   # red
    "PROCESSING": (255, 165, 0,   255),   # orange
    "ERROR":      (128, 0,   128, 255),   # purple
}

# Символи для відображення в іконці (центральна буква)
_STATE_LABELS: dict[str, str] = {
    "IDLE":       "M",   # Microphone
    "RECORDING":  "R",   # Recording
    "PROCESSING": "P",   # Processing
    "ERROR":      "!",   # Error
}

# Назви файлів у assets/
_ICON_FILES: dict[str, str] = {
    "IDLE":       "icon_idle.png",
    "RECORDING":  "icon_recording.png",
    "PROCESSING": "icon_processing.png",
    "ERROR":      "icon_idle.png",   # ERROR використовує idle-іконку
}

APP_NAME = "Voice of Tone"


# ─────────────────────────────────────────────────────────────────────────────
# Стани трею
# ─────────────────────────────────────────────────────────────────────────────

class TrayState(str, Enum):
    IDLE       = "IDLE"
    RECORDING  = "RECORDING"
    PROCESSING = "PROCESSING"
    ERROR      = "ERROR"

    def display_name(self) -> str:
        """Локалізована назва стану для меню."""
        return {
            "IDLE":       "Очікування",
            "RECORDING":  "Запис...",
            "PROCESSING": "Обробка...",
            "ERROR":      "Помилка",
        }[self.value]


# ─────────────────────────────────────────────────────────────────────────────
# Генерація іконок
# ─────────────────────────────────────────────────────────────────────────────

def _generate_icon_image(state: str) -> Image.Image:
    """
    Генерує PIL Image для заданого стану.
    Використовується як fallback якщо PNG-файл у assets/ відсутній.

    Малює кружок кольору стану з буквою-ідентифікатором у центрі.
    """
    color  = _STATE_COLORS.get(state, (100, 100, 100, 255))
    label  = _STATE_LABELS.get(state, "?")
    size   = _ICON_SIZE

    img  = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Фон — заповнений еліпс з невеликим відступом
    margin = 4
    draw.ellipse(
        [margin, margin, size[0] - margin, size[1] - margin],
        fill=color,
    )

    # Тонка рамка для чіткості на будь-якому фоні
    draw.ellipse(
        [margin, margin, size[0] - margin, size[1] - margin],
        outline=(255, 255, 255, 180),
        width=2,
    )

    # Буква по центру
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except (IOError, OSError):
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (size[0] - text_w) // 2 - bbox[0]
    y = (size[1] - text_h) // 2 - bbox[1]
    draw.text((x, y), label, fill=(255, 255, 255, 255), font=font)

    return img


def _load_or_generate_icon(state: str) -> Image.Image:
    """
    Завантажує PNG із assets/ або генерує іконку на льоту.

    Args:
        state: Рядковий ідентифікатор стану ('IDLE', 'RECORDING', ...).

    Returns:
        PIL Image у режимі RGBA.
    """
    filename = _ICON_FILES.get(state, "icon_idle.png")
    path     = _ASSETS_DIR / filename

    if path.exists():
        try:
            img = Image.open(path).convert("RGBA")
            img = img.resize(_ICON_SIZE, Image.LANCZOS)
            logger.debug("TrayApp: іконка завантажена з %s", path)
            return img
        except Exception as exc:
            logger.warning(
                "TrayApp: не вдалося завантажити %s (%s), генерую авто-іконку.",
                path, exc,
            )

    logger.debug("TrayApp: генерую авто-іконку для стану '%s'.", state)
    return _generate_icon_image(state)


# ─────────────────────────────────────────────────────────────────────────────
# Клас TrayApp
# ─────────────────────────────────────────────────────────────────────────────

class TrayApp:
    """
    Системний трей-додаток на базі pystray.Icon.

    Args:
        config:          Словник конфігурації з config.json.
        on_quit:         Callback при виборі "Вихід" у меню.
        on_toggle_ai:    Callback(enabled: bool) при перемиканні AI-корекції.
        ai_enabled_ref:  Callable[[], bool] — повертає поточний стан AI (для чекбоксу).
        on_open_config:  Callback при "Налаштування" (за замовчуванням — блокнот).
    """

    def __init__(
        self,
        config:          dict,
        on_quit:         Callable[[], None] | None = None,
        on_toggle_ai:    Callable[[bool], None] | None = None,
        ai_enabled_ref:  Callable[[], bool] | None = None,
        on_open_config:  Callable[[], None] | None = None,
    ) -> None:
        self._config         = config
        self._on_quit        = on_quit
        self._on_toggle_ai   = on_toggle_ai
        self._ai_enabled_ref = ai_enabled_ref or (lambda: True)
        self._on_open_config = on_open_config

        self._state          = TrayState.IDLE
        self._state_lock     = threading.Lock()

        # Кеш іконок — завантажуємо один раз при старті
        self._icon_cache: dict[str, Image.Image] = self._preload_icons()

        # Будуємо pystray.Icon
        self._icon: Icon = self._build_icon()

        logger.info("TrayApp: ініціалізовано.")

    # ── Публічні методи ───────────────────────────────────────────────────────

    def set_state(self, state: str) -> None:
        """
        Змінює поточний стан трею та оновлює іконку.

        Args:
            state: 'IDLE' | 'RECORDING' | 'PROCESSING' | 'ERROR'
        """
        try:
            new_state = TrayState(state.upper())
        except ValueError:
            logger.warning(
                "TrayApp: невідомий стан '%s', використовую IDLE.", state
            )
            new_state = TrayState.IDLE

        with self._state_lock:
            if self._state == new_state:
                return
            self._state = new_state

        logger.info("TrayApp: стан -> %s", new_state.value)

        # Оновлюємо іконку та заголовок (thread-safe через pystray API)
        new_image = self._icon_cache.get(new_state.value)
        if new_image is None:
            new_image = _load_or_generate_icon(new_state.value)

        try:
            self._icon.icon  = new_image
            self._icon.title = f"{APP_NAME} — {new_state.display_name()}"
            self._icon.update_menu()
        except Exception as exc:
            logger.error("TrayApp: помилка оновлення іконки: %s", exc)

    def notify(self, message: str, title: str | None = None) -> None:
        """
        Показує Windows Toast-сповіщення.

        Args:
            message: Текст сповіщення (основний вміст).
            title:   Заголовок (за замовчуванням — APP_NAME).
        """
        if not message:
            return

        notify_title = title or APP_NAME

        try:
            if self._icon.HAS_NOTIFICATION:
                self._icon.notify(message=message, title=notify_title)
                logger.debug(
                    "TrayApp: Toast надіслано: [%s] %s", notify_title, message[:60]
                )
            else:
                logger.warning(
                    "TrayApp: pystray не підтримує сповіщення на цій платформі. "
                    "Повідомлення: %s", message,
                )
        except Exception as exc:
            logger.error("TrayApp: помилка відправки Toast: %s", exc)

    def run(self) -> None:
        """
        Запускає трей у поточному потоці (блокуючий режим).
        Використовується у main.py як головний цикл.

        Завершується коли користувач вибирає "Вихід" або викликається stop().
        """
        logger.info("TrayApp: запуск (блокуючий режим)...")
        try:
            self._icon.run()
        except Exception as exc:
            logger.error("TrayApp: помилка у run(): %s", exc, exc_info=True)

    def run_detached(self) -> None:
        """
        Запускає трей у фоновому потоці (неблокуючий режим).
        Корисно для тестування або якщо головний потік зайнятий іншим.
        """
        logger.info("TrayApp: запуск (detached режим)...")
        try:
            self._icon.run_detached()
        except Exception as exc:
            logger.error("TrayApp: помилка у run_detached(): %s", exc, exc_info=True)

    def stop(self) -> None:
        """
        Зупиняє трей-іконку та звільняє ресурси (graceful shutdown).
        Безпечно викликати з будь-якого потоку.
        """
        logger.info("TrayApp: зупинка...")
        try:
            self._icon.stop()
        except Exception as exc:
            logger.error("TrayApp: помилка при зупинці: %s", exc)

    @property
    def current_state(self) -> TrayState:
        """Поточний стан трею (thread-safe)."""
        with self._state_lock:
            return self._state

    # ── Побудова Icon та меню ─────────────────────────────────────────────────

    def _build_icon(self) -> Icon:
        """Будує та повертає pystray.Icon з меню та початковою іконкою."""
        initial_image = self._icon_cache.get("IDLE", _generate_icon_image("IDLE"))

        icon = Icon(
            name  = APP_NAME,
            icon  = initial_image,
            title = f"{APP_NAME} — {TrayState.IDLE.display_name()}",
            menu  = self._build_menu(),
        )
        return icon

    def _build_menu(self) -> Menu:
        """
        Будує контекстне меню правого кліку.

        Меню є динамічним — текст статусу та стан чекбоксу AI
        зчитуються з поточного стану при кожному відкритті.
        """
        return Menu(
            # ── Статус (нечутливий, тільки для відображення) ──────────────────
            MenuItem(
                text    = lambda _: f"Стан: {self._state.display_name()}",
                action  = None,
                enabled = False,
            ),

            Menu.SEPARATOR,

            # ── AI Корекція (чекбокс) ──────────────────────────────────────────
            MenuItem(
                text    = "AI Корекція",
                action  = self._on_menu_toggle_ai,
                checked = lambda _: self._ai_enabled_ref(),
            ),

            Menu.SEPARATOR,

            # ── Налаштування ──────────────────────────────────────────────────
            MenuItem(
                text   = "Налаштування (config.json)",
                action = self._on_menu_open_config,
            ),

            # ── Відкрити лог ──────────────────────────────────────────────────
            MenuItem(
                text    = "Відкрити лог",
                action  = self._on_menu_open_log,
                enabled = lambda _: _LOG_PATH.exists(),
            ),

            Menu.SEPARATOR,

            # ── Вихід ─────────────────────────────────────────────────────────
            MenuItem(
                text    = "Вихід",
                action  = self._on_menu_quit,
                default = True,   # подвійний клік → вихід
            ),
        )

    # ── Обробники меню ────────────────────────────────────────────────────────

    def _on_menu_toggle_ai(self, icon: Icon, item: MenuItem) -> None:
        """Перемикає AI-корекцію та оновлює чекбокс у меню."""
        current = self._ai_enabled_ref()
        new_val = not current
        logger.info(
            "TrayApp: меню -> AI Корекція: %s -> %s",
            "ON" if current else "OFF",
            "ON" if new_val else "OFF",
        )
        if self._on_toggle_ai:
            try:
                self._on_toggle_ai(new_val)
            except Exception as exc:
                logger.error("TrayApp: помилка on_toggle_ai callback: %s", exc)

        # Перемальовуємо меню щоб оновити стан чекбоксу
        icon.update_menu()

    def _on_menu_open_config(self, icon: Icon, item: MenuItem) -> None:
        """Відкриває config.json у Блокноті (або через custom callback)."""
        if self._on_open_config:
            try:
                self._on_open_config()
                return
            except Exception as exc:
                logger.error("TrayApp: помилка on_open_config callback: %s", exc)

        # Дефолт: відкриваємо Блокнот
        target = str(_CONFIG_PATH) if _CONFIG_PATH.exists() else str(_PROJECT_ROOT)
        self._open_in_editor(target)

    def _on_menu_open_log(self, icon: Icon, item: MenuItem) -> None:
        """Відкриває лог-файл у Блокноті."""
        if _LOG_PATH.exists():
            self._open_in_editor(str(_LOG_PATH))
        else:
            self.notify(
                "Лог-файл ще не створено. Запусти запис щонайменше раз.",
                title="Voice of Tone",
            )

    def _on_menu_quit(self, icon: Icon, item: MenuItem) -> None:
        """Обробляє вихід з програми."""
        logger.info("TrayApp: користувач вибрав 'Вихід'.")

        # Спочатку зупиняємо іконку
        icon.stop()

        # Викликаємо зовнішній shutdown callback
        if self._on_quit:
            try:
                self._on_quit()
            except Exception as exc:
                logger.error("TrayApp: помилка у on_quit callback: %s", exc)

    # ── Допоміжні методи ─────────────────────────────────────────────────────

    def _preload_icons(self) -> dict[str, Image.Image]:
        """
        Завантажує або генерує іконки для всіх станів при старті.
        Кешування запобігає затримкам при частій зміні стану.
        """
        cache: dict[str, Image.Image] = {}
        for state in TrayState:
            cache[state.value] = _load_or_generate_icon(state.value)
        logger.debug(
            "TrayApp: кеш іконок заповнено (%d шт.).", len(cache)
        )
        return cache

    @staticmethod
    def _open_in_editor(path: str) -> None:
        """Відкриває файл у Блокноті (notepad.exe) на Windows."""
        try:
            subprocess.Popen(["notepad.exe", path])
            logger.info("TrayApp: відкрито у Блокноті: %s", path)
        except FileNotFoundError:
            # notepad.exe не знайдено — використовуємо os.startfile
            try:
                os.startfile(path)
                logger.info("TrayApp: відкрито через os.startfile: %s", path)
            except Exception as exc:
                logger.error("TrayApp: не вдалося відкрити %s: %s", path, exc)
        except Exception as exc:
            logger.error("TrayApp: помилка запуску редактора: %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: tray_app ===\n")

    # ── Тест 1: генерація іконок ──────────────────────────────────────────────
    print("-- Тест 1: генерація іконок для всіх станів --")
    for state_name in ("IDLE", "RECORDING", "PROCESSING", "ERROR"):
        img = _generate_icon_image(state_name)
        assert img.size == _ICON_SIZE,    f"{state_name}: невірний розмір {img.size}"
        assert img.mode == "RGBA",        f"{state_name}: невірний режим {img.mode}"
        print(f"  [{state_name:10s}] {img.size} {img.mode} : OK")
    print("  Тест 1: PASSED\n")

    # ── Тест 2: _load_or_generate_icon (assets відсутні) ─────────────────────
    print("-- Тест 2: _load_or_generate_icon без файлів у assets/ --")
    for state_name in ("IDLE", "RECORDING", "PROCESSING"):
        img = _load_or_generate_icon(state_name)
        assert isinstance(img, Image.Image)
        print(f"  [{state_name:10s}] авто-іконка: OK")
    print("  Тест 2: PASSED\n")

    # ── Тест 3: _to_pynput_format конвертація станів ──────────────────────────
    print("-- Тест 3: TrayState.display_name() --")
    for state in TrayState:
        name = state.display_name()
        assert name, f"Порожнє ім'я для {state}"
        print(f"  {state.value:12s} -> {name!r}")
    print("  Тест 3: PASSED\n")

    # ── Тест 4: ініціалізація TrayApp (без запуску трею) ─────────────────────
    print("-- Тест 4: ініціалізація TrayApp --")
    ai_flag = [True]

    quit_called  = [False]
    toggle_calls = []

    def on_quit():
        quit_called[0] = True

    def on_toggle_ai(val: bool):
        ai_flag[0] = val
        toggle_calls.append(val)

    test_config = {"clipboard": {}, "ui": {"notifications": True}}

    app = TrayApp(
        config         = test_config,
        on_quit        = on_quit,
        on_toggle_ai   = on_toggle_ai,
        ai_enabled_ref = lambda: ai_flag[0],
    )
    print(f"  current_state: {app.current_state.value}")
    assert app.current_state == TrayState.IDLE
    print("  Тест 4: PASSED\n")

    # ── Тест 5: set_state ─────────────────────────────────────────────────────
    print("-- Тест 5: set_state() усі переходи --")
    for st in ("RECORDING", "PROCESSING", "ERROR", "IDLE"):
        app.set_state(st)
        assert app.current_state.value == st, f"Очікували {st}"
        print(f"  -> {st} : OK")

    # Невідомий стан -> IDLE
    app.set_state("UNKNOWN_STATE")
    assert app.current_state == TrayState.IDLE
    print("  -> UNKNOWN_STATE -> IDLE (fallback) : OK")
    print("  Тест 5: PASSED\n")

    # ── Тест 6: живий трей (5 секунд) ─────────────────────────────────────────
    print("-- Тест 6: живий трей (5 секунд) --")
    print("  Шукай іконку Voice of Tone у системному треї!")
    print("  Права кнопка -> меню: Статус / AI Корекція / Налаштування / Вихід")
    print("  Через 5 секунд трей закриється автоматично.\n")

    app2 = TrayApp(
        config         = test_config,
        on_quit        = lambda: print("  [quit] on_quit викликано"),
        on_toggle_ai   = lambda v: print(f"  [toggle_ai] AI = {v}"),
        ai_enabled_ref = lambda: ai_flag[0],
    )
    app2.run_detached()

    for i, state_cycle in enumerate(["IDLE", "RECORDING", "PROCESSING", "IDLE", "ERROR"]):
        time.sleep(1)
        app2.set_state(state_cycle)
        print(f"  [{i+1}s] стан -> {state_cycle}")

    # Сповіщення
    app2.notify("Тестова транскрипція завершена!", title="Voice of Tone Test")
    time.sleep(1)

    app2.stop()
    print("  Тест 6: завершено.\n")

    print("\n=== Self-test PASSED ===")
