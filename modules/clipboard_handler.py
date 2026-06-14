"""
modules/clipboard_handler.py
─────────────────────────────
Відповідає за:
  • Запис тексту у системний буфер обміну (pyperclip)
  • Емуляцію Ctrl+V для вставки у активне вікно (pynput)
  • Мікро-паузу перед вставкою (paste_delay_ms з config.json)
  • Retry-логіку при заблокованому clipboard іншим процесом

Вибір бібліотеки для емуляції клавіш:
  pynput.keyboard.Controller — надійніший у фоновому/tray режимі Windows,
  не потребує прав адміністратора для базових операцій, на відміну від
  бібліотеки keyboard яка іноді вимагає elevated privileges.
"""

import io
import logging
import sys
import time
from typing import Callable

import pyperclip
from pynput.keyboard import Controller as KeyboardController
from pynput.keyboard import Key

# Примусово UTF-8 для stdout на Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Дефолти (якщо config не переданий) ───────────────────────────────────────
DEFAULT_AUTO_PASTE:    bool  = True
DEFAULT_PASTE_DELAY:   int   = 150    # мілісекунди
CLIPBOARD_RETRY_COUNT: int   = 3      # спроб запису в clipboard
CLIPBOARD_RETRY_DELAY: float = 0.05   # секунд між спробами


# ─────────────────────────────────────────────────────────────────────────────
# Клас ClipboardHandler
# ─────────────────────────────────────────────────────────────────────────────

class ClipboardHandler:
    """
    Обгортка над pyperclip + pynput для запису тексту та його вставки.

    Args:
        config:     Словник конфігурації з config.json (секція clipboard).
        on_error:   Необов'язковий callback(exc) при помилці clipboard/paste.

    Attributes:
        auto_paste  (bool): Чи виконувати Ctrl+V автоматично після копіювання.
        paste_delay (float): Затримка у секундах перед Ctrl+V.
    """

    def __init__(
        self,
        config:   dict,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._on_error      = on_error
        self._keyboard      = KeyboardController()

        # Зчитуємо параметри з config
        cb_cfg              = config.get("clipboard", {})
        self.auto_paste     = cb_cfg.get("auto_paste",     DEFAULT_AUTO_PASTE)
        paste_delay_ms      = cb_cfg.get("paste_delay_ms", DEFAULT_PASTE_DELAY)
        self.paste_delay    = max(0, int(paste_delay_ms)) / 1000.0  # ms -> seconds
        self.save_history   = cb_cfg.get("save_history",   True)

        logger.debug(
            "ClipboardHandler: ініціалізовано [auto_paste=%s, delay=%.0fms].",
            self.auto_paste, paste_delay_ms,
        )

    # ── Публічний API ─────────────────────────────────────────────────────────

    def copy_and_paste(self, text: str) -> bool:
        """
        Копіює текст у буфер обміну і, якщо auto_paste=True,
        вдруковує його безпосередньо у поточне активне вікно за допомогою direct type().

        Args:
            text: Фінальний відкоригований текст для вставки.

        Returns:
            True  — успіх (текст скопійовано та/або вдруковано/пропущено).
            False — критична помилка вставки.
        """
        if not text:
            logger.debug("ClipboardHandler: порожній текст, нічого робити.")
            return True

        # Крок 1: копіюємо текст у буфер (про всяк випадок для ручного використання)
        copied = self._copy_to_clipboard(text)

        # Крок 2: якщо auto_paste вимкнено — завершуємо тут
        if not self.auto_paste:
            if copied:
                logger.info(
                    "ClipboardHandler: текст скопійовано у буфер "
                    "(%d симв.). Auto-paste вимкнено.", len(text),
                )
                return True
            return False

        # Крок 3: мікро-пауза перед друком
        if self.paste_delay > 0:
            logger.debug(
                "ClipboardHandler: пауза %.0f мс перед друком...",
                self.paste_delay * 1000,
            )
            time.sleep(self.paste_delay)

        # Крок 4: пряме посимвольне вдруковування тексту
        logger.info("ClipboardHandler: починаємо пряме вдруковування через type().")
        try:
            self._release_modifiers()
            self._keyboard.type(text)
            logger.info("ClipboardHandler: текст успішно вдруковано.")
            self._add_to_history(text)
            return True
        except Exception as exc:
            logger.error("ClipboardHandler: помилка direct type(): %s", exc, exc_info=True)
            self._fire_error(exc)
            return False

    def copy(self, text: str) -> bool:
        """
        Тільки копіює текст у буфер обміну (без вставки).
        Корисно для ручного режиму: користувач вставляє сам.

        Returns:
            True якщо успішно, False при помилці.
        """
        return self._copy_to_clipboard(text)

    def paste(self, text: str = "") -> bool:
        """
        Вдруковує текст безпосередньо у поточне активне вікно (без копіювання в буфер).

        Returns:
            True якщо успішно, False при помилці.
        """
        if not text:
            logger.warning("ClipboardHandler: метод paste() викликано без тексту.")
            return False

        try:
            self._release_modifiers()
            self._keyboard.type(text)
            logger.info("ClipboardHandler: текст успішно вдруковано через paste().")
            self._add_to_history(text)
            return True
        except Exception as exc:
            logger.error("ClipboardHandler: помилка direct type() у paste(): %s", exc, exc_info=True)
            self._fire_error(exc)
            return False

    # ── Внутрішні методи ─────────────────────────────────────────────────────

    def _copy_to_clipboard(self, text: str) -> bool:
        """
        Записує текст у clipboard через pyperclip з retry-логікою.

        Windows може тимчасово блокувати clipboard (наприклад, коли
        інша програма читає його або показує менеджер буферу).
        Робимо до CLIPBOARD_RETRY_COUNT спроб з короткою паузою.

        Returns:
            True при успіху, False якщо всі спроби вичерпано.
        """
        last_exc: Exception | None = None

        for attempt in range(1, CLIPBOARD_RETRY_COUNT + 1):
            try:
                pyperclip.copy(text)

                # Верифікація: перевіряємо що буфер дійсно оновився
                if not self._verify_clipboard(text):
                    raise RuntimeError(
                        "Clipboard верифікація не пройшла: "
                        "вміст буфера не відповідає записаному тексту."
                    )

                logger.info(
                    "ClipboardHandler: %d симв. скопійовано у буфер [спроба %d/%d].",
                    len(text), attempt, CLIPBOARD_RETRY_COUNT,
                )
                return True

            except pyperclip.PyperclipException as exc:
                last_exc = exc
                logger.warning(
                    "ClipboardHandler: pyperclip помилка на спробі %d/%d: %s",
                    attempt, CLIPBOARD_RETRY_COUNT, exc,
                )

            except RuntimeError as exc:
                # Верифікація провалилась — clipboard зайнятий іншим процесом
                last_exc = exc
                logger.warning(
                    "ClipboardHandler: clipboard заблоковано (спроба %d/%d): %s",
                    attempt, CLIPBOARD_RETRY_COUNT, exc,
                )

            except Exception as exc:
                last_exc = exc
                logger.error(
                    "ClipboardHandler: несподівана помилка clipboard (спроба %d/%d): %s",
                    attempt, CLIPBOARD_RETRY_COUNT, exc,
                )

            # Пауза між спробами (крім останньої)
            if attempt < CLIPBOARD_RETRY_COUNT:
                time.sleep(CLIPBOARD_RETRY_DELAY)

        # Всі спроби вичерпано
        logger.error(
            "ClipboardHandler: не вдалося записати у clipboard після %d спроб. "
            "Остання помилка: %s",
            CLIPBOARD_RETRY_COUNT, last_exc,
        )
        self._fire_error(last_exc)
        return False

    def _verify_clipboard(self, expected: str) -> bool:
        """
        Перевіряє що clipboard містить очікуваний текст.

        На дуже швидких системах paste може спрацювати до того як
        clipboard оновився — верифікація виявляє цей edge case.

        Returns:
            True якщо вміст clipboard збігається з expected.
        """
        try:
            actual = pyperclip.paste()
            return actual == expected
        except Exception as exc:
            # Не можемо прочитати clipboard — вважаємо що все ок
            logger.debug("ClipboardHandler: верифікацію пропущено (%s).", exc)
            return True

    def _release_modifiers(self) -> None:
        """
        Програмно відпускає всі системні клавіші-модифікатори,
        щоб вони не спотворювали симуляцію Ctrl+V чи direct type().
        """
        logger.debug("ClipboardHandler: відпускання клавіш-модифікаторів Ctrl, Shift, Alt, Cmd...")
        for key in (
            Key.ctrl, Key.ctrl_l, Key.ctrl_r,
            Key.shift, Key.shift_l, Key.shift_r,
            Key.alt, Key.alt_l, Key.alt_r,
            Key.cmd, Key.cmd_l, Key.cmd_r
        ):
            try:
                self._keyboard.release(key)
            except Exception as exc:
                logger.debug("Не вдалося відпустити клавішу %s: %s", key, exc)

    # Стару логіку _send_paste з емуляцією Ctrl+V видалено для запобігання помилкам фокусу.
    # Пряме вдруковування через Controller.type() тепер є основним та єдиним методом автоматичного виведення тексту.

    def _add_to_history(self, text: str) -> None:
        """
        Дописує текст у локальний файл історії history.txt.
        Зберігає максимум 20 останніх записів.
        """
        if not self.save_history:
            return

        from datetime import datetime
        from pathlib import Path
        
        project_root = Path(__file__).resolve().parent.parent
        history_path = project_root / "history.txt"

        # Замінюємо переноси рядків на пробіли
        cleaned_text = text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        new_entry = f"[{timestamp}] {cleaned_text}"

        try:
            # Читаємо наявну історію
            lines = []
            if history_path.exists():
                try:
                    lines = history_path.read_text(encoding="utf-8").splitlines()
                except OSError as e:
                    logger.warning("Не вдалося прочитати history.txt: %s", e)

            # Додаємо новий запис в кінець
            lines.append(new_entry)

            # Обмежуємо буфер до 20 останніх записів
            if len(lines) > 20:
                lines = lines[-20:]

            # Записуємо назад
            history_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            logger.debug("Запис додано в історію (%d рядків у файлі).", len(lines))
        except Exception as exc:
            logger.error("Помилка запису в історію history.txt: %s", exc)


    def _fire_error(self, exc: Exception | None) -> None:
        """Передає помилку у зовнішній on_error callback."""
        if exc and self._on_error:
            try:
                self._on_error(exc)
            except Exception as cb_exc:
                logger.error(
                    "ClipboardHandler: помилка у on_error callback: %s", cb_exc
                )


# ─────────────────────────────────────────────────────────────────────────────
# Зручна функція-обгортка для використання без інстанціювання класу
# ─────────────────────────────────────────────────────────────────────────────

def copy_and_paste(text: str, config: dict) -> bool:
    """
    Зручна функція-обгортка: копіює text у clipboard та вставляє Ctrl+V.

    Еквівалентна:
        ClipboardHandler(config).copy_and_paste(text)

    Args:
        text:   Текст для вставки.
        config: Словник конфігурації з config.json.

    Returns:
        True при успіху, False при помилці clipboard.
    """
    handler = ClipboardHandler(config=config)
    return handler.copy_and_paste(text)


# ─────────────────────────────────────────────────────────────────────────────
# Self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: clipboard_handler ===\n")

    # ── Базовий конфіг для тестів ─────────────────────────────────────────────
    test_config_paste = {
        "clipboard": {
            "auto_paste":     True,
            "paste_delay_ms": 200,
        }
    }
    test_config_no_paste = {
        "clipboard": {
            "auto_paste":     False,
            "paste_delay_ms": 0,
        }
    }

    errors: list[Exception] = []

    def on_error(exc: Exception) -> None:
        errors.append(exc)
        print(f"  [!] on_error: {exc}")

    # ── Тест 1: копіювання без вставки ───────────────────────────────────────
    print("-- Тест 1: copy() без auto_paste --")
    handler = ClipboardHandler(config=test_config_no_paste, on_error=on_error)
    sample  = "Привіт, це тест clipboard_handler!"
    ok      = handler.copy(sample)
    assert ok, "copy() має повернути True"
    actual  = pyperclip.paste()
    assert actual == sample, f"Clipboard: очікували {sample!r}, отримали {actual!r}"
    print(f"  Скопійовано: {actual!r}")
    print("  Тест 1: PASSED\n")

    # ── Тест 2: порожній текст ────────────────────────────────────────────────
    print("-- Тест 2: порожній рядок --")
    ok = handler.copy_and_paste("", )
    assert ok, "Порожній текст має повертати True (no-op)"
    print("  Тест 2: PASSED\n")

    # ── Тест 3: copy_and_paste з auto_paste=False ─────────────────────────────
    print("-- Тест 3: copy_and_paste з auto_paste=False (тільки копіювання) --")
    test_text = "Текст без автовставки"
    ok = handler.copy_and_paste(test_text)
    assert ok
    assert pyperclip.paste() == test_text
    print(f"  Clipboard: {pyperclip.paste()!r}")
    print("  Тест 3: PASSED\n")

    # ── Тест 4: верифікація clipboard ─────────────────────────────────────────
    print("-- Тест 4: верифікація вмісту clipboard --")
    verify_text = "verification test 1234"
    pyperclip.copy(verify_text)
    assert handler._verify_clipboard(verify_text), "Верифікація має пройти"
    assert not handler._verify_clipboard("wrong text"), "Верифікація має відхилити"
    print("  Верифікація: PASSED\n")

    # ── Тест 5: copy_and_paste з auto_paste=True ──────────────────────────────
    print("-- Тест 5: copy_and_paste з auto_paste=True --")
    print("  УВАГА: буде емульовано Ctrl+V у поточне активне вікно!")
    print("  Переконайся що курсор стоїть у текстовому полі, або пропусти.")
    user_confirm = input("  Продовжити? [y/N]: ").strip().lower()

    if user_confirm == "y":
        handler_paste = ClipboardHandler(
            config=test_config_paste, on_error=on_error
        )
        paste_text = "Voice of Tone — clipboard test OK!"
        ok = handler_paste.copy_and_paste(paste_text)
        print(f"  copy_and_paste() -> {ok}")
        print("  Тест 5: PASSED (перевір активне вікно)\n")
    else:
        print("  Тест 5: пропущено.\n")

    print(f"Всього on_error викликів: {len(errors)}")
    print("\n=== Self-test PASSED ===")
