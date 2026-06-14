"""
modules/hotkey_manager.py
──────────────────────────
Відповідає за:
  • Глобальне перехоплення гарячих клавіш (системний рівень, без фокусу вікна)
  • Прив'язку хоткеїв до callbacks AudioRecorder та AICorrector
  • Запуск/зупинку слухача у фоновому потоці (daemon thread)

Бібліотека: pynput.keyboard.GlobalHotKeys
  — не потребує прав адміністратора на Windows
  — використовує WinAPI SetWindowsHookEx(WH_KEYBOARD_LL)
  — thread-safe, daemon thread

Формат pynput: '<ctrl>+<shift>+space'  (дужки для спецклавіш)
Формат config: 'ctrl+shift+space'      (без дужок)
Конвертація виконується автоматично у _to_pynput_format().
"""

import io
import logging
import sys
import threading
from typing import Callable

from pynput import keyboard as pynput_keyboard
from pynput.keyboard import GlobalHotKeys, HotKey

# Примусово UTF-8 для stdout на Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Спеціальні клавіші pynput (вимагають дужок <...>) ────────────────────────
# Повний список взято з pynput.keyboard.Key enum
_PYNPUT_SPECIAL_KEYS: frozenset[str] = frozenset({
    "ctrl", "ctrl_l", "ctrl_r",
    "shift", "shift_l", "shift_r",
    "alt", "alt_l", "alt_r", "alt_gr",
    "cmd", "cmd_l", "cmd_r",
    "super", "meta",
    "enter", "return",
    "space", "tab", "backspace", "delete", "insert",
    "esc", "escape",
    "up", "down", "left", "right",
    "home", "end", "page_up", "page_down",
    "caps_lock", "num_lock", "scroll_lock", "print_screen", "pause",
    "f1",  "f2",  "f3",  "f4",  "f5",  "f6",
    "f7",  "f8",  "f9",  "f10", "f11", "f12",
    "f13", "f14", "f15", "f16", "f17", "f18",
    "f19", "f20",
    "media_play_pause", "media_volume_mute",
    "media_volume_down", "media_volume_up",
    "media_previous", "media_next",
})


# ─────────────────────────────────────────────────────────────────────────────
# Конвертер формату хоткею
# ─────────────────────────────────────────────────────────────────────────────

def _to_pynput_format(hotkey_str: str) -> str:
    """
    Конвертує рядок хоткею з формату config.json у формат pynput.

    Config:  'ctrl+shift+space'
    pynput:  '<ctrl>+<shift>+space'

    Правила:
      • Спецклавіші (з _PYNPUT_SPECIAL_KEYS) огортаються у <...>
      • Одиночні символи ('a', 'v', '1') залишаються як є
      • Регістр нечутливий (config може писати 'Ctrl')

    Args:
        hotkey_str: Рядок у форматі config ('ctrl+shift+space').

    Returns:
        Рядок у форматі pynput ('<ctrl>+<shift>+space').

    Raises:
        ValueError: якщо рядок порожній або частина неоднозначна.
    """
    if not hotkey_str or not hotkey_str.strip():
        raise ValueError(f"Порожній рядок хоткею: {hotkey_str!r}")

    parts = [p.strip().lower() for p in hotkey_str.split("+")]
    converted = []

    for part in parts:
        if not part:
            raise ValueError(
                f"Порожня частина у хоткеї {hotkey_str!r} (зайвий '+' ?)"
            )
        if part in _PYNPUT_SPECIAL_KEYS:
            converted.append(f"<{part}>")
        elif len(part) == 1:
            # Одиночний символ — передаємо без дужок
            converted.append(part)
        else:
            # Невідома назва — спробуємо як спецклавішу (може бути нова клавіша)
            logger.warning(
                "HotkeyManager: невідома клавіша %r у %r — "
                "огортаю у <...> як спецклавішу.",
                part, hotkey_str,
            )
            converted.append(f"<{part}>")

    return "+".join(converted)


def _safe_pynput_format(hotkey_str: str) -> str | None:
    """
    Обгортка над _to_pynput_format з перехопленням ValueError.
    Повертає None якщо конвертація неможлива.
    """
    try:
        pynput_str = _to_pynput_format(hotkey_str)
        # Валідація: пробуємо розібрати через HotKey.parse
        HotKey.parse(pynput_str)
        return pynput_str
    except ValueError as exc:
        logger.error(
            "HotkeyManager: некоректний хоткей %r -> %s. Пропускаю.",
            hotkey_str, exc,
        )
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Клас HotkeyManager
# ─────────────────────────────────────────────────────────────────────────────

class HotkeyManager:
    """
    Глобальний менеджер гарячих клавіш на базі pynput.GlobalHotKeys.

    Слухач запускається у daemon-потоці, щоб не блокувати main thread
    та автоматично завершуватись разом з головним процесом.

    Args:
        config:                Словник конфігурації з config.json.
        on_start_stop:         Callback для toggle старту/зупинки запису.
        on_cancel:             Callback для миттєвого скасування запису.
        on_toggle_ai:          Callback для вкл/викл AI-корекції.
        on_hotkey_error:       Необов'язковий callback(exc) при помилці.

    Attributes:
        is_running (bool): True якщо слухач активний.
    """

    def __init__(
        self,
        config:           dict,
        on_start_stop:    Callable[[], None] | None = None,
        on_cancel:        Callable[[], None] | None = None,
        on_toggle_ai:     Callable[[], None] | None = None,
        on_hotkey_error:  Callable[[Exception], None] | None = None,
    ) -> None:
        self._config          = config
        self._on_start_stop   = on_start_stop
        self._on_cancel       = on_cancel
        self._on_toggle_ai    = on_toggle_ai
        self._on_hotkey_error = on_hotkey_error

        self._listener: GlobalHotKeys | None = None
        self._lock = threading.Lock()

        # Зчитуємо хоткеї з config
        hk_cfg = config.get("hotkeys", {})
        self._hk_start_stop   = hk_cfg.get("start_stop_recording", "ctrl+shift+space")
        self._hk_cancel       = hk_cfg.get("cancel_recording",     "ctrl+shift+x")
        self._hk_toggle_ai    = hk_cfg.get("toggle_ai_correction", "ctrl+shift+a")

        logger.debug(
            "HotkeyManager: хоткеї з config: "
            "start_stop=%r, cancel=%r, toggle_ai=%r",
            self._hk_start_stop, self._hk_cancel, self._hk_toggle_ai,
        )

    # ── Публічні методи ───────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        """True якщо GlobalHotKeys listener активний."""
        with self._lock:
            return self._listener is not None and self._listener.is_alive()

    def register_all(self) -> bool:
        """
        Будує таблицю хоткеїв та запускає GlobalHotKeys у daemon-потоці.

        Якщо слухач вже запущений — зупиняє старий та перезапускає
        (корисно після зміни config).

        Returns:
            True якщо слухач успішно запущено, False при помилці.
        """
        if self.is_running:
            logger.info("HotkeyManager: слухач вже запущений, перезапускаю...")
            self.unregister_all()

        hotkey_map = self._build_hotkey_map()
        if not hotkey_map:
            logger.error(
                "HotkeyManager: жодного валідного хоткею не знайдено. "
                "Перевір config.json секцію hotkeys."
            )
            return False

        try:
            listener = GlobalHotKeys(hotkey_map)
            listener.daemon = True   # автозавершення разом з головним процесом
            listener.start()
            listener.wait()          # чекаємо поки слухач стане готовим

            with self._lock:
                self._listener = listener

            logger.info(
                "HotkeyManager: запущено %d хоткеїв: %s",
                len(hotkey_map),
                ", ".join(hotkey_map.keys()),
            )
            return True

        except Exception as exc:
            logger.error(
                "HotkeyManager: не вдалося запустити GlobalHotKeys: %s",
                exc, exc_info=True,
            )
            self._fire_error(exc)
            return False

    def unregister_all(self) -> None:
        """
        Зупиняє GlobalHotKeys listener та звільняє системний хук.

        Безпечно викликати якщо слухач вже зупинений (no-op).
        """
        with self._lock:
            listener = self._listener
            self._listener = None

        if listener is None:
            logger.debug("HotkeyManager: unregister_all() — слухач не запущений.")
            return

        try:
            listener.stop()
            # Чекаємо завершення потоку, але не більше 2 секунд
            listener.join(timeout=2.0)
            if listener.is_alive():
                logger.warning(
                    "HotkeyManager: потік GlobalHotKeys не завершився за 2с."
                )
            else:
                logger.info("HotkeyManager: слухач зупинено.")
        except Exception as exc:
            logger.error(
                "HotkeyManager: помилка при зупинці слухача: %s", exc
            )

    def update_callbacks(
        self,
        on_start_stop:   Callable[[], None] | None = None,
        on_cancel:       Callable[[], None] | None = None,
        on_toggle_ai:    Callable[[], None] | None = None,
    ) -> None:
        """
        Оновлює callbacks без перезапуску слухача.
        Передавай лише ті callbacks, які треба замінити.
        """
        if on_start_stop is not None:
            self._on_start_stop = on_start_stop
        if on_cancel is not None:
            self._on_cancel = on_cancel
        if on_toggle_ai is not None:
            self._on_toggle_ai = on_toggle_ai
        logger.debug("HotkeyManager: callbacks оновлено.")

    # ── Побудова мапи хоткеїв ─────────────────────────────────────────────────

    def _build_hotkey_map(self) -> dict[str, Callable]:
        """
        Конвертує хоткеї з config-формату у pynput-формат та
        прив'язує безпечні (захищені try-except) callback-обгортки.

        Returns:
            Словник {pynput_hotkey_str: safe_callback} для GlobalHotKeys.
        """
        raw_bindings: list[tuple[str, Callable[[], None] | None, str]] = [
            (self._hk_start_stop, self._on_start_stop, "start_stop_recording"),
            (self._hk_cancel,     self._on_cancel,     "cancel_recording"),
            (self._hk_toggle_ai,  self._on_toggle_ai,  "toggle_ai_correction"),
        ]

        hotkey_map: dict[str, Callable] = {}

        for raw_key, callback, name in raw_bindings:
            pynput_key = _safe_pynput_format(raw_key)
            if pynput_key is None:
                # Помилку вже залоговано у _safe_pynput_format
                continue

            if callback is None:
                logger.debug(
                    "HotkeyManager: %s (%s) — callback не заданий, пропускаю.",
                    name, pynput_key,
                )
                continue

            # Перевірка на дублікат pynput-рядка
            if pynput_key in hotkey_map:
                logger.warning(
                    "HotkeyManager: дублікат хоткею %r для %s — пропускаю.",
                    pynput_key, name,
                )
                continue

            # Обгортаємо callback у захисну функцію
            hotkey_map[pynput_key] = self._make_safe_callback(callback, name, raw_key)
            logger.debug(
                "HotkeyManager: %s -> %r зареєстровано.", name, pynput_key
            )

        return hotkey_map

    def _make_safe_callback(
        self,
        callback:  Callable[[], None],
        name:      str,
        raw_key:   str,
    ) -> Callable[[], None]:
        """
        Огортає callback у try-except щоб виняток у callback
        не вбив потік GlobalHotKeys.

        Додає логування моменту натискання.
        """
        def _safe_wrapper() -> None:
            logger.info(
                "HotkeyManager: хоткей спрацював [%s] (%s)", name, raw_key
            )
            try:
                callback()
            except Exception as exc:
                logger.error(
                    "HotkeyManager: помилка у callback '%s': %s",
                    name, exc, exc_info=True,
                )
                self._fire_error(exc)

        # Зберігаємо ім'я для зручності налагодження
        _safe_wrapper.__name__ = f"_hotkey_{name}"
        return _safe_wrapper

    def _fire_error(self, exc: Exception) -> None:
        """Передає виняток у зовнішній on_hotkey_error callback."""
        if self._on_hotkey_error:
            try:
                self._on_hotkey_error(exc)
            except Exception as cb_exc:
                logger.error(
                    "HotkeyManager: помилка у on_hotkey_error callback: %s", cb_exc
                )


# ─────────────────────────────────────────────────────────────────────────────
# Self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: hotkey_manager ===\n")

    # ── Тест 1: конвертер формату ─────────────────────────────────────────────
    print("-- Тест 1: _to_pynput_format() --")
    cases = [
        ("ctrl+shift+space", "<ctrl>+<shift>+<space>"),
        ("ctrl+shift+x",     "<ctrl>+<shift>+x"),
        ("ctrl+shift+a",     "<ctrl>+<shift>+a"),
        ("ctrl+v",           "<ctrl>+v"),
        ("alt+f4",           "<alt>+<f4>"),
    ]
    all_ok = True
    for inp, expected in cases:
        result = _to_pynput_format(inp)
        status = "OK" if result == expected else f"FAIL (got {result!r})"
        print(f"  {inp!r:30s} -> {result!r:30s} [{status}]")
        if result != expected:
            all_ok = False
    assert all_ok, "Конвертер формату має бути правильним"
    print("  Тест 1: PASSED\n")

    # ── Тест 2: некоректний хоткей не ламає систему ───────────────────────────
    print("-- Тест 2: некоректний хоткей -> None (не кидає виняток) --")
    result_bad = _safe_pynput_format("")
    assert result_bad is None, "Порожній рядок має повернути None"
    print(f"  Порожній рядок -> {result_bad} : OK\n")

    # ── Тест 3: ініціалізація з усіма callbacks ───────────────────────────────
    print("-- Тест 3: ініціалізація HotkeyManager --")
    events: list[str] = []

    test_config = {
        "hotkeys": {
            "start_stop_recording": "ctrl+shift+space",
            "cancel_recording":     "ctrl+shift+x",
            "toggle_ai_correction": "ctrl+shift+a",
        }
    }

    hm = HotkeyManager(
        config        = test_config,
        on_start_stop = lambda: events.append("start_stop"),
        on_cancel     = lambda: events.append("cancel"),
        on_toggle_ai  = lambda: events.append("toggle_ai"),
    )
    print(f"  is_running (до register_all): {hm.is_running}")
    assert not hm.is_running
    print("  Ініціалізація: OK\n")

    # ── Тест 4: реєстрація та зупинка слухача ────────────────────────────────
    print("-- Тест 4: register_all() / unregister_all() --")
    ok = hm.register_all()
    print(f"  register_all() -> {ok}")
    assert ok, "register_all() має повернути True"
    print(f"  is_running: {hm.is_running}")
    assert hm.is_running, "Після register_all() слухач має бути активний"

    time.sleep(0.2)   # даємо потоку стабілізуватися

    hm.unregister_all()
    time.sleep(0.2)
    print(f"  is_running після unregister_all(): {hm.is_running}")
    assert not hm.is_running, "Після unregister_all() слухач має бути зупинений"
    print("  Тест 4: PASSED\n")

    # ── Тест 5: подвійний unregister (no-op) ─────────────────────────────────
    print("-- Тест 5: подвійний unregister_all() (має бути no-op) --")
    hm.unregister_all()
    hm.unregister_all()
    print("  Подвійний unregister: OK\n")

    # ── Тест 6: живий тест хоткеїв ───────────────────────────────────────────
    print("-- Тест 6: живий тест глобальних хоткеїв --")
    print("  Натисни Ctrl+Shift+Space, Ctrl+Shift+X або Ctrl+Shift+A протягом 8 секунд.")
    print("  (або просто чекай — тест завершиться автоматично)\n")

    hm2 = HotkeyManager(
        config        = test_config,
        on_start_stop = lambda: print("  >> EVENT: start_stop triggered!"),
        on_cancel     = lambda: print("  >> EVENT: cancel triggered!"),
        on_toggle_ai  = lambda: print("  >> EVENT: toggle_ai triggered!"),
    )
    hm2.register_all()
    time.sleep(8)
    hm2.unregister_all()
    print("  Тест 6: завершено (перевір виводи вище)\n")

    print("\n=== Self-test PASSED ===")
