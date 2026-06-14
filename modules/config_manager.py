"""
modules/config_manager.py
─────────────────────────
Відповідає за:
  • Завантаження / збереження config.json
  • Завантаження .env через python-dotenv
  • Валідацію наявності GEMINI_API_KEY при старті
"""

import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Примусово UTF-8 для stdout на Windows (cp1251 не підтримує emoji/кирилицю в деяких середовищах)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер модуля ─────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Шляхи ────────────────────────────────────────────────────────────────────
# Директорія проекту — на один рівень вище папки modules/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH   = _PROJECT_ROOT / "config.json"
ENV_PATH      = _PROJECT_ROOT / ".env"

# ── Дефолтна конфігурація ────────────────────────────────────────────────────
DEFAULT_CONFIG: dict[str, Any] = {
    "hotkeys": {
        "start_stop_recording": "ctrl+shift+space",
        "cancel_recording":     "ctrl+shift+x",
        "toggle_ai_correction": "ctrl+shift+a",
    },
    "language": {
        "input":  "uk",
        "output": "uk",
    },

    "ai_correction": {
        "enabled":         True,
        "prompt_template": (
            "Виправ граматику та пунктуацію тексту, зберігши оригінальний "
            "зміст та стиль. Поверни лише виправлений текст без пояснень: {text}"
        ),
    },
    "clipboard": {
        "auto_paste":     True,
        "paste_delay_ms": 150,
        "save_history":   True,
    },
    "ui": {
        "notifications": True,
        "log_level":     "INFO",
    },
}

_PLACEHOLDER_KEY = "your_gemini_api_key_here"


# ─────────────────────────────────────────────────────────────────────────────
# Внутрішні допоміжні функції
# ─────────────────────────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """
    Рекурсивно об'єднує два словники.
    Значення з `override` мають пріоритет над `base`.
    Забезпечує наявність нових ключів DEFAULT_CONFIG після оновлення програми.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _write_config(config: dict) -> None:
    """Атомарний запис конфігурації через тимчасовий файл."""
    tmp_path = CONFIG_PATH.with_suffix(".json.tmp")
    try:
        tmp_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(CONFIG_PATH)  # атомарна заміна на Windows
    except OSError:
        # якщо атомарна заміна не вдалась — прибираємо tmp
        if tmp_path.exists():
            tmp_path.unlink()
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Публічний API
# ─────────────────────────────────────────────────────────────────────────────

def load_config() -> dict[str, Any]:
    """
    Читає config.json та повертає словник конфігурації.

    • Якщо файл відсутній — створює його з DEFAULT_CONFIG та повертає дефолт.
    • Якщо JSON пошкоджений — логує попередження, перезаписує дефолтом.
    • Завжди виконує deep-merge з DEFAULT_CONFIG, щоб нові ключі
      не зникали після оновлення програми.

    Returns:
        dict: Повна конфігурація програми.
    """
    if not CONFIG_PATH.exists():
        logger.warning(
            "config.json не знайдено. Створюю файл з дефолтними налаштуваннями: %s",
            CONFIG_PATH,
        )
        _write_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()

    try:
        raw = CONFIG_PATH.read_text(encoding="utf-8")
        loaded: dict = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error(
            "config.json пошкоджений (%s). Відновлюю з дефолтних налаштувань.",
            exc,
        )
        _write_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()
    except OSError as exc:
        logger.error("Неможливо прочитати config.json: %s. Використовую дефолт.", exc)
        return DEFAULT_CONFIG.copy()

    # Merge: дефолт як база + збережені налаштування зверху
    merged = _deep_merge(DEFAULT_CONFIG, loaded)

    # Якщо merge додав нові поля — зберігаємо оновлений файл
    if merged != loaded:
        logger.info("config.json доповнено новими дефолтними полями та збережено.")
        _write_config(merged)

    logger.debug("config.json завантажено: %s", CONFIG_PATH)
    return merged


def save_config(config: dict) -> bool:
    """
    Безпечно записує оновлений словник конфігурації у config.json.

    Використовує атомарний запис через тимчасовий файл, щоб запобігти
    пошкодженню даних при раптовому завершенні програми.

    Args:
        config: Словник конфігурації для збереження.

    Returns:
        True  — якщо збережено успішно.
        False — якщо сталася помилка запису.
    """
    try:
        _write_config(config)
        logger.debug("config.json збережено: %s", CONFIG_PATH)
        return True
    except OSError as exc:
        logger.error("Помилка запису config.json: %s", exc)
        return False


def load_env() -> None:
    """
    Завантажує змінні оточення з файлу .env у кореневій директорії проекту.

    • Якщо .env відсутній — логує попередження (але не падає).
    • override=True: файл .env має пріоритет над системними змінними оточення,
      щоб зміни користувача у файлі гарантовано застосовувалися.

    Side-effects:
        Встановлює os.environ["GEMINI_API_KEY"] та інші змінні з .env.
    """
    if not ENV_PATH.exists():
        logger.warning(
            ".env файл не знайдено (%s). "
            "GEMINI_API_KEY має бути встановлений як системна змінна оточення.",
            ENV_PATH,
        )
        return

    load_dotenv(dotenv_path=ENV_PATH, override=True)
    logger.debug(".env завантажено з: %s", ENV_PATH)


def validate_api_key() -> bool:
    """
    Перевіряє наявність та коректність GEMINI_API_KEY у змінних оточення.

    Вважається некоректним якщо:
        • Ключ відсутній (порожній рядок або None).
        • Ключ дорівнює placeholder-значенню з шаблону .env.

    Returns:
        True  — ключ присутній та не є placeholder.
        False — ключ відсутній або некоректний (попередження у консоль).
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip().strip("'\"")

    if not api_key:
        _print_key_warning(
            "GEMINI_API_KEY не встановлено!",
            "Встав свій ключ у файл .env: GEMINI_API_KEY=your_real_key",
        )
        return False

    if api_key == _PLACEHOLDER_KEY:
        _print_key_warning(
            "GEMINI_API_KEY містить placeholder-значення!",
            f'Замін "{_PLACEHOLDER_KEY}" на реальний ключ у файлі .env',
        )
        return False

    logger.debug("GEMINI_API_KEY: присутній (%d символів).", len(api_key))
    return True


def get_api_key() -> str | None:
    """
    Повертає GEMINI_API_KEY або None якщо він відсутній / некоректний.

    Зручна обгортка для використання в інших модулях без прямого
    звернення до os.environ.

    Returns:
        str  — реальний ключ API.
        None — якщо ключ відсутній або є placeholder.
    """
    if validate_api_key():
        return os.environ.get("GEMINI_API_KEY", "").strip().strip("'\"")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Внутрішні утиліти відображення
# ─────────────────────────────────────────────────────────────────────────────

def _print_key_warning(headline: str, hint: str) -> None:
    """Виводить форматоване попередження у консоль та у лог."""
    border  = "-" * 60
    message = (
        f"\n{border}\n"
        f"  [!] {headline}\n"
        f"      {hint}\n"
        f"      AI-correction will be disabled.\n"
        f"{border}\n"
    )
    # Захист від UnicodeEncodeError на консолях з CP1251
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.encode("ascii", errors="replace").decode("ascii"))
    logger.warning("%s %s", headline, hint)


# ─────────────────────────────────────────────────────────────────────────────
# Швидкий self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: config_manager ===\n")

    # 1. Завантаження .env
    load_env()

    # 2. Перевірка API ключа
    key_ok = validate_api_key()
    print(f"API key valid: {key_ok}\n")

    # 3. Завантаження конфігурації
    cfg = load_config()
    print(f"Config loaded. Keys: {list(cfg.keys())}\n")

    # 4. Зміна та збереження
    cfg["ui"]["log_level"] = "DEBUG"
    saved = save_config(cfg)
    print(f"Config saved: {saved}\n")

    # 5. Перезавантаження та перевірка змін
    cfg2 = load_config()
    assert cfg2["ui"]["log_level"] == "DEBUG", "Збереження не спрацювало!"
    print("Збереження та перезавантаження: OK ✅")

    # 6. Відновлення дефолтного значення
    cfg2["ui"]["log_level"] = "INFO"
    save_config(cfg2)
    print("Дефолтне значення відновлено: OK ✅")

    print("\n=== Self-test PASSED ===")
