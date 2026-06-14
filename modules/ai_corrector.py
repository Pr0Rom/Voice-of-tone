"""
modules/ai_corrector.py
────────────────────────
Відповідає за:
  • Постобробку тексту від Whisper через Gemini API
  • Виправлення граматики, пунктуації, русизмів в українському тексті
  • Fallback: при будь-якій помилці повертає оригінальний текст без змін

Використовує новий офіційний SDK: google-genai (from google import genai)
"""

import io
import logging
import sys
import time
from pathlib import Path
from typing import Callable

# Примусово UTF-8 для stdout на Windows (cp1251 не підтримує unicode-символи)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Константи моделі ──────────────────────────────────────────────────────────
GEMINI_MODEL:         str   = "gemini-2.5-flash"
DEFAULT_TEMPERATURE:  float = 0.1    # низька температура = детермінований результат
DEFAULT_MAX_TOKENS:   int   = 8192
REQUEST_TIMEOUT_SEC:  int   = 30     # таймаут одного API-запиту
MAX_RETRIES:          int   = 2      # кількість повторних спроб при мережевій помилці
RETRY_DELAY_SEC:      float = 1.5    # затримка між повторами

# ── Системний промпт ──────────────────────────────────────────────────────────
# Вбудований системний інструктаж — надійніший ніж шаблон з config,
# бо не залежить від форматування користувача. Config-шаблон
# використовується як user-message (prompt для конкретного запиту).
SYSTEM_INSTRUCTION = """\
Ти — редактор українського тексту. Твоя єдина задача: виправити граматику, \
пунктуацію, орфографію та русизми у поданому тексті.

ПРАВИЛА (суворо дотримуйся):
1. Повертай ЛИШЕ виправлений текст — без вступних слів, пояснень, коментарів, \
   нумерації або лапок.
2. Не додавай і не видаляй речення — зберігай повний оригінальний зміст.
3. Виправляй лише мовні помилки: граматику, пунктуацію, орфографію, русизми.
4. Не змінюй стиль, тональність і структуру тексту.
5. Якщо текст вже правильний — повертай його без жодних змін.
6. Відповідай виключно тією мовою, якою написано вхідний текст.\
"""


# ─────────────────────────────────────────────────────────────────────────────
# Клас AICorrector
# ─────────────────────────────────────────────────────────────────────────────

class AICorrector:
    """
    Постпроцесор тексту на базі Gemini API (google-genai SDK).

    При будь-якій помилці (мережа, ліміти, вимкнений API) автоматично
    повертає оригінальний вхідний текст — користувач завжди отримує результат.

    Args:
        config:     Словник конфігурації з config.json.
        api_key:    Gemini API ключ (якщо None — береться з ConfigManager).
        on_error:   Необов'язковий callback(exc) для сигналізації tray_app.

    Attributes:
        is_ready (bool): True якщо клієнт ініціалізовано та API-ключ присутній.
        enabled  (bool): True якщо ai_correction.enabled == True у config.
    """

    def __init__(
        self,
        config:   dict,
        api_key:  str | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._config   = config
        self._on_error = on_error
        self._client   = None

        # Зчитуємо параметри з config
        ai_cfg             = config.get("ai_correction", {})
        self._enabled      = ai_cfg.get("enabled", True)
        self._prompt_tmpl  = ai_cfg.get("prompt_template", "{text}")

        # API-ключ: аргумент > ConfigManager > None
        resolved_key = api_key or self._resolve_api_key()
        self._init_client(resolved_key)

    # ── Публічні властивості ──────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        """True якщо Gemini клієнт успішно ініціалізовано."""
        return self._client is not None

    @property
    def enabled(self) -> bool:
        """True якщо AI-корекція увімкнена в config.json."""
        return self._enabled

    def set_enabled(self, value: bool) -> None:
        """Вмикає/вимикає AI-корекцію без перезапуску (для хоткею toggle)."""
        self._enabled = value
        logger.info("AICorrector: AI-корекція %s.", "увімкнена" if value else "вимкнена")

    def transcribe_and_correct(self, audio_path: str | Path) -> str:
        """
        Завантажує аудіофайл у Google Cloud, розпізнає та виправляє текст за допомогою gemini-2.5-flash,
        після чого видаляє файл із хмари.

        Args:
            audio_path: Шлях до локального .wav файлу.

        Returns:
            Розпізнаний та виправлений текст, або порожній рядок у разі помилки.
        """
        from pathlib import Path
        if not self.is_ready:
            logger.warning("AICorrector: клієнт не готовий, неможливо виконати транскрипцію.")
            return ""

        audio_path = Path(audio_path)
        if not audio_path.exists():
            logger.error("AICorrector: файл не знайдено: %s", audio_path)
            return ""

        prompt = self._prompt_tmpl
        if "{text}" in prompt:
            prompt = prompt.replace("{text}", "цього аудіозапису")
        else:
            prompt = f"Транскрибуй аудіозапис та виправ помилки: {prompt}"

        logger.info("AICorrector: завантаження файлу %s у хмару Google...", audio_path.name)
        
        file_obj = None
        
        # 1. Завантаження файлу
        try:
            file_obj = self._client.files.upload(file=audio_path)
            logger.info("AICorrector: файл успішно завантажено. Ім'я у хмарі: %s", file_obj.name)
        except Exception as exc:
            logger.error("AICorrector: помилка завантаження файлу у хмару: %s", exc)
            self._fire_error(exc)
            return ""

        # 2. Виконання запиту та видалення файлу
        try:
            from google.genai import types
            
            logger.info("AICorrector: надсилання запиту до gemini-2.5-flash...")
            response = self._client.models.generate_content(
                model    = GEMINI_MODEL,
                contents = [file_obj, prompt],
                config   = types.GenerateContentConfig(
                    system_instruction = SYSTEM_INSTRUCTION,
                    temperature        = DEFAULT_TEMPERATURE,
                    max_output_tokens  = DEFAULT_MAX_TOKENS,
                    response_mime_type = "text/plain",
                ),
            )
            
            if not response.candidates:
                raise ValueError("Gemini API повернув порожній список candidates.")
            
            raw_text = response.text
            if raw_text is None:
                raise ValueError("Gemini API повернув None у response.text.")
                
            cleaned = self._clean_response(raw_text, "")
            logger.info("AICorrector: транскрипція та корекція успішно завершені (%d симв.).", len(cleaned))
            return cleaned

        except Exception as exc:
            logger.error("AICorrector: помилка під час розпізнавання/корекції: %s", exc)
            self._fire_error(exc)
            return ""

        finally:
            if file_obj:
                try:
                    logger.info("AICorrector: видалення файлу %s з хмари Google...", file_obj.name)
                    self._client.files.delete(name=file_obj.name)
                    logger.info("AICorrector: файл видалено з хмари.")
                except Exception as del_exc:
                    logger.warning("AICorrector: не вдалося видалити тимчасовий файл з хмари: %s", del_exc)

    # ── Основний метод корекції ───────────────────────────────────────────────

    def correct(self, text: str) -> str:
        """
        Виправляє граматику, пунктуацію та русизми в тексті через Gemini API.

        Алгоритм:
          1. Якщо вимкнено (enabled=False) або клієнт не готовий → fallback.
          2. Будує prompt з шаблону config.json.
          3. Надсилає запит до Gemini з system_instruction та низькою температурою.
          4. При мережевій помилці → MAX_RETRIES спроб з затримкою.
          5. При будь-якій іншій помилці → fallback (повертає вхідний text).

        Args:
            text: Сирий текст від faster-whisper.

        Returns:
            Виправлений текст або оригінальний text при помилці/вимкненні.
        """
        # ── Базові перевірки ──────────────────────────────────────────────────
        if not text or not text.strip():
            logger.debug("AICorrector: порожній вхідний текст, повертаю без змін.")
            return text

        if not self._enabled:
            logger.debug("AICorrector: вимкнено у config, повертаю оригінал.")
            return text

        if not self.is_ready:
            logger.warning("AICorrector: клієнт не ініціалізований, повертаю оригінал.")
            return text

        # ── Побудова user-prompt ──────────────────────────────────────────────
        user_prompt = self._build_prompt(text)

        # ── Запит з повторними спробами ───────────────────────────────────────
        last_exc: Exception | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                result = self._call_api(user_prompt)
                cleaned = self._clean_response(result, text)

                logger.info(
                    "AICorrector: корекція завершена [спроба %d/%d] | "
                    "%d -> %d симв.",
                    attempt, MAX_RETRIES, len(text), len(cleaned),
                )
                logger.debug(
                    "AICorrector: оригінал=%r | результат=%r",
                    text[:80], cleaned[:80],
                )
                return cleaned

            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "AICorrector: помилка на спробі %d/%d: %s",
                    attempt, MAX_RETRIES, exc,
                )
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_DELAY_SEC)

        # ── Fallback після вичерпання спроб ───────────────────────────────────
        logger.error(
            "AICorrector: всі %d спроби вичерпано. Fallback до оригінального тексту. "
            "Остання помилка: %s",
            MAX_RETRIES, last_exc,
        )
        self._fire_error(last_exc)
        return text  # ЗАВЖДИ повертаємо щось корисне

    # ── Внутрішні методи ─────────────────────────────────────────────────────

    def _resolve_api_key(self) -> str | None:
        """Отримує API-ключ через ConfigManager (уникаємо кругового імпорту)."""
        try:
            from modules.config_manager import get_api_key
            return get_api_key()
        except Exception as exc:
            logger.error("AICorrector: не вдалося отримати API-ключ: %s", exc)
            return None

    def _init_client(self, api_key: str | None) -> None:
        """
        Ініціалізує google-genai Client з наданим API-ключем.
        При відсутності ключа або помилці — клієнт залишається None.
        """
        if api_key:
            api_key = api_key.strip().strip("'\"")

        if not api_key:
            logger.warning(
                "AICorrector: GEMINI_API_KEY відсутній. "
                "AI-корекція вимкнена до надання ключа."
            )
            return

        try:
            from google import genai

            self._client = genai.Client(api_key=api_key)
            logger.info(
                "AICorrector: Gemini клієнт ініціалізовано [model=%s].", GEMINI_MODEL
            )

        except Exception as exc:
            self._client = None
            logger.error(
                "AICorrector: не вдалося ініціалізувати Gemini клієнт: %s",
                exc, exc_info=True,
            )
            self._fire_error(exc)

    def _build_prompt(self, text: str) -> str:
        """
        Підставляє текст у шаблон з config.json.
        Якщо шаблон не містить {text} — повертає текст напряму.
        """
        try:
            return self._prompt_tmpl.format(text=text)
        except (KeyError, ValueError) as exc:
            logger.warning(
                "AICorrector: некоректний prompt_template (%s), використовую текст напряму.",
                exc,
            )
            return text

    def _call_api(self, user_prompt: str) -> str:
        """
        Виконує один API-запит до Gemini і повертає текст відповіді.

        Raises:
            Exception: будь-яка помилка мережі, API-ліміту або SDK.
        """
        from google import genai
        from google.genai import types

        response = self._client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = user_prompt,
            config   = types.GenerateContentConfig(
                system_instruction = SYSTEM_INSTRUCTION,
                temperature        = DEFAULT_TEMPERATURE,
                max_output_tokens  = DEFAULT_MAX_TOKENS,
                # Повертаємо чистий текст без markdown-форматування
                response_mime_type = "text/plain",
            ),
        )

        # Витягуємо текст з відповіді (SDK гарантує .text якщо не заблоковано)
        if not response.candidates:
            raise ValueError("Gemini API повернув порожній список candidates.")

        candidate = response.candidates[0]

        # Перевіряємо finish_reason — можуть бути safety blocks
        finish_reason = str(candidate.finish_reason)
        if finish_reason not in ("FinishReason.STOP", "STOP", "1"):
            logger.warning(
                "AICorrector: незвичний finish_reason='%s' — можливе блокування safety.",
                finish_reason,
            )

        raw_text = response.text
        if raw_text is None:
            raise ValueError(
                f"Gemini API повернув None у response.text "
                f"(finish_reason={finish_reason})."
            )

        return raw_text

    def _clean_response(self, raw: str, original: str) -> str:
        """
        Очищає відповідь Gemini від можливих артефактів.

        Захист від:
          • Порожньої відповіді (→ fallback до original)
          • Markdown-блоків ```...``` (деякі версії моделі їх додають)
          • Зайвих пробілів на початку/кінці
        """
        cleaned = raw.strip()

        # Видаляємо markdown code-blocks якщо модель їх додала
        if cleaned.startswith("```") and cleaned.endswith("```"):
            lines  = cleaned.splitlines()
            # Прибираємо першу (``` або ```мова) і останню (```) лінії
            inner  = lines[1:-1] if len(lines) > 2 else lines
            cleaned = "\n".join(inner).strip()

        # Захист від повністю порожньої відповіді
        if not cleaned:
            logger.warning(
                "AICorrector: Gemini повернув порожній рядок, використовую оригінал."
            )
            return original

        return cleaned

    def _fire_error(self, exc: Exception | None) -> None:
        """Передає помилку у зовнішній on_error callback якщо він заданий."""
        if exc and self._on_error:
            try:
                self._on_error(exc)
            except Exception as cb_exc:
                logger.error(
                    "AICorrector: помилка у on_error callback: %s", cb_exc
                )


# ─────────────────────────────────────────────────────────────────────────────
# Self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: ai_corrector ===\n")

    # Завантажуємо .env щоб отримати GEMINI_API_KEY
    try:
        from modules.config_manager import load_env, load_config, validate_api_key
        load_env()
        cfg = load_config()
    except Exception as e:
        print(f"[!] Не вдалося завантажити config: {e}")
        cfg = {}

    errors: list[Exception] = []

    def on_error(exc: Exception) -> None:
        errors.append(exc)
        print(f"  [!] on_error: {type(exc).__name__}: {exc}")

    # ── Тест 1: ініціалізація без ключа (очікуємо is_ready=False) ────────────
    print("-- Тест 1: ініціалізація без API-ключа --")
    corrector_no_key = AICorrector(config=cfg, api_key="", on_error=on_error)
    assert not corrector_no_key.is_ready, "is_ready має бути False без ключа"
    print(f"  is_ready: {corrector_no_key.is_ready} (очікуємо False)\n")

    # ── Тест 2: fallback при вимкненому клієнті ────────────────────────────────
    print("-- Тест 2: correct() без клієнта -> fallback до оригіналу --")
    raw = "привіт як справи у тебе всьо добре"
    result = corrector_no_key.correct(raw)
    assert result == raw, f"Fallback: очікували оригінал, отримали {result!r}"
    print(f"  Fallback спрацював: {result!r}\n")

    # ── Тест 3: toggle enabled ────────────────────────────────────────────────
    print("-- Тест 3: set_enabled(False) -> завжди оригінал --")
    corrector_no_key.set_enabled(False)
    result = corrector_no_key.correct("тест вимкненого режиму")
    assert result == "тест вимкненого режиму"
    corrector_no_key.set_enabled(True)
    print("  Toggle enabled: OK\n")

    # ── Тест 4: порожній текст ────────────────────────────────────────────────
    print("-- Тест 4: порожній текст -> повертається без змін --")
    result = corrector_no_key.correct("")
    assert result == ""
    result = corrector_no_key.correct("   ")
    assert result == "   "
    print("  Порожній текст: OK\n")

    # ── Тест 5: реальний API-запит (лише якщо ключ присутній) ─────────────────
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    placeholder = "your_gemini_api_key_here"

    if api_key and api_key != placeholder:
        print("-- Тест 5: реальний API-запит до Gemini --")
        corrector_real = AICorrector(config=cfg, api_key=api_key, on_error=on_error)
        print(f"  is_ready: {corrector_real.is_ready}")

        if corrector_real.is_ready:
            # Текст з типовими помилками після STT
            test_input = "я хотєл спросити вас про цей вопрос який ми обговорювали"
            print(f"  Вхід:  {test_input!r}")
            corrected = corrector_real.correct(test_input)
            print(f"  Вихід: {corrected!r}")
            assert corrected, "Результат не має бути порожнім"
            print("  Реальний API: OK\n")
        else:
            print("  Пропущено (клієнт не готовий)\n")
    else:
        print("-- Тест 5: пропущено (GEMINI_API_KEY не встановлено у .env) --")
        print("   Встав реальний ключ у .env щоб протестувати AI-корекцію.\n")

    print(f"Всього on_error викликів: {len(errors)}")
    print("\n=== Self-test PASSED ===")
