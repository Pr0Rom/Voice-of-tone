"""
main.py — Voice of Tone
═══════════════════════
Точка входу. Ініціалізує, зв'язує та запускає всі компоненти MVP:

  ConfigManager → AudioRecorder → Transcriber → AICorrector
       ↓               ↓              ↓              ↓
  HotkeyManager → Pipeline Queue → ClipboardHandler → TrayApp

Архітектура потоків:
  • Main thread       — pystray tray.run() (обов'язково на Windows)
  • Pipeline thread   — black box: WAV → STT → AI → Paste (daemon)
  • AudioRecorder     — запис мікрофону (daemon, всередині модуля)
  • HotkeyManager     — GlobalHotKeys listener (daemon, всередині модуля)
  • ModelLoader       — завантаження Whisper у фоні при старті (daemon)
"""

import os
import sys

# Автоматичний пошук та додавання CUDA DLLs у системний шлях Windows
try:
    import nvidia.cublas.lib
    import nvidia.cudnn.lib
    cublas_path = os.path.dirname(nvidia.cublas.lib.__file__)
    cudnn_path = os.path.dirname(nvidia.cudnn.lib.__file__)
    if os.path.exists(cublas_path):
        os.add_dll_directory(cublas_path)
    if os.path.exists(cudnn_path):
        os.add_dll_directory(cudnn_path)
except ImportError:
    pass

import io
import logging
import logging.handlers
import queue
import sys
import threading
from pathlib import Path

# Примусово UTF-8 для stdout/stderr на Windows
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name)
    if _stream and hasattr(_stream, "buffer"):
        if getattr(_stream, "encoding", "").lower() not in ("utf-8", "utf8"):
            setattr(
                sys,
                _stream_name,
                io.TextIOWrapper(_stream.buffer, encoding="utf-8", errors="replace"),
            )

# ── Шляхи ────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
_LOG_DIR      = _PROJECT_ROOT / "logs"
_LOG_FILE     = _LOG_DIR / "app.log"

# ── Sentinel для зупинки pipeline ────────────────────────────────────────────
_PIPELINE_STOP = None


# ─────────────────────────────────────────────────────────────────────────────
# Налаштування логування
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_level_str: str = "INFO") -> logging.Logger:
    """
    Налаштовує глобальний логер з двома handlers:
      • StreamHandler  — кольоровий вивід у консоль
      • RotatingFileHandler — ротація logs/app.log (5 MB × 3 файли)

    Args:
        log_level_str: Рядок рівня ('DEBUG', 'INFO', 'WARNING', 'ERROR').

    Returns:
        Кореневий логер (logging.root).
    """
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Консольний handler
    if not any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # Файловий handler з ротацією (5 MB, 3 резервні копії)
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            filename    = str(_LOG_FILE),
            maxBytes    = 5 * 1024 * 1024,
            backupCount = 3,
            encoding    = "utf-8",
        )
        file_handler.setLevel(logging.DEBUG)   # у файл пишемо все
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except OSError as exc:
        logging.warning("Не вдалося відкрити лог-файл %s: %s", _LOG_FILE, exc)

    return root_logger


# ─────────────────────────────────────────────────────────────────────────────
# Головний клас додатку
# ─────────────────────────────────────────────────────────────────────────────

class VoiceOfTone:
    """
    Оркестратор усіх компонентів Voice of Tone.

    Відповідає за:
      • Ініціалізацію та зв'язування модулів
      • Управління станами (IDLE / RECORDING / PROCESSING / ERROR)
      • Pipeline queue між AudioRecorder та Transcriber
      • Graceful shutdown
    """

    def __init__(self) -> None:
        self._logger = logging.getLogger(self.__class__.__name__)

        # ── Стан запису ───────────────────────────────────────────────────────
        self._recording      = False
        self._recording_lock = threading.Lock()
        self._shutdown_event = threading.Event()

        # ── Pipeline queue: AudioRecorder → STT → AI → Paste ─────────────────
        # Елементи: Path (WAV-файл) або None (sentinel зупинки)
        self._pipeline_queue: queue.Queue[Path | None] = queue.Queue(maxsize=4)

        # ── Компоненти (ініціалізуються у _init_components) ──────────────────
        self._config     = {}
        self._recorder   = None
        self._corrector  = None
        self._clipboard  = None
        self._hotkeys    = None
        self._tray       = None

    # ── Запуск ────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        Головний метод запуску.

        Порядок:
          1. Завантаження конфіга та env
          2. Ініціалізація компонентів
          3. Запуск pipeline-потоку (фон)
          4. Запуск HotkeyManager (фон)
          5. Завантаження Whisper-моделі (фон, з сповіщенням)
          6. tray.run() — БЛОКУЄ main thread до виходу
        """
        self._logger.info("=" * 60)
        self._logger.info("Voice of Tone — запуск")
        self._logger.info("=" * 60)

        try:
            self._init_components()
        except Exception as exc:
            self._logger.critical(
                "Критична помилка при ініціалізації: %s", exc, exc_info=True
            )
            sys.exit(1)

        # Запускаємо фоновий pipeline-потік
        pipeline_thread = threading.Thread(
            target = self._pipeline_worker,
            name   = "PipelineThread",
            daemon = True,
        )
        pipeline_thread.start()
        self._logger.info("Pipeline потік запущено.")

        # Реєструємо хоткеї
        ok = self._hotkeys.register_all()
        if not ok:
            self._logger.warning(
                "HotkeyManager: не вдалося зареєструвати хоткеї. "
                "Перевір config.json -> hotkeys."
            )

        # Надсилаємо сповіщення про готовність після старту трею
        threading.Timer(
            interval = 1.5,
            function = lambda: self._notify("Програма готова до роботи (хмарний режим).", title="Voice of Tone")
        ).start()

        self._logger.info("Запуск трей-іконки (main thread)...")
        self._tray.run()   # БЛОКУЄ — повертається лише при виклику stop()

        self._logger.info("Voice of Tone — завершено.")

    # ── Ініціалізація ─────────────────────────────────────────────────────────

    def _init_components(self) -> None:
        """Створює та зв'язує всі модулі системи."""

        # 1. Config
        self._logger.info("Завантаження конфігурації...")
        from modules.config_manager import load_config, load_env, validate_api_key
        load_env()
        self._config = load_config()
        validate_api_key()   # попередження якщо ключ відсутній/placeholder

        ui_cfg  = self._config.get("ui", {})
        log_lvl = ui_cfg.get("log_level", "INFO")
        # Оновлюємо рівень логу з config
        logging.getLogger().setLevel(
            getattr(logging, log_lvl.upper(), logging.INFO)
        )

        # 2. AudioRecorder
        self._logger.info("Ініціалізація AudioRecorder...")
        from modules.audio_recorder import AudioRecorder
        self._recorder = AudioRecorder(
            on_done  = self._on_recording_done,
            on_error = self._on_recording_error,
        )

        # 4. AICorrector
        self._logger.info("Ініціалізація AICorrector...")
        from modules.ai_corrector import AICorrector
        from modules.config_manager import get_api_key
        self._corrector = AICorrector(
            config   = self._config,
            api_key  = get_api_key(),
            on_error = self._on_component_error,
        )

        # 5. ClipboardHandler
        self._logger.info("Ініціалізація ClipboardHandler...")
        from modules.clipboard_handler import ClipboardHandler
        self._clipboard = ClipboardHandler(
            config   = self._config,
            on_error = self._on_component_error,
        )

        # 6. HotkeyManager — зв'язуємо callbacks
        self._logger.info("Ініціалізація HotkeyManager...")
        from modules.hotkey_manager import HotkeyManager
        self._hotkeys = HotkeyManager(
            config        = self._config,
            on_start_stop = self._on_hotkey_start_stop,
            on_cancel     = self._on_hotkey_cancel,
            on_toggle_ai  = self._on_hotkey_toggle_ai,
            on_hotkey_error = self._on_component_error,
        )

        # 7. TrayApp — останній (потребує усі callbacks)
        self._logger.info("Ініціалізація TrayApp...")
        from modules.tray_app import TrayApp
        self._tray = TrayApp(
            config         = self._config,
            on_quit        = self._on_quit,
            on_toggle_ai   = lambda val: self._corrector.set_enabled(val),
            ai_enabled_ref = lambda: self._corrector.enabled,
        )

        self._logger.info("Всі компоненти ініціалізовано.")



    # ─────────────────────────────────────────────────────────────────────────
    # PIPELINE — серце системи
    # ─────────────────────────────────────────────────────────────────────────

    def _pipeline_worker(self) -> None:
        """
        Фоновий pipeline: читає WAV-шляхи з черги та обробляє їх.

        Цикл:
          get(WAV path) → STT → AI correction → Clipboard → Paste → IDLE

        Ізольований у daemon-потоці — важкі операції (Whisper, Gemini)
        не блокують головний потік трею та хоткеїв.
        """
        self._logger.info("Pipeline: потік запущено, очікую записи...")

        while True:
            try:
                wav_path = self._pipeline_queue.get(timeout=1.0)
            except queue.Empty:
                # Перевіряємо прапорець завершення
                if self._shutdown_event.is_set():
                    self._logger.info("Pipeline: отримано сигнал зупинки.")
                    break
                continue

            # Sentinel — сигнал завершення потоку
            if wav_path is _PIPELINE_STOP:
                self._logger.info("Pipeline: отримано sentinel, завершую.")
                break

            self._logger.info("Pipeline: починаю обробку %s", wav_path.name)
            self._process_audio(wav_path)
            self._pipeline_queue.task_done()

    def _process_audio(self, wav_path: Path) -> None:
        """
        Обробляє один WAV-файл через повний pipeline:
        STT → AI → Clipboard → Paste.

        Помилки на будь-якому кроці перехоплюються —
        трей повертається в IDLE та показує Toast з помилкою.
        """
        try:
            # ── Крок 1: Хмарна транскрипція та AI-корекція ────────────────────
            self._logger.info("Pipeline [1/2]: хмарна транскрипція та AI-корекція...")

            final_text = self._corrector.transcribe_and_correct(str(wav_path))

            if not final_text.strip():
                self._logger.warning(
                    "Pipeline: хмарна транскрипція повернула порожній результат або сталася помилка."
                )
                self._tray.set_state("IDLE")
                self._notify(
                    "Не вдалося розпізнати звук. Перевірте підключення до інтернету чи API-ключ.",
                    title="Voice of Tone",
                )
                return

            self._logger.info(
                "Pipeline [1/2]: STT та AI готово (%d симв.): %r",
                len(final_text), final_text[:60],
            )

            # ── Крок 2: Clipboard + Paste ────────────────────────────────────
            self._logger.info("Pipeline [2/2]: вставка та друк...")
            self._clipboard.copy_and_paste(final_text)

            # ── Успіх: повертаємо в IDLE + сповіщення ────────────────────────
            self._tray.set_state("IDLE")
            preview = final_text[:50] + "..." if len(final_text) > 50 else final_text
            self._notify(preview, title="Voice of Tone — готово")
            self._logger.info("Pipeline: обробку завершено успішно.")

        except Exception as exc:
            self._logger.error(
                "Pipeline: помилка обробки: %s", exc, exc_info=True
            )
            self._tray.set_state("ERROR")
            self._notify(
                f"Помилка обробки: {type(exc).__name__}: {exc}",
                title="Voice of Tone — Помилка",
            )
            # Відновлюємо IDLE через 2 секунди після ERROR
            threading.Timer(
                interval = 2.0,
                function = lambda: self._tray.set_state("IDLE"),
            ).start()

        finally:
            # Завжди видаляємо тимчасовий WAV
            try:
                if wav_path.exists():
                    wav_path.unlink()
                    self._logger.debug("Pipeline: видалено тимч. файл %s", wav_path)
            except OSError as exc:
                self._logger.warning(
                    "Pipeline: не вдалося видалити %s: %s", wav_path, exc
                )

    # ─────────────────────────────────────────────────────────────────────────
    # CALLBACKS — хоткеї
    # ─────────────────────────────────────────────────────────────────────────

    def _on_hotkey_start_stop(self) -> None:
        """
        Toggle старту/зупинки запису.
        Викликається з потоку GlobalHotKeys.
        """
        with self._recording_lock:
            is_recording = self._recording

        if not is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _on_hotkey_cancel(self) -> None:
        """
        Миттєве скасування запису без обробки.
        Викликається з потоку GlobalHotKeys.
        """
        with self._recording_lock:
            if not self._recording:
                self._logger.debug("Cancel: запис не активний, ігнорую.")
                return
            self._recording = False

        self._logger.info("Запис скасовано (хоткей cancel).")
        self._recorder.cancel()
        self._tray.set_state("IDLE")
        self._notify("Запис скасовано.", title="Voice of Tone")

    def _on_hotkey_toggle_ai(self) -> None:
        """
        Перемикає AI-корекцію ON/OFF.
        Викликається з потоку GlobalHotKeys.
        """
        new_val = not self._corrector.enabled
        self._corrector.set_enabled(new_val)
        self._tray.set_state(self._tray.current_state.value)  # перемальовуємо меню
        status = "увімкнено" if new_val else "вимкнено"
        self._notify(f"AI-корекція {status}.", title="Voice of Tone")
        self._logger.info("AI-корекція: %s.", status)

    # ─────────────────────────────────────────────────────────────────────────
    # CALLBACKS — AudioRecorder
    # ─────────────────────────────────────────────────────────────────────────

    def _on_recording_done(self, wav_path: Path) -> None:
        """
        Викликається AudioRecorder коли WAV-файл збережено.
        Кладе шлях у pipeline queue та змінює стан на PROCESSING.
        Виконується у потоці AudioRecorderThread.
        """
        with self._recording_lock:
            self._recording = False

        self._logger.info(
            "AudioRecorder: готово -> %s (%.1f KB)",
            wav_path.name,
            wav_path.stat().st_size / 1024,
        )
        self._tray.set_state("PROCESSING")

        try:
            self._pipeline_queue.put_nowait(wav_path)
        except queue.Full:
            self._logger.warning(
                "Pipeline queue повна! Файл %s пропущено. "
                "Дочекайся завершення поточної обробки.",
                wav_path,
            )
            self._tray.set_state("IDLE")
            self._notify(
                "Черга обробки переповнена. Спробуй через секунду.",
                title="Voice of Tone",
            )

    def _on_recording_error(self, exc: Exception) -> None:
        """
        Викликається AudioRecorder при помилці мікрофону.
        Виконується у потоці AudioRecorderThread.
        """
        with self._recording_lock:
            self._recording = False

        self._logger.error("AudioRecorder: помилка: %s", exc)
        self._tray.set_state("ERROR")
        self._notify(
            f"Помилка мікрофону: {exc}",
            title="Voice of Tone — Помилка",
        )
        threading.Timer(2.0, lambda: self._tray.set_state("IDLE")).start()

    # ─────────────────────────────────────────────────────────────────────────
    # CALLBACKS — TrayApp / компоненти
    # ─────────────────────────────────────────────────────────────────────────

    def _on_component_error(self, exc: Exception) -> None:
        """Загальний обробник помилок компонентів."""
        self._logger.error("Помилка компонента: %s", exc)

    def _on_quit(self) -> None:
        """Graceful shutdown — викликається при виборі 'Вихід' у меню."""
        self._logger.info("Graceful shutdown розпочато...")
        self._shutdown_event.set()

        # 1. Знімаємо хоткеї
        if self._hotkeys:
            self._hotkeys.unregister_all()

        # 2. Зупиняємо запис якщо активний
        with self._recording_lock:
            was_recording = self._recording
            self._recording = False

        if was_recording and self._recorder:
            self._recorder.cancel()
            self._logger.info("Активний запис скасовано при виході.")

        # 3. Зупиняємо pipeline (sentinel)
        try:
            self._pipeline_queue.put_nowait(_PIPELINE_STOP)
        except queue.Full:
            pass

        self._logger.info("Graceful shutdown завершено.")

    # ─────────────────────────────────────────────────────────────────────────
    # Внутрішні допоміжні методи
    # ─────────────────────────────────────────────────────────────────────────

    def _start_recording(self) -> None:
        """Запускає AudioRecorder та перемикає трей в RECORDING."""
        if not self._recorder.start():
            self._logger.warning("_start_recording: recorder.start() повернув False.")
            return

        with self._recording_lock:
            self._recording = True

        self._tray.set_state("RECORDING")
        self._logger.info("Запис розпочато.")

    def _stop_recording(self) -> None:
        """
        Зупиняє AudioRecorder.
        Стан PROCESSING встановлюється у _on_recording_done callback.
        """
        self._recorder.stop()
        self._logger.info("Зупинка запису (очікую збереження файлу)...")

    def _notify(self, message: str, title: str | None = None) -> None:
        """Безпечне Toast-сповіщення (ігнорує якщо tray ще не готовий)."""
        if self._tray:
            notifications_on = self._config.get("ui", {}).get("notifications", True)
            if notifications_on:
                self._tray.notify(message=message, title=title)


# ─────────────────────────────────────────────────────────────────────────────
# Точка входу
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Точка входу: налаштування логування → запуск VoiceOfTone."""

    # Попереднє налаштування логування з рівнем INFO до завантаження конфігу
    setup_logging("INFO")
    logger = logging.getLogger("main")

    logger.info("Python %s | %s", sys.version.split()[0], sys.platform)
    logger.info("Робоча директорія: %s", _PROJECT_ROOT)

    app = VoiceOfTone()

    try:
        app.run()
    except KeyboardInterrupt:
        logger.info("Отримано KeyboardInterrupt, завершую...")
        app._on_quit()
    except Exception as exc:
        logger.critical(
            "Незворотна помилка: %s", exc, exc_info=True
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
