"""
modules/audio_recorder.py
──────────────────────────
Відповідає за:
  • Запис аудіо з мікрофона за замовчуванням у фоновому потоці
  • Збереження результату у WAV-файл (16 kHz, mono, float32)
  • Коректне скасування запису з очищенням тимчасового файлу

Технічний стек: sounddevice (InputStream) + soundfile (WAV-запис) + threading
"""

import io
import logging
import sys
import threading
from enum import Enum, auto
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

# Примусово UTF-8 для stdout на Windows (cp1251 не підтримує unicode-символи)
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Логер ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Аудіо-параметри (стандарт Whisper) ───────────────────────────────────────
SAMPLE_RATE: int   = 16_000   # Hz
CHANNELS:    int   = 1        # mono
DTYPE:       str   = "float32"
BLOCKSIZE:   int   = 1024     # фреймів на callback (~64 ms при 16 kHz)

# ── Шлях до тимчасового WAV-файлу ────────────────────────────────────────────
_PROJECT_ROOT  = Path(__file__).resolve().parent.parent
TEMP_WAV_PATH  = _PROJECT_ROOT / "temp_recording.wav"


# ─────────────────────────────────────────────────────────────────────────────
# Стани запису
# ─────────────────────────────────────────────────────────────────────────────

class RecorderState(Enum):
    IDLE        = auto()   # очікування
    RECORDING   = auto()   # активний запис
    STOPPING    = auto()   # завершення (збереження файлу)
    CANCELLED   = auto()   # скасовано, файл видалено


# ─────────────────────────────────────────────────────────────────────────────
# Клас AudioRecorder
# ─────────────────────────────────────────────────────────────────────────────

class AudioRecorder:
    """
    Асинхронний рекордер мікрофонного аудіо.

    Типовий сценарій використання:
        recorder = AudioRecorder(on_done=handle_audio_path)
        recorder.start()
        # ... (через деякий час) ...
        recorder.stop()   # або recorder.cancel()

    Args:
        on_done:    Callback(path: Path) — викликається після успішного
                    збереження WAV-файлу. Запускається у фоновому потоці.
        on_error:   Callback(error: Exception) — викликається при помилці
                    мікрофону або запису. Може бути None.
        output_path: Шлях для збереження WAV-файлу. За замовчуванням
                     TEMP_WAV_PATH у корені проекту.
    """

    def __init__(
        self,
        on_done:     Callable[[Path], None] | None = None,
        on_error:    Callable[[Exception], None] | None = None,
        output_path: Path = TEMP_WAV_PATH,
    ) -> None:
        self._on_done    = on_done
        self._on_error   = on_error
        self._output     = Path(output_path)

        self._state      = RecorderState.IDLE
        self._state_lock = threading.Lock()

        self._stop_event   = threading.Event()
        self._cancel_event = threading.Event()

        self._thread: threading.Thread | None = None
        self._chunks: list[np.ndarray]        = []
        self._sd_error: Exception | None      = None

    # ── Публічні методи ───────────────────────────────────────────────────────

    def start(self) -> bool:
        """
        Починає запис аудіо у фоновому потоці.

        Returns:
            True  — запис запущено.
            False — запис вже йде або стався збій ініціалізації.
        """
        with self._state_lock:
            if self._state == RecorderState.RECORDING:
                logger.warning("AudioRecorder: запис вже активний, ігнорую start().")
                return False

        # Скидаємо стан перед новим записом
        self._reset_state()

        self._thread = threading.Thread(
            target=self._record_thread,
            name="AudioRecorderThread",
            daemon=True,  # потік не затримує вихід з програми
        )
        with self._state_lock:
            self._state = RecorderState.RECORDING

        self._thread.start()
        logger.info(
            "AudioRecorder: запис розпочато (%.1f kHz, %dch, %s).",
            SAMPLE_RATE / 1000, CHANNELS, DTYPE,
        )
        return True

    def stop(self) -> Path | None:
        """
        Зупиняє запис і зберігає аудіо у WAV-файл.

        Метод повертає керування одразу; фактичне збереження та виклик
        on_done() відбуваються у фоновому потоці.

        Returns:
            Path до WAV-файлу якщо запис запущено, інакше None.
        """
        with self._state_lock:
            if self._state != RecorderState.RECORDING:
                logger.warning(
                    "AudioRecorder: stop() викликано у стані %s — ігнорую.",
                    self._state.name,
                )
                return None
            self._state = RecorderState.STOPPING

        logger.info("AudioRecorder: зупинка запису...")
        self._stop_event.set()
        return self._output

    def cancel(self) -> None:
        """
        Миттєво скасовує запис та видаляє тимчасовий файл.

        Якщо WAV-файл вже встиг зберегтися — він буде видалений.
        on_done() НЕ викликається при скасуванні.
        """
        with self._state_lock:
            if self._state == RecorderState.IDLE:
                logger.debug("AudioRecorder: cancel() у стані IDLE — нічого робити.")
                return
            self._state = RecorderState.CANCELLED

        logger.info("AudioRecorder: запис скасовано.")
        self._cancel_event.set()
        self._stop_event.set()

        # Чекаємо завершення потоку (з таймаутом, щоб не зависнути)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

        self._cleanup_temp_file()

    @property
    def state(self) -> RecorderState:
        """Поточний стан рекордера (thread-safe)."""
        with self._state_lock:
            return self._state

    @property
    def is_recording(self) -> bool:
        """True якщо запис активний."""
        return self.state == RecorderState.RECORDING

    # ── Внутрішній потік запису ────────────────────────────────────────────────

    def _record_thread(self) -> None:
        """
        Головна функція фонового потоку.
        Відкриває InputStream, збирає chunks у список, після
        сигналу stop_event зберігає WAV або скасовує.
        """
        self._sd_error = None

        def _audio_callback(
            indata: np.ndarray,
            frames: int,
            time_info: object,
            status: sd.CallbackFlags,
        ) -> None:
            """Викликається sounddevice на кожен блок аудіо-даних."""
            if status:
                # Переповнення вхідного буферу або інші неблокуючі проблеми
                logger.debug("sounddevice callback status: %s", status)
            # Зберігаємо копію, щоб sounddevice міг повторно використати буфер
            self._chunks.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype=DTYPE,
                blocksize=BLOCKSIZE,
                callback=_audio_callback,
            ):
                logger.debug("AudioRecorder: InputStream відкрито.")
                # Чекаємо сигналу зупинки (перевірка кожні 50 ms)
                while not self._stop_event.is_set():
                    self._stop_event.wait(timeout=0.05)

        except sd.PortAudioError as exc:
            logger.error("AudioRecorder: помилка PortAudio — %s", exc)
            self._sd_error = exc
            self._handle_stream_error(exc)
            return

        except Exception as exc:
            logger.error("AudioRecorder: несподівана помилка запису — %s", exc)
            self._sd_error = exc
            self._handle_stream_error(exc)
            return

        # ── Скасування: не зберігаємо файл ───────────────────────────────────
        if self._cancel_event.is_set():
            logger.info("AudioRecorder: потік завершено (скасування).")
            self._chunks.clear()
            return

        # ── Нормальна зупинка: зберігаємо WAV ────────────────────────────────
        self._save_wav()

    def _save_wav(self) -> None:
        """Зшиває chunks у єдиний масив та записує WAV через soundfile."""
        if not self._chunks:
            logger.warning("AudioRecorder: буфер порожній — WAV не збережено.")
            with self._state_lock:
                self._state = RecorderState.IDLE
            err = RuntimeError("Записано 0 аудіо-фреймів.")
            self._handle_stream_error(err)
            return

        try:
            audio_data = np.concatenate(self._chunks, axis=0)   # (N, 1)
            audio_data = audio_data.flatten()                    # (N,) mono

            sf.write(
                file=str(self._output),
                data=audio_data,
                samplerate=SAMPLE_RATE,
                subtype="PCM_16",   # 16-bit PCM — стандарт для Whisper
                format="WAV",
            )

            duration_sec = len(audio_data) / SAMPLE_RATE
            logger.info(
                "AudioRecorder: WAV збережено (%.2f сек, %d зразків) -> %s",
                duration_sec, len(audio_data), self._output,
            )

        except OSError as exc:
            logger.error("AudioRecorder: помилка запису WAV-файлу — %s", exc)
            with self._state_lock:
                self._state = RecorderState.IDLE
            self._handle_stream_error(exc)
            return

        finally:
            self._chunks.clear()

        with self._state_lock:
            self._state = RecorderState.IDLE

        # Викликаємо callback on_done у цьому ж фоновому потоці
        if self._on_done:
            try:
                self._on_done(self._output)
            except Exception as exc:
                logger.error("AudioRecorder: помилка у on_done callback — %s", exc)

    # ── Допоміжні методи ──────────────────────────────────────────────────────

    def _reset_state(self) -> None:
        """Скидає внутрішній стан перед новим записом."""
        self._stop_event.clear()
        self._cancel_event.clear()
        self._chunks.clear()
        self._sd_error = None
        with self._state_lock:
            self._state = RecorderState.IDLE

    def _cleanup_temp_file(self) -> None:
        """Видаляє тимчасовий WAV-файл якщо він існує."""
        try:
            if self._output.exists():
                self._output.unlink()
                logger.info("AudioRecorder: тимчасовий файл видалено: %s", self._output)
        except OSError as exc:
            logger.warning("AudioRecorder: не вдалося видалити %s — %s", self._output, exc)

    def _handle_stream_error(self, exc: Exception) -> None:
        """Передає помилку у callback on_error якщо він заданий."""
        with self._state_lock:
            if self._state not in (RecorderState.CANCELLED,):
                self._state = RecorderState.IDLE
        if self._on_error:
            try:
                self._on_error(exc)
            except Exception as cb_exc:
                logger.error("AudioRecorder: помилка у on_error callback — %s", cb_exc)

    @staticmethod
    def list_input_devices() -> list[dict]:
        """
        Повертає список доступних пристроїв вводу аудіо.

        Зручна утиліта для діагностики: показує які мікрофони
        знаходить sounddevice у системі.

        Returns:
            Список словників з полями: index, name, channels, sample_rate.
        """
        devices = []
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_input_channels"] > 0:
                    devices.append({
                        "index":       idx,
                        "name":        dev["name"],
                        "channels":    dev["max_input_channels"],
                        "sample_rate": int(dev["default_samplerate"]),
                    })
        except Exception as exc:
            logger.error("AudioRecorder: не вдалося отримати список пристроїв — %s", exc)
        return devices


# ─────────────────────────────────────────────────────────────────────────────
# Self-test при прямому запуску модуля
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    print("=== Self-test: audio_recorder ===\n")

    # 1. Список пристроїв
    print("-- Доступні мікрофони --")
    for dev in AudioRecorder.list_input_devices():
        print(f"  [{dev['index']}] {dev['name']} "
              f"({dev['channels']}ch, {dev['sample_rate']} Hz)")
    print()

    # 2. Тест нормального запису (3 секунди)
    done_event = threading.Event()
    saved_path: list[Path] = []

    def on_done(path: Path) -> None:
        print(f"\non_done callback: файл збережено -> {path}")
        print(f"  Rozmir: {path.stat().st_size / 1024:.1f} KB")
        saved_path.append(path)
        done_event.set()

    def on_error(exc: Exception) -> None:
        print(f"\non_error callback: {exc}")
        done_event.set()

    recorder = AudioRecorder(on_done=on_done, on_error=on_error)

    print("-- Тест 1: запис 2 секунди --")
    recorder.start()
    assert recorder.is_recording, "Стан має бути RECORDING"
    print("  Запис... (2 сек)")
    time.sleep(2)
    recorder.stop()
    done_event.wait(timeout=5)

    assert saved_path, "WAV-файл має бути збережено"
    assert saved_path[0].exists(), "Файл має існувати на диску"
    print("  Тест 1: PASSED ✅\n")

    # 3. Тест скасування
    print("-- Тест 2: скасування через 1 секунду --")
    done_event.clear()
    saved_path.clear()

    recorder2 = AudioRecorder(on_done=on_done, on_error=on_error)
    recorder2.start()
    time.sleep(1)
    recorder2.cancel()

    assert recorder2.state == RecorderState.CANCELLED or \
           recorder2.state == RecorderState.IDLE, "Стан має бути CANCELLED/IDLE"
    assert not TEMP_WAV_PATH.exists() or saved_path, \
        "Файл не має існувати після скасування (або це файл з тесту 1)"
    print("  Тест 2: PASSED ✅\n")

    # 4. Прибираємо тестовий файл
    if TEMP_WAV_PATH.exists():
        TEMP_WAV_PATH.unlink()
        print(f"  Тестовий файл видалено: {TEMP_WAV_PATH}")

    print("\n=== Self-test PASSED ===")
