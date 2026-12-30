# core/tts.py — Non-blocking Text-to-Speech Voice Response Module
# Uses pyttsx3 on Windows (SAPI5) inside a dedicated worker thread so COM never
# blocks the GUI or collides across threads. Gracefully disables if unavailable.

import queue
import threading


class TTSModule:
    def __init__(self, enabled: bool = True, rate: int = 185, volume: float = 0.9):
        self.enabled = enabled
        self.rate = rate
        self.volume = volume
        self._available = False
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self.last_spoken = ""

        try:
            import pyttsx3  # noqa: F401
            self._available = True
        except Exception as e:
            print(f"[TTS] pyttsx3 unavailable ({e}). Voice output disabled.")
            self._available = False

        if self._available:
            self._worker = threading.Thread(target=self._run_loop, daemon=True)
            self._worker.start()
            print("[TTS] Voice response engine ready (pyttsx3 / SAPI5).")

    @property
    def is_available(self) -> bool:
        return self._available

    def speak(self, text: str) -> None:
        """Queue text to be spoken asynchronously without blocking the caller."""
        if not text:
            return
        self.last_spoken = str(text).strip()
        if not (self.enabled and self._available):
            return
        self._queue.put(self.last_spoken)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def shutdown(self) -> None:
        if self._available:
            self._queue.put(None)

    def _run_loop(self) -> None:
        engine = None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
        except Exception as e:
            print(f"[TTS] Engine init failed ({e}). Falling back to text-only.")
            self._available = False
            return

        while True:
            msg = self._queue.get()
            if msg is None:
                break
            try:
                engine.say(msg)
                engine.runAndWait()
            except Exception as e:
                print(f"[TTS] Speech error: {e}")
