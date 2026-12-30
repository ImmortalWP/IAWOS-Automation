# core/asr.py — Whisper ASR Module
# Uses faster-whisper with INT8 quantization for efficient CPU inference.
# Optimizations: RMS silence gating (prevents hallucinations), CPU thread tuning,
# early stop support for GUI stop button, and graceful fallback on load errors.

import os
import threading

import numpy as np

# Audio energy below this RMS is treated as silence and skips Whisper inference.
SILENCE_RMS_THRESHOLD = 0.004


class ASRModule:
    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        no_speech_threshold: float = 0.6,
        language: str | None = "en",
    ):
        """
        Initialize Whisper ASR (offline-first).
        model_size: 'tiny.en', 'base', 'small.en', 'medium', 'large-v3-turbo', 'large-v3'
        """
        self.model = None
        self.sample_rate = 16000
        self.model_size = model_size
        self.beam_size = int(beam_size)
        self.vad_filter = bool(vad_filter)
        self.no_speech_threshold = float(no_speech_threshold)
        self.language = language
        self._stop_event = threading.Event()
        self._cpu_threads = cpu_threads or min(os.cpu_count() or 4, 8)

        print(f"[ASR] Loading Whisper '{model_size}' model (threads={self._cpu_threads})...")
        try:
            from faster_whisper import WhisperModel
            try:
                # Prefer local cache first for instant startup and offline reliability
                self.model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self._cpu_threads,
                    local_files_only=True,
                )
            except Exception:
                self.model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=self._cpu_threads,
                )
            print("[ASR] Whisper model loaded successfully.")
        except Exception as e:
            print(f"[ASR] Whisper model load failed: {e}")
            print("[ASR] Voice input will be disabled. Use text commands instead.")
            self.model = None

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def request_stop(self):
        """Stop an in-progress recording immediately (UI stop button)."""
        self._stop_event.set()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def record_audio(self, duration: int = 6):
        """Record 16 kHz mono float32 audio until duration elapses or request_stop() is called."""
        import sounddevice as sd
        print(f"[ASR] Listening (max {duration} seconds, stop anytime)...")
        self._stop_event.clear()
        chunks = []

        def callback(indata, frames, time_info, status):
            if self._stop_event.is_set():
                raise sd.CallbackStop
            chunks.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=callback,
            ):
                self._stop_event.wait(timeout=duration)
            if not chunks:
                return None
            return np.concatenate(chunks, axis=0).astype(np.float32, copy=False).flatten()
        except Exception as e:
            print(f"[ASR] Recording failed: {e}")
            return None

    @staticmethod
    def _is_silence(audio_array: np.ndarray, threshold: float = SILENCE_RMS_THRESHOLD) -> bool:
        if audio_array.size == 0:
            return True
        rms = float(np.sqrt(np.mean(np.square(audio_array, dtype=np.float64))))
        return rms < threshold

    def transcribe(self, audio_array) -> str:
        """Convert audio numpy array (or file path) to lowercase transcript text."""
        if self.model is None:
            print("[ASR] Model not loaded. Cannot transcribe.")
            return ""
        if audio_array is None:
            return ""

        if isinstance(audio_array, np.ndarray):
            if audio_array.size == 0:
                return ""
            arr = np.asarray(audio_array, dtype=np.float32)
            # Ensure mono 1-D waveform
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            audio_input = arr.flatten()
            # Skip Whisper inference on pure silence to avoid CPU waste and hallucinations
            if self._is_silence(audio_input):
                print("[ASR] Silence detected — skipping transcription.")
                return ""
            # Peak normalization for quiet microphone input
            peak = float(np.max(np.abs(audio_input)))
            if 0.01 < peak < 0.85:
                audio_input = audio_input * (0.9 / peak)
        else:
            audio_input = audio_array  # File path supported directly by faster-whisper

        try:
            segments, _ = self.model.transcribe(
                audio_input,
                language=self.language,
                beam_size=self.beam_size,
                vad_filter=self.vad_filter,
                no_speech_threshold=self.no_speech_threshold,
                condition_on_previous_text=False,
            )
            transcript = " ".join(
                seg.text.strip()
                for seg in segments
                if seg.text.strip() and getattr(seg, "no_speech_prob", 0.0) < self.no_speech_threshold
            ).strip().lower()
            print(f"[ASR] Transcript: '{transcript}'")
            return transcript
        except Exception as e:
            print(f"[ASR] Transcription failed: {e}")
            return ""

    def listen_and_transcribe(self, duration: int = 6) -> str:
        """Combined: record + transcribe in one call."""
        if not self.is_available:
            print("[ASR] Voice not available.")
            return ""
        audio = self.record_audio(duration)
        if audio is None:
            return ""
        return self.transcribe(audio)
