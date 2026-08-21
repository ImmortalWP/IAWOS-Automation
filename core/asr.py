# core/asr.py — Whisper ASR Module
# Uses faster-whisper with INT8 quantization for efficient CPU inference
# Falls back gracefully if model download fails

import threading

import numpy as np

# #region agent log
def _dbg(hypothesis_id, location, message, data=None):
    import json, time
    try:
        with open(r"c:\Users\Immortal\Desktop\Test Project\IAWOS\debug-b7e7f8.log", "a", encoding="utf-8") as _f:
            _f.write(json.dumps({"sessionId": "b7e7f8", "runId": "pre-fix", "hypothesisId": hypothesis_id, "location": location, "message": message, "data": data or {}, "timestamp": int(time.time() * 1000)}) + "\n")
    except Exception:
        pass
# #endregion


class ASRModule:
    def __init__(self, model_size="base", device="cpu", compute_type="int8"):
        """
        Initialize Whisper ASR.
        model_size: 'tiny', 'base', 'small', 'medium', 'large'
        Defaults to 'base' (~140MB) for reliable first-time downloads.
        """
        self.model = None
        self.sample_rate = 16000
        self.model_size = model_size
        self._stop_event = threading.Event()

        print(f"[ASR] Loading Whisper '{model_size}' model...")
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type
            )
            print("[ASR] Whisper model loaded successfully.")
            # #region agent log
            _dbg("A", "core/asr.py:__init__", "Whisper model loaded", {"model_size": model_size, "device": device, "compute_type": compute_type, "available": True})
            # #endregion
        except Exception as e:
            print(f"[ASR] Whisper model load failed: {e}")
            print("[ASR] Voice input will be disabled. Use text commands instead.")
            self.model = None
            # #region agent log
            _dbg("A", "core/asr.py:__init__", "Whisper model load failed", {"error": str(e), "error_type": type(e).__name__, "available": False})
            # #endregion

    @property
    def is_available(self):
        return self.model is not None

    def request_stop(self):
        """Stop an in-progress recording immediately (UI stop button)."""
        self._stop_event.set()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        # #region agent log
        _dbg("F", "core/asr.py:request_stop", "Stop requested", {"runId": "post-fix"})
        # #endregion

    def record_audio(self, duration=6):
        """Record until duration elapses or request_stop() is called."""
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
                # #region agent log
                _dbg("B", "core/asr.py:record_audio", "No audio chunks captured", {"duration": duration, "stopped": self._stop_event.is_set()})
                # #endregion
                return None
            flat = np.concatenate(chunks, axis=0).flatten()
            # #region agent log
            rms = float((flat ** 2).mean() ** 0.5) if len(flat) else 0.0
            _dbg("B", "core/asr.py:record_audio", "Microphone recording finished", {"samples": int(len(flat)), "rms": round(rms, 6), "max_abs": float(abs(flat).max()) if len(flat) else 0.0, "duration": duration, "stopped_early": self._stop_event.is_set(), "seconds": round(len(flat) / self.sample_rate, 3), "runId": "post-fix"})
            # #endregion
            return flat
        except Exception as e:
            print(f"[ASR] Recording failed: {e}")
            # #region agent log
            _dbg("B", "core/asr.py:record_audio", "Microphone recording failed", {"error": str(e), "error_type": type(e).__name__})
            # #endregion
            return None

    def transcribe(self, audio_array):
        """Convert audio numpy array to text."""
        if self.model is None:
            print("[ASR] Model not loaded. Cannot transcribe.")
            return ""
        if audio_array is None or len(audio_array) == 0:
            # #region agent log
            _dbg("C", "core/asr.py:transcribe", "Empty audio array, skip transcribe", {"is_none": audio_array is None})
            # #endregion
            return ""

        try:
            segments, info = self.model.transcribe(
                audio_array,
                language="en",
                beam_size=5,
                vad_filter=True
            )
            segs = list(segments)
            transcript = " ".join([seg.text for seg in segs]).strip().lower()
            print(f"[ASR] Transcript: '{transcript}'")
            # #region agent log
            _dbg("C", "core/asr.py:transcribe", "Transcription result", {"transcript": transcript, "n_segments": len(segs), "language": getattr(info, "language", None), "vad_filter": True})
            # #endregion
            return transcript
        except Exception as e:
            print(f"[ASR] Transcription failed: {e}")
            # #region agent log
            _dbg("C", "core/asr.py:transcribe", "Transcription failed", {"error": str(e), "error_type": type(e).__name__})
            # #endregion
            return ""

    def listen_and_transcribe(self, duration=6):
        """Combined: record + transcribe in one call."""
        if not self.is_available:
            print("[ASR] Voice not available.")
            return ""
        audio = self.record_audio(duration)
        if audio is None:
            return ""
        return self.transcribe(audio)
