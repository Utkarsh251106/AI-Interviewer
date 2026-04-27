"""
Module 3: Speech Analysis
==========================
Real-time speech-to-text via OpenAI Whisper and vocal
feature extraction via librosa.

Pipeline:
  Microphone audio chunks → VAD (silence detection)
               → Whisper transcription
               → librosa features (pitch, energy, tempo, pauses)
               → SpeechFrame → WebSocket broadcast

Key fixes applied:
  - Device priority: MME (1) first — supports 16000 Hz natively, no resampling
  - WASAPI (9) as fallback — records at 48000 Hz, resampled to 16000 Hz
  - VAD threshold lowered to 0.002 for weak mic gain environments
  - Chunk size reduced to 2s for more responsive transcription
  - self._loop captured before stream start (thread-safe)
  - self._stream = None after close (prevents double-close crash)
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import librosa
import whisper

logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────────
# Device probe results from your machine:
#   [1]  Microphone Array (AMD Audio Dev), MME         ← supports 16000 Hz natively ✓
#   [9]  Microphone Array (AMD Audio Device), WASAPI   ← 48000 Hz only, needs resample
#   [13] Microphone (Realtek HD Audio Mic input), WDM  ← 48000/44100 Hz only
#
# MME (device 1) is listed first because it supports 16000 Hz directly,
# meaning Whisper receives the audio without any resampling step.
PREFERRED_DEVICES = [1, 9, 13]

# Whisper always needs 16000 Hz
WHISPER_SR = 16000


# ──────────────────────────────────────────────────────────────────────────────
# Data contracts
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class VocalFeatures:
    """Acoustic features extracted by librosa."""
    pitch_mean_hz:     float = 0.0    # Mean fundamental frequency
    pitch_std_hz:      float = 0.0    # Pitch variation (expressiveness)
    energy_mean:       float = 0.0    # RMS energy (loudness proxy)
    energy_std:        float = 0.0    # Volume variation
    speech_rate_wpm:   float = 0.0    # Words per minute (from transcript)
    pause_count:       int   = 0      # Number of detected pauses
    pause_ratio:       float = 0.0    # Fraction of audio that is silence
    spectral_centroid: float = 0.0    # Brightness of voice

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpeechFrame:
    """Complete speech analysis result for one audio chunk."""
    timestamp:      float         = field(default_factory=time.time)
    chunk_index:    int           = 0
    transcript:     str           = ""
    confidence:     float         = 0.0
    language:       str           = "en"
    vocal:          VocalFeatures = field(default_factory=VocalFeatures)
    is_speaking:    bool          = False
    audio_duration: float         = 0.0
    processing_ms:  float         = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d['vocal'] = self.vocal.to_dict()
        return d


# ──────────────────────────────────────────────────────────────────────────────
# Voice Activity Detection
# ──────────────────────────────────────────────────────────────────────────────

class VoiceActivityDetector:
    """
    Energy-based VAD.
    Threshold set to 0.002 — tuned for AMD mic at moderate Windows gain levels.
    Increase threshold if background noise causes false positives.
    Decrease further (e.g. 0.001) if speech is still not being detected.
    """

    def __init__(self, threshold: float = 0.002, frame_length: int = 2048):
        self.threshold    = threshold
        self.frame_length = frame_length

    def is_speech(self, audio: np.ndarray) -> bool:
        rms = np.sqrt(np.mean(audio ** 2))
        return float(rms) > self.threshold

    def speech_ratio(self, audio: np.ndarray, sr: int) -> tuple[float, int]:
        """Returns (speech_ratio, pause_count)."""
        frames = librosa.util.frame(
            audio, frame_length=self.frame_length, hop_length=512
        )
        rms_frames = np.sqrt(np.mean(frames ** 2, axis=0))
        is_speech  = rms_frames > self.threshold

        pauses    = 0
        in_speech = False
        for s in is_speech:
            if in_speech and not s:
                pauses += 1
            in_speech = s

        return float(np.mean(is_speech)), pauses


# ──────────────────────────────────────────────────────────────────────────────
# Core analyser
# ──────────────────────────────────────────────────────────────────────────────

class SpeechAnalyser:
    """
    Combines Whisper transcription with librosa vocal feature extraction.
    Receives audio chunks as numpy float32 arrays at WHISPER_SR (16000 Hz).
    """

    def __init__(
        self,
        whisper_model: str   = "base",
        sample_rate:   int   = WHISPER_SR,
        language:      str   = "en",
        vad_threshold: float = 0.005,        # energy gate — raise if hallucinations persist, lower if real speech is missed
    ):
        self.sample_rate  = sample_rate
        self.language     = language
        self._chunk_index = 0
        self._vad         = VoiceActivityDetector(threshold=vad_threshold)

        logger.info("Loading Whisper model '%s'…", whisper_model)
        self._model = whisper.load_model(whisper_model)
        logger.info("Whisper model loaded")

    def analyse_chunk(self, audio: np.ndarray) -> SpeechFrame:
        """
        Analyse one audio chunk (float32 at WHISPER_SR = 16000 Hz).
        Synchronous — wrap with asyncio.to_thread() for async use.
        """
        t0 = time.perf_counter()
        self._chunk_index += 1
        duration = len(audio) / self.sample_rate

        # ── VAD ───────────────────────────────────────────────────────────────
        is_speaking               = self._vad.is_speech(audio)
        speech_ratio, pause_count = self._vad.speech_ratio(audio, self.sample_rate)

        # Debug log — watch in terminal to tune threshold
        rms = float(np.sqrt(np.mean(audio ** 2)))
        logger.info(
            "Chunk %d — RMS=%.5f — speaking=%s (threshold=%.3f)",
            self._chunk_index, rms, is_speaking, self._vad.threshold
        )

        if not is_speaking:
            return SpeechFrame(
                chunk_index    = self._chunk_index,
                is_speaking    = False,
                audio_duration = round(duration, 3),
                processing_ms  = round((time.perf_counter() - t0) * 1000, 2),
            )

        # ── Whisper transcription ──────────────────────────────────────────────
        transcript    = ""
        confidence    = 0.0
        detected_lang = self.language

        try:
            audio_fp32 = audio.astype(np.float32)
            result = self._model.transcribe(
                audio_fp32,
                language                    = self.language,
                fp16                        = False,   # CPU inference
                verbose                     = False,
                condition_on_previous_text  = False,  # prevents hallucination loops
                no_speech_threshold         = 0.45,   # tightened: discard if Whisper suspects silence
                logprob_threshold           = -0.8,   # tightened: discard low-confidence segments
                compression_ratio_threshold = 2.0,    # tightened: discard repetitive hallucinations
                temperature                 = 0.0,    # greedy decoding — most deterministic
            )
            transcript    = result.get("text", "").strip()
            detected_lang = result.get("language", self.language)

            segments = result.get("segments", [])
            if segments:
                avg_logprob = np.mean([s.get("avg_logprob", -1) for s in segments])
                confidence  = float(np.clip(np.exp(avg_logprob), 0, 1))

            # Discard if Whisper returned no usable segments (all suppressed)
            if not segments:
                transcript = ""
                confidence = 0.0

            # ── Hallucination filter ───────────────────────────────────────────
            # Whisper on near-silence often returns filler phrases. Block them.
            HALLUCINATION_PHRASES = {
                "thank you", "thanks for watching", "see you next time",
                "see you in the next", "i'll see you", "don't have anything",
                "you", ".", "", "...", "thank you.", "thanks.",
                "i can't wait", "bye", "goodbye", "subscribe",
            }
            if transcript.lower().strip(" .") in HALLUCINATION_PHRASES:
                logger.info(
                    "Chunk %d — hallucination suppressed: %r", self._chunk_index, transcript
                )
                transcript = ""
                confidence = 0.0

            # Also discard very short outputs on low-RMS chunks (noise bursts)
            if rms < self._vad.threshold * 3 and len(transcript.split()) <= 3:
                logger.info(
                    "Chunk %d — short transcript on low RMS suppressed: %r",
                    self._chunk_index, transcript
                )
                transcript = ""
                confidence = 0.0

        except Exception as exc:
            logger.warning("Whisper transcription failed: %s", exc)

        # ── Librosa vocal features ─────────────────────────────────────────────
        vocal = self._extract_vocal_features(
            audio, transcript, speech_ratio, pause_count
        )

        return SpeechFrame(
            chunk_index    = self._chunk_index,
            transcript     = transcript,
            confidence     = round(confidence, 3),
            language       = detected_lang,
            vocal          = vocal,
            is_speaking    = True,
            audio_duration = round(duration, 3),
            processing_ms  = round((time.perf_counter() - t0) * 1000, 2),
        )

    def _extract_vocal_features(
        self,
        audio:        np.ndarray,
        transcript:   str,
        speech_ratio: float,
        pause_count:  int,
    ) -> VocalFeatures:
        """Extract acoustic features using librosa."""
        try:
            f0 = librosa.yin(
                audio,
                fmin = librosa.note_to_hz('C2'),   # ~65 Hz
                fmax = librosa.note_to_hz('C7'),   # ~2093 Hz
                sr   = self.sample_rate,
            )
            voiced_f0  = f0[f0 > 80]
            pitch_mean = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
            pitch_std  = float(np.std(voiced_f0))  if len(voiced_f0) > 0 else 0.0

            rms         = librosa.feature.rms(y=audio)[0]
            energy_mean = float(np.mean(rms))
            energy_std  = float(np.std(rms))

            centroid          = librosa.feature.spectral_centroid(
                y=audio, sr=self.sample_rate
            )[0]
            spectral_centroid = float(np.mean(centroid))

            word_count      = len(transcript.split()) if transcript else 0
            duration        = len(audio) / self.sample_rate
            speech_rate_wpm = (
                round((word_count / duration) * 60, 1) if duration > 0 else 0.0
            )

            return VocalFeatures(
                pitch_mean_hz     = round(pitch_mean, 2),
                pitch_std_hz      = round(pitch_std, 2),
                energy_mean       = round(energy_mean, 4),
                energy_std        = round(energy_std, 4),
                speech_rate_wpm   = speech_rate_wpm,
                pause_count       = pause_count,
                pause_ratio       = round(1.0 - speech_ratio, 3),
                spectral_centroid = round(spectral_centroid, 2),
            )

        except Exception as exc:
            logger.warning("Vocal feature extraction failed: %s", exc)
            return VocalFeatures()


# ──────────────────────────────────────────────────────────────────────────────
# Device resolver
# ──────────────────────────────────────────────────────────────────────────────

def resolve_audio_device(preferred_devices: list[int]) -> tuple[int, int]:
    """
    Iterate preferred_devices and return the first (device_index, sample_rate)
    combo that actually opens without error.

    Sample rate priority: 16000 first (no resample needed for Whisper),
    then 48000, 44100, 22050 as fallbacks.
    """
    import sounddevice as sd

    # Try 16000 first — avoids resampling entirely when device supports it
    RATES_TO_TRY = [16000, 48000, 44100, 22050]

    for dev_idx in preferred_devices:
        try:
            info = sd.query_devices(dev_idx)
            if info['max_input_channels'] < 1:
                logger.debug("Device [%d] skipped — no input channels", dev_idx)
                continue
            for sr in RATES_TO_TRY:
                try:
                    sd.check_input_settings(
                        device=dev_idx, channels=1, dtype='float32', samplerate=sr
                    )
                    logger.info(
                        "Audio device resolved → [%d] %s @ %d Hz",
                        dev_idx, info['name'], sr
                    )
                    return dev_idx, sr
                except Exception:
                    continue
        except Exception as e:
            logger.debug("Device [%d] probe failed: %s", dev_idx, e)
            continue

    # Last resort: system default input
    default_idx = sd.default.device[0]
    default_sr  = int(sd.query_devices(default_idx)['default_samplerate'])
    logger.warning(
        "No preferred device worked — using system default [%d] @ %d Hz",
        default_idx, default_sr
    )
    return default_idx, default_sr


# ──────────────────────────────────────────────────────────────────────────────
# Microphone capture (async)
# ──────────────────────────────────────────────────────────────────────────────

class MicrophoneStream:
    """
    Async generator that captures microphone audio in chunks and yields
    numpy float32 arrays resampled to WHISPER_SR (16000 Hz).

    Device priority (your machine):
      [1]  MME — 16000 Hz native, no resampling  ← preferred
      [9]  WASAPI — 48000 Hz, resampled to 16000  ← fallback
      [13] WDM-KS — 48000 Hz, resampled to 16000  ← last resort
    """

    def __init__(
        self,
        sample_rate:       int           = WHISPER_SR,
        chunk_seconds:     float         = 2.0,
        device_index:      Optional[int] = None,
        preferred_devices: list[int]     = PREFERRED_DEVICES,
    ):
        self.target_sr         = sample_rate
        self.chunk_seconds     = chunk_seconds
        self.device_index      = device_index
        self.preferred_devices = preferred_devices

        self._actual_device  = None
        self._native_sr      = None
        self._native_samples = None

        self._queue: asyncio.Queue = asyncio.Queue()
        self._stream               = None
        self._loop                 = None

    async def start(self):
        import sounddevice as sd

        # Must capture loop BEFORE stream opens — audio callback runs on a
        # separate C thread and cannot call asyncio.get_event_loop() safely.
        self._loop = asyncio.get_event_loop()

        # ── Resolve device + native sample rate ────────────────────────────
        if self.device_index is not None:
            RATES_TO_TRY = [16000, 48000, 44100, 22050]
            native_sr = None
            for sr in RATES_TO_TRY:
                try:
                    sd.check_input_settings(
                        device=self.device_index, channels=1,
                        dtype='float32', samplerate=sr
                    )
                    native_sr = sr
                    break
                except Exception:
                    continue

            if native_sr is None:
                logger.warning(
                    "Specified device [%d] has no usable sample rate — auto-resolving",
                    self.device_index
                )
                self._actual_device, self._native_sr = resolve_audio_device(
                    self.preferred_devices
                )
            else:
                self._actual_device = self.device_index
                self._native_sr     = native_sr
        else:
            self._actual_device, self._native_sr = resolve_audio_device(
                self.preferred_devices
            )

        self._native_samples = int(self._native_sr * self.chunk_seconds)
        needs_resample       = (self._native_sr != self.target_sr)

        logger.info(
            "MicrophoneStream — device=[%d], native_sr=%d, target_sr=%d, "
            "resample=%s, chunk=%.1fs",
            self._actual_device, self._native_sr, self.target_sr,
            needs_resample, self.chunk_seconds
        )

        # ── Audio callback (runs on PortAudio thread) ──────────────────────
        def callback(indata, frames, time_info, status):
            if status:
                logger.warning("Mic status: %s", status)
            try:
                chunk = indata[:, 0].copy()

                if needs_resample:
                    chunk = librosa.resample(
                        chunk,
                        orig_sr   = self._native_sr,
                        target_sr = self.target_sr,
                    )

                self._loop.call_soon_threadsafe(
                    self._queue.put_nowait,
                    chunk,
                )
            except RuntimeError:
                pass   # loop closed during shutdown
            except Exception as exc:
                logger.warning("Mic callback error: %s", exc)

        # ── Open PortAudio stream ──────────────────────────────────────────
        self._stream = sd.InputStream(
            samplerate = self._native_sr,
            channels   = 1,
            dtype      = np.float32,
            blocksize  = self._native_samples,
            device     = self._actual_device,
            callback   = callback,
        )
        self._stream.start()
        logger.info(
            "MicrophoneStream started (device=%d, %dHz→%dHz, chunk=%.1fs)",
            self._actual_device, self._native_sr, self.target_sr, self.chunk_seconds
        )

    async def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("MicrophoneStream stopped")

    async def chunks(self):
        """Async generator yielding float32 audio at target_sr (16000 Hz)."""
        await self.start()
        try:
            while True:
                chunk = await self._queue.get()
                yield chunk
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()


# ──────────────────────────────────────────────────────────────────────────────
# Rolling metrics aggregator
# ──────────────────────────────────────────────────────────────────────────────

class SpeechAggregator:
    """Rolling statistics over recent speech frames for session scoring."""

    def __init__(self, window_size: int = 20):
        from collections import deque
        self._frames: deque[SpeechFrame] = deque(maxlen=window_size)
        self._all_transcripts: list[str] = []

    def push(self, frame: SpeechFrame):
        self._frames.append(frame)
        if frame.transcript:
            self._all_transcripts.append(frame.transcript)

    def full_transcript(self) -> str:
        return " ".join(self._all_transcripts)

    def summary(self) -> dict:
        if not self._frames:
            return {}

        speaking = [f for f in self._frames if f.is_speaking]
        if not speaking:
            return {"speaking_rate": 0.0}

        avg_pitch  = np.mean([f.vocal.pitch_mean_hz    for f in speaking])
        avg_wpm    = np.mean([f.vocal.speech_rate_wpm   for f in speaking])
        avg_pause  = np.mean([f.vocal.pause_ratio        for f in speaking])
        avg_energy = np.mean([f.vocal.energy_mean        for f in speaking])

        return {
            "speaking_rate":       round(len(speaking) / len(self._frames), 3),
            "avg_pitch_hz":        round(float(avg_pitch), 2),
            "avg_speech_rate_wpm": round(float(avg_wpm), 1),
            "avg_pause_ratio":     round(float(avg_pause), 3),
            "avg_energy":          round(float(avg_energy), 4),
            "total_words":         sum(len(f.transcript.split()) for f in speaking),
            "full_transcript":     self.full_transcript(),
        }