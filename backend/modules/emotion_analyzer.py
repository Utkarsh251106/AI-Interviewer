"""
Module 2: Emotion Analysis
===========================
Real-time facial emotion detection using DeepFace.
Runs asynchronously alongside the CV camera module.

Emotions detected: angry, disgust, fear, happy, sad, surprise, neutral
Pipeline:
  Camera Frame → DeepFace.analyze() → EmotionFrame → WebSocket broadcast
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import deque

import numpy as np
import cv2
from deepface import DeepFace

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Data contracts
# ──────────────────────────────────────────────────────────────────────────────

EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

@dataclass
class EmotionScores:
    """Raw probability scores for each emotion (sum to ~100)."""
    angry:    float = 0.0
    disgust:  float = 0.0
    fear:     float = 0.0
    happy:    float = 0.0
    sad:      float = 0.0
    surprise: float = 0.0
    neutral:  float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def dominant(self) -> str:
        return max(asdict(self), key=lambda k: getattr(self, k))


@dataclass
class EmotionFrame:
    """Complete emotion analysis result for one frame."""
    timestamp:       float = field(default_factory=time.time)
    frame_index:     int   = 0
    scores:          EmotionScores = field(default_factory=EmotionScores)
    dominant_emotion: str  = "neutral"
    confidence:      float = 0.0      # Score of the dominant emotion / 100
    face_detected:   bool  = False
    processing_ms:   float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d['scores'] = self.scores.to_dict()
        return d


# ──────────────────────────────────────────────────────────────────────────────
# Core analyser
# ──────────────────────────────────────────────────────────────────────────────

class EmotionAnalyser:
    """
    Wraps DeepFace emotion analysis with frame skipping and
    result smoothing for stable real-time output.

    DeepFace is slow (~100–300ms per frame on CPU) so we:
      1. Only analyse every Nth frame (analyse_every)
      2. Cache the last result and return it for skipped frames
      3. Apply exponential smoothing to emotion scores

    Usage:
        analyser = EmotionAnalyser()
        frame = analyser.analyse_frame(bgr_frame, frame_index)
        print(frame.dominant_emotion)
    """

    def __init__(
        self,
        backend:        str   = "opencv",   # Face detector: opencv | retinaface | mtcnn
        model:          str   = "Emotion",  # DeepFace model name
        analyse_every:  int   = 3,          # Analyse every Nth frame (skip rest)
        smooth_factor:  float = 0.4,        # EMA smoothing (0=no smoothing, 1=instant)
        enforce_detection: bool = False,    # Don't raise on no-face frames
    ):
        self.backend           = backend
        self.analyse_every     = analyse_every
        self.smooth_factor     = smooth_factor
        self.enforce_detection = enforce_detection

        # Cached last result (returned for skipped frames)
        self._last_frame: Optional[EmotionFrame] = None

        # Smoothed scores (EMA)
        self._smoothed = {e: 0.0 for e in EMOTION_LABELS}
        self._smoothed["neutral"] = 100.0

        logger.info(
            "EmotionAnalyser ready — backend=%s, analyse_every=%d, smooth=%.1f",
            backend, analyse_every, smooth_factor
        )

    def analyse_frame(self, frame_bgr: np.ndarray, frame_index: int = 0) -> EmotionFrame:
        """
        Analyse a BGR frame. Returns cached result on skipped frames.
        Synchronous — wrap with asyncio.to_thread() for async use.
        """
        # Skip analysis and return cached result if:
        #  - not the Nth frame AND we already have a cached result
        if self._last_frame is not None and (frame_index % self.analyse_every != 0):
            cached = EmotionFrame(
                frame_index      = frame_index,
                scores           = self._last_frame.scores,
                dominant_emotion = self._last_frame.dominant_emotion,
                confidence       = self._last_frame.confidence,
                face_detected    = self._last_frame.face_detected,
                processing_ms    = 0.0,   # cached — no compute
            )
            return cached

        t0 = time.perf_counter()

        try:
            results = DeepFace.analyze(
                img_path          = frame_bgr,
                actions           = ["emotion"],
                detector_backend  = self.backend,
                enforce_detection = self.enforce_detection,
                silent            = True,
            )

            # DeepFace returns a list when multiple faces found
            result = results[0] if isinstance(results, list) else results
            raw_scores = result.get("emotion", {})

            # Apply EMA smoothing
            for emotion in EMOTION_LABELS:
                raw = raw_scores.get(emotion, 0.0)
                self._smoothed[emotion] = (
                    self.smooth_factor * raw +
                    (1 - self.smooth_factor) * self._smoothed[emotion]
                )

            scores = EmotionScores(**{e: round(self._smoothed[e], 2) for e in EMOTION_LABELS})
            dominant = scores.dominant()
            confidence = round(getattr(scores, dominant) / 100.0, 3)

            emotion_frame = EmotionFrame(
                frame_index      = frame_index,
                scores           = scores,
                dominant_emotion = dominant,
                confidence       = confidence,
                face_detected    = True,
                processing_ms    = round((time.perf_counter() - t0) * 1000, 2),
            )

        except Exception as exc:
            # No face detected or DeepFace error — return neutral
            # WARNING level so errors are visible in server logs
            logger.warning("EmotionAnalyser frame %d: %s", frame_index, exc)
            emotion_frame = EmotionFrame(
                frame_index   = frame_index,
                face_detected = False,
                processing_ms = round((time.perf_counter() - t0) * 1000, 2),
            )

        self._last_frame = emotion_frame
        return emotion_frame


# ──────────────────────────────────────────────────────────────────────────────
# Rolling metrics aggregator
# ──────────────────────────────────────────────────────────────────────────────

class EmotionAggregator:
    """
    Tracks emotion distribution over a rolling window.
    Produces summary stats for the session scorer (Module 5).
    """

    def __init__(self, window_size: int = 150):
        self.window_size = window_size
        self._frames: deque[EmotionFrame] = deque(maxlen=window_size)

    def push(self, frame: EmotionFrame):
        self._frames.append(frame)

    def summary(self) -> dict:
        if not self._frames:
            return {}

        detected = [f for f in self._frames if f.face_detected]
        if not detected:
            return {"face_detected_rate": 0.0}

        # Dominant emotion distribution
        from collections import Counter
        counts = Counter(f.dominant_emotion for f in detected)
        total  = len(detected)
        distribution = {e: round(counts.get(e, 0) / total, 3) for e in EMOTION_LABELS}

        # Average scores across window
        avg_scores = {}
        for e in EMOTION_LABELS:
            avg_scores[f"avg_{e}"] = round(
                np.mean([getattr(f.scores, e) for f in detected]), 2
            )

        # Engagement proxy: happy + surprise − (sad + angry + fear)
        engagement = round(
            (distribution.get("happy", 0) + distribution.get("surprise", 0)) -
            (distribution.get("sad", 0) + distribution.get("angry", 0) + distribution.get("fear", 0)),
            3
        )

        return {
            "window_frames":      len(self._frames),
            "face_detected_rate": round(len(detected) / len(self._frames), 3),
            "dominant_distribution": distribution,
            "engagement_score":   engagement,
            **avg_scores,
        }