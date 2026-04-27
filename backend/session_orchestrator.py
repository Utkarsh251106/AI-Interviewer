"""
Module 6: Session Orchestrator
================================
Coordinates all modules into a single live interview session:
  1. Creates DB session record
  2. Runs CV + Emotion analysis on browser-sent JPEG frames
  3. Runs Speech analysis on microphone chunks
  4. Saves all frame data to MySQL in real time
  5. Manages question flow
  6. Scores each answer via Groq/Claude
  7. Generates final report when session ends

FIX — camera conflict:
  Removed OpenCV CameraStream entirely. Browser sends JPEG frames as binary
  WebSocket messages via a canvas capture loop (5 FPS). These are decoded with
  cv2.imdecode() and passed directly to the CV and emotion pipelines.
  This resolves the Windows exclusive-access conflict where the browser and
  OpenCV both tried to open the same physical camera device.

FIX — event streaming:
  events() is now a clean async generator. session_router.py creates it once
  and iterates it in a dedicated task — no more per-loop generator recreation.

FIX — microphone:
  chunk_seconds changed 3.0 → 2.0 for faster transcription feedback.
  mic_device passed through from frontend config so the correct device is used.

FIX — vocal serialization:
  speech_update now uses speech_frame.vocal.to_dict() instead of .__dict__
  to match the dataclass contract and avoid attribute resolution issues.
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional, AsyncGenerator

import cv2
import numpy as np

from database import AsyncSessionLocal
from crud import (
    create_session, end_session,
    save_cv_frame, save_emotion_frame,
    save_speech_frame, save_score,
    get_session_summary,
)
from claude_service import (
    generate_questions,
    score_answer,
    generate_session_report,
)
from modules.cv_camera        import CVAnalyser, CVMetricsAggregator
from modules.emotion_analyzer import EmotionAnalyser, EmotionAggregator
from modules.speech_analyzer  import MicrophoneStream, SpeechAnalyser, SpeechAggregator

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Session configuration
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SessionConfig:
    candidate_name:     str          = "Candidate"
    job_role:           str          = "Software Engineer"
    num_questions:      int          = 5
    difficulty:         str          = "medium"
    whisper_model:      str          = "base"
    mic_device:         Optional[int] = None   # None = auto-resolve in MicrophoneStream
    target_fps:         int          = 15
    save_every_n_frames: int         = 5


# ──────────────────────────────────────────────────────────────────────────────
# Event helper
# ──────────────────────────────────────────────────────────────────────────────

def make_event(event_type: str, data: dict) -> dict:
    return {
        "type":      event_type,
        "timestamp": time.time(),
        "data":      data,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ──────────────────────────────────────────────────────────────────────────────

class SessionOrchestrator:
    """
    Manages the full lifecycle of one interview session.

    Camera frames arrive via ingest_frame(jpeg_bytes) called by session_router
    whenever the browser sends a binary WebSocket message.

    Audio is captured directly from the microphone via MicrophoneStream.
    """

    def __init__(self, config: SessionConfig):
        self.config      = config
        self.session_id: Optional[str] = None
        self._running    = False
        self._event_queue: asyncio.Queue = asyncio.Queue()

        # Frame queue — browser JPEG bytes land here, _cv_loop consumes them
        self._frame_queue: asyncio.Queue = asyncio.Queue(maxsize=10)

        # CV processor (no VideoCapture — accepts raw BGR frames)
        self._cv_processor    = CVAnalyser()
        self._emotion_analyser = EmotionAnalyser(analyse_every=3)
        self._speech_analyser  = SpeechAnalyser(whisper_model=config.whisper_model)
        self._mic              = MicrophoneStream(
            sample_rate   = 16000,
            chunk_seconds = 2.0,                # faster transcription
            device_index  = config.mic_device,  # from frontend config
        )

        # Aggregators
        self._cv_agg      = CVMetricsAggregator(window_size=config.target_fps * 10)
        self._emotion_agg = EmotionAggregator(window_size=150)
        self._speech_agg  = SpeechAggregator(window_size=20)

        # Session state
        self._questions:       list[dict] = []
        self._current_q_index: int        = 0
        self._answer_scores:   list[dict] = []
        self._current_answer_start: float = 0.0

        # Background tasks
        self._tasks: list[asyncio.Task] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    async def start(self) -> str:
        """
        Initialise session — creates DB record, generates questions,
        starts background tasks.
        Returns session_id.
        """
        logger.info(
            "Starting session for %s — %s",
            self.config.candidate_name, self.config.job_role
        )

        # Create DB session
        async with AsyncSessionLocal() as db:
            session = await create_session(
                db,
                candidate_name = self.config.candidate_name,
                job_role       = self.config.job_role,
            )
            await db.commit()
            self.session_id = session.id

        # Generate questions via Claude/Groq
        self._questions = await generate_questions(
            job_role      = self.config.job_role,
            num_questions = self.config.num_questions,
            difficulty    = self.config.difficulty,
        )

        self._running = True

        # Notify frontend
        await self._emit("session_started", {
            "session_id":     self.session_id,
            "candidate_name": self.config.candidate_name,
            "job_role":       self.config.job_role,
            "num_questions":  len(self._questions),
        })

        await self._emit_next_question()

        # Start background loops
        self._tasks = [
            asyncio.create_task(self._cv_loop(),     name="cv_loop"),
            asyncio.create_task(self._speech_loop(), name="speech_loop"),
        ]

        logger.info("Session %s started", self.session_id)
        return self.session_id

    async def stop(self):
        """Cancel all background tasks and release resources."""
        if not self._running and not self._tasks:
            return
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        await self._mic.stop()
        logger.info("Session %s stopped", self.session_id)

    async def ingest_frame(self, jpeg_bytes: bytes):
        """
        Called by session_router whenever the browser sends a binary frame.
        Decodes JPEG → BGR numpy array and puts it in the frame queue.
        Drops the frame silently if the queue is full (backpressure).
        """
        try:
            arr  = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                logger.warning("ingest_frame: cv2.imdecode returned None")
                return
            # Mirror correction — browser canvas mirrors the video feed
            bgr = cv2.flip(bgr, 1)
            self._frame_queue.put_nowait(bgr)
        except asyncio.QueueFull:
            pass   # drop frame — CV loop is behind
        except Exception as e:
            logger.warning("ingest_frame error: %s", e)

    async def next_question(self):
        """Score current answer, advance to next question or finish session."""
        await self._score_current_answer()
        self._current_q_index += 1

        if self._current_q_index < len(self._questions):
            await self._emit_next_question()
        else:
            await self._finish_session()

    async def end_session(self):
        """Force-end session from frontend End Session button."""
        await self._score_current_answer()
        await self._finish_session()

    async def events(self) -> AsyncGenerator[dict, None]:
        """
        Async generator — yields events until session ends and queue drains.
        Must be iterated by a SINGLE consumer task. session_router creates
        this generator once and iterates it in a dedicated asyncio.Task.
        """
        while self._running or not self._event_queue.empty():
            try:
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=1.0,
                )
                yield event
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    # ── Background loops ───────────────────────────────────────────────────────

    async def _cv_loop(self):
        """
        Consumes BGR frames from _frame_queue (put there by ingest_frame).
        Runs CVProcessor + EmotionAnalyser on each frame.
        Emits cv_update and emotion_update events.
        """
        frame_count = 0
        try:
            while self._running:
                try:
                    bgr = await asyncio.wait_for(
                        self._frame_queue.get(),
                        timeout=1.0,
                    )
                except asyncio.TimeoutError:
                    continue   # no frame yet, keep waiting

                frame_count += 1

                # Run CV analysis in thread (MediaPipe is CPU-bound)
                cv_frame = await asyncio.to_thread(
                    self._cv_processor.analyse_frame, bgr
                )
                self._cv_agg.push(cv_frame)

                # Run emotion analysis in thread (DeepFace is CPU-bound)
                emotion_frame = await asyncio.to_thread(
                    self._emotion_analyser.analyse_frame,
                    cv_frame,
                    frame_count,
                )
                self._emotion_agg.push(emotion_frame)

                # Save to DB every N frames (fire and forget)
                if frame_count % self.config.save_every_n_frames == 0:
                    asyncio.create_task(
                        self._save_cv_emotion(
                            cv_frame.to_dict(),
                            emotion_frame.to_dict()
                        )
                    )

                # Emit to frontend
                await self._emit("cv_update", {
                    "gaze":          cv_frame.gaze.__dict__,
                    "posture":       cv_frame.posture.__dict__,
                    "face":          cv_frame.face.__dict__,
                    "processing_ms": cv_frame.processing_ms,
                })

                await self._emit("emotion_update", {
                    "dominant_emotion": emotion_frame.dominant_emotion,
                    "confidence":       emotion_frame.confidence,
                    "scores":           emotion_frame.scores.__dict__,
                })

        except asyncio.CancelledError:
            logger.info("CV loop cancelled after %d frames", frame_count)
        except Exception as e:
            logger.error("CV loop error: %s", e, exc_info=True)
            await self._emit("error", {"message": f"CV error: {str(e)}"})

    async def _speech_loop(self):
        """
        Streams audio chunks from MicrophoneStream.
        Runs Whisper + librosa in a thread on each chunk.
        Emits speech_update events.
        """
        chunk_count = 0
        try:
            async for audio_chunk in self._mic.chunks():
                if not self._running:
                    break

                chunk_count += 1

                # Whisper + librosa are CPU-bound — run in thread
                speech_frame = await asyncio.to_thread(
                    self._speech_analyser.analyse_chunk,
                    audio_chunk,
                )
                self._speech_agg.push(speech_frame)

                # Save to DB (fire and forget)
                asyncio.create_task(
                    self._save_speech(speech_frame.to_dict())
                )

                # Use to_dict() not .__dict__ — dataclass nested fields
                await self._emit("speech_update", {
                    "transcript":  speech_frame.transcript,
                    "is_speaking": speech_frame.is_speaking,
                    "vocal":       speech_frame.vocal.to_dict(),   # FIXED
                    "confidence":  speech_frame.confidence,
                })

        except asyncio.CancelledError:
            logger.info("Speech loop cancelled after %d chunks", chunk_count)
        except Exception as e:
            logger.error("Speech loop error: %s", e, exc_info=True)
            await self._emit("error", {"message": f"Speech error: {str(e)}"})

    # ── Scoring ────────────────────────────────────────────────────────────────

    async def _score_current_answer(self):
        if self._current_q_index >= len(self._questions):
            return

        question        = self._questions[self._current_q_index]
        cv_summary      = self._cv_agg.summary()
        emotion_summary = self._emotion_agg.summary()
        speech_summary  = self._speech_agg.summary()
        transcript      = speech_summary.get("full_transcript", "")

        logger.info(
            "Scoring Q%d: %s…",
            self._current_q_index + 1, question["question"][:60]
        )

        score = await score_answer(
            question        = question["question"],
            transcript      = transcript,
            cv_summary      = cv_summary,
            emotion_summary = emotion_summary,
            speech_summary  = speech_summary,
            key_points      = question.get("key_points", []),
        )

        score["question_id"] = question["id"]
        score["question"]    = question["question"]
        score["transcript"]  = transcript
        self._answer_scores.append(score)

        await self._emit("answer_scored", {
            "question_index": self._current_q_index,
            "question":       question["question"],
            "score":          score,
        })

    async def _finish_session(self):
        logger.info("Finishing session %s", self.session_id)

        async with AsyncSessionLocal() as db:
            session_summary = await get_session_summary(db, self.session_id)

        report = await generate_session_report(
            job_role        = self.config.job_role,
            candidate_name  = self.config.candidate_name,
            session_summary = session_summary,
            answer_scores   = self._answer_scores,
        )

        async with AsyncSessionLocal() as db:
            await save_score(db, self.session_id, {
                "overall_score":       report.get("overall_score", 0),
                "communication_score": report.get("communication_score", 0),
                "confidence_score":    report.get("confidence_score", 0),
                "engagement_score":    report.get("engagement_score", 0),
                "eye_contact_score":   report.get("eye_contact_score", 0),
                "posture_score":       report.get("posture_score", 0),
                "strengths":           report.get("strengths", ""),
                "improvements":        report.get("improvements", ""),
                "summary":             report.get("summary", ""),
                "raw_claude_response": report,
            })
            await end_session(db, self.session_id)
            await db.commit()

        await self._emit("session_report", {
            "session_id":    self.session_id,
            "report":        report,
            "answer_scores": self._answer_scores,
        })

        await self._emit("session_ended", {
            "session_id": self.session_id,
            "message":    "Interview session completed successfully",
        })

        self._running = False

    # ── DB helpers ─────────────────────────────────────────────────────────────

    async def _save_cv_emotion(self, cv_data: dict, emotion_data: dict):
        try:
            async with AsyncSessionLocal() as db:
                await save_cv_frame(db, self.session_id, cv_data)
                await save_emotion_frame(db, self.session_id, emotion_data)
                await db.commit()
        except Exception as e:
            logger.warning("Failed to save CV/emotion frame: %s", e)

    async def _save_speech(self, speech_data: dict):
        try:
            async with AsyncSessionLocal() as db:
                await save_speech_frame(db, self.session_id, speech_data)
                await db.commit()
        except Exception as e:
            logger.warning("Failed to save speech frame: %s", e)

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _emit(self, event_type: str, data: dict):
        await self._event_queue.put(make_event(event_type, data))

    async def _emit_next_question(self):
        if self._current_q_index < len(self._questions):
            q = self._questions[self._current_q_index]
            self._current_answer_start = time.time()
            await self._emit("question_ready", {
                "question_index":            self._current_q_index,
                "total_questions":           len(self._questions),
                "question":                  q["question"],
                "category":                  q.get("category", "general"),
                "expected_duration_seconds": q.get("expected_duration_seconds", 120),
            })