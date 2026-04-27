"""
Module 4: SQLAlchemy Database Models
======================================
Tables:
  - sessions
  - cv_frames
  - emotion_frames
  - speech_frames
  - scores
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    Column, String, Float, Integer,
    Boolean, DateTime, ForeignKey, Text, JSON
)
from sqlalchemy.orm import relationship

from database import Base


def gen_uuid() -> str:
    return str(uuid.uuid4())


# ── Sessions ───────────────────────────────────────────────────────────────────
class Session(Base):
    __tablename__ = "sessions"

    id             = Column(String(36),  primary_key=True, default=gen_uuid)
    candidate_name = Column(String(255), nullable=True)
    job_role       = Column(String(255), nullable=True)
    started_at     = Column(DateTime,    default=datetime.utcnow)
    ended_at       = Column(DateTime,    nullable=True)
    status         = Column(String(50),  default="active")
    notes          = Column(Text,        nullable=True)

    cv_frames      = relationship("CVFrame",      back_populates="session", cascade="all, delete")
    emotion_frames = relationship("EmotionFrame", back_populates="session", cascade="all, delete")
    speech_frames  = relationship("SpeechFrame",  back_populates="session", cascade="all, delete")
    score          = relationship("Score",        back_populates="session", uselist=False, cascade="all, delete")

    def __repr__(self):
        return f"<Session id={self.id} candidate={self.candidate_name}>"


# ── CV Frames ──────────────────────────────────────────────────────────────────
class CVFrame(Base):
    __tablename__ = "cv_frames"

    id                   = Column(String(36), primary_key=True, default=gen_uuid)
    session_id           = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    frame_index          = Column(Integer,    nullable=False)
    timestamp            = Column(Float,      nullable=False)

    gaze_pitch           = Column(Float,   default=0.0)
    gaze_yaw             = Column(Float,   default=0.0)
    gaze_on_camera       = Column(Boolean, default=True)
    gaze_confidence      = Column(Float,   default=0.0)

    shoulder_alignment   = Column(Float,   default=0.0)
    head_tilt            = Column(Float,   default=0.0)
    slouch_score         = Column(Float,   default=0.0)
    is_upright           = Column(Boolean, default=True)

    face_detected        = Column(Boolean, default=False)
    face_count           = Column(Integer, default=0)
    detection_confidence = Column(Float,   default=0.0)
    processing_ms        = Column(Float,   default=0.0)

    session = relationship("Session", back_populates="cv_frames")

    def __repr__(self):
        return f"<CVFrame session={self.session_id} index={self.frame_index}>"


# ── Emotion Frames ─────────────────────────────────────────────────────────────
class EmotionFrame(Base):
    __tablename__ = "emotion_frames"

    id               = Column(String(36), primary_key=True, default=gen_uuid)
    session_id       = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    frame_index      = Column(Integer,    nullable=False)
    timestamp        = Column(Float,      nullable=False)

    dominant_emotion = Column(String(50), default="neutral")
    confidence       = Column(Float,      default=0.0)
    face_detected    = Column(Boolean,    default=False)
    emotion_scores   = Column(JSON,       nullable=True)
    processing_ms    = Column(Float,      default=0.0)

    session = relationship("Session", back_populates="emotion_frames")

    def __repr__(self):
        return f"<EmotionFrame session={self.session_id} emotion={self.dominant_emotion}>"


# ── Speech Frames ──────────────────────────────────────────────────────────────
class SpeechFrame(Base):
    __tablename__ = "speech_frames"

    id                = Column(String(36), primary_key=True, default=gen_uuid)
    session_id        = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    chunk_index       = Column(Integer,    nullable=False)
    timestamp         = Column(Float,      nullable=False)

    transcript        = Column(Text,       nullable=True)
    confidence        = Column(Float,      default=0.0)
    language          = Column(String(10), default="en")
    is_speaking       = Column(Boolean,    default=False)
    audio_duration    = Column(Float,      default=0.0)

    pitch_mean_hz     = Column(Float,   default=0.0)
    pitch_std_hz      = Column(Float,   default=0.0)
    energy_mean       = Column(Float,   default=0.0)
    energy_std        = Column(Float,   default=0.0)
    speech_rate_wpm   = Column(Float,   default=0.0)
    pause_count       = Column(Integer, default=0)
    pause_ratio       = Column(Float,   default=0.0)
    spectral_centroid = Column(Float,   default=0.0)
    processing_ms     = Column(Float,   default=0.0)

    session = relationship("Session", back_populates="speech_frames")

    def __repr__(self):
        return f"<SpeechFrame session={self.session_id} chunk={self.chunk_index}>"


# ── Scores ─────────────────────────────────────────────────────────────────────
class Score(Base):
    __tablename__ = "scores"

    id                  = Column(String(36), primary_key=True, default=gen_uuid)
    session_id          = Column(String(36), ForeignKey("sessions.id"), nullable=False, unique=True)
    created_at          = Column(DateTime,   default=datetime.utcnow)

    overall_score       = Column(Float, default=0.0)
    communication_score = Column(Float, default=0.0)
    confidence_score    = Column(Float, default=0.0)
    engagement_score    = Column(Float, default=0.0)
    eye_contact_score   = Column(Float, default=0.0)
    posture_score       = Column(Float, default=0.0)

    strengths           = Column(Text, nullable=True)
    improvements        = Column(Text, nullable=True)
    summary             = Column(Text, nullable=True)
    raw_claude_response = Column(JSON, nullable=True)

    session = relationship("Session", back_populates="score")

    def __repr__(self):
        return f"<Score session={self.session_id} overall={self.overall_score}>"