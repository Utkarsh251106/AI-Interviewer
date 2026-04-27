"""
Module 4: CRUD Operations
==========================
All database read/write operations used across modules.
"""

import logging
from datetime import datetime
from typing import Optional

import sqlalchemy as sa
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from models import Session, CVFrame, EmotionFrame, SpeechFrame, Score

logger = logging.getLogger(__name__)


# ── Sessions ───────────────────────────────────────────────────────────────────

async def create_session(
    db:             AsyncSession,
    candidate_name: Optional[str] = None,
    job_role:       Optional[str] = None,
) -> Session:
    session = Session(
        candidate_name=candidate_name,
        job_role=job_role,
    )
    db.add(session)
    await db.flush()
    logger.info("Session created: %s", session.id)
    return session


async def get_session(
    db:         AsyncSession,
    session_id: str,
) -> Optional[Session]:
    result = await db.execute(
        select(Session).where(Session.id == session_id)
    )
    return result.scalar_one_or_none()


async def end_session(
    db:         AsyncSession,
    session_id: str,
) -> Optional[Session]:
    await db.execute(
        update(Session)
        .where(Session.id == session_id)
        .values(ended_at=datetime.utcnow(), status="completed")
    )
    return await get_session(db, session_id)


async def get_all_sessions(db: AsyncSession) -> list[Session]:
    result = await db.execute(
        select(Session).order_by(Session.started_at.desc())
    )
    return result.scalars().all()


# ── CV Frames ──────────────────────────────────────────────────────────────────

async def save_cv_frame(
    db:         AsyncSession,
    session_id: str,
    frame_data: dict,
) -> CVFrame:
    gaze    = frame_data.get("gaze", {})
    posture = frame_data.get("posture", {})
    face    = frame_data.get("face", {})

    cv = CVFrame(
        session_id           = session_id,
        frame_index          = frame_data.get("frame_index", 0),
        timestamp            = frame_data.get("timestamp", 0.0),
        gaze_pitch           = gaze.get("pitch", 0.0),
        gaze_yaw             = gaze.get("yaw", 0.0),
        gaze_on_camera       = gaze.get("is_looking_at_camera", True),
        gaze_confidence      = gaze.get("confidence", 0.0),
        shoulder_alignment   = posture.get("shoulder_alignment", 0.0),
        head_tilt            = posture.get("head_tilt", 0.0),
        slouch_score         = posture.get("slouch_score", 0.0),
        is_upright           = posture.get("is_upright", True),
        face_detected        = face.get("face_detected", False),
        face_count           = face.get("face_count", 0),
        detection_confidence = face.get("detection_confidence", 0.0),
        processing_ms        = frame_data.get("processing_ms", 0.0),
    )
    db.add(cv)
    await db.flush()
    return cv


# ── Emotion Frames ─────────────────────────────────────────────────────────────

async def save_emotion_frame(
    db:         AsyncSession,
    session_id: str,
    frame_data: dict,
) -> EmotionFrame:
    ef = EmotionFrame(
        session_id       = session_id,
        frame_index      = frame_data.get("frame_index", 0),
        timestamp        = frame_data.get("timestamp", 0.0),
        dominant_emotion = frame_data.get("dominant_emotion", "neutral"),
        confidence       = frame_data.get("confidence", 0.0),
        face_detected    = frame_data.get("face_detected", False),
        emotion_scores   = frame_data.get("scores", {}),
        processing_ms    = frame_data.get("processing_ms", 0.0),
    )
    db.add(ef)
    await db.flush()
    return ef


# ── Speech Frames ──────────────────────────────────────────────────────────────

async def save_speech_frame(
    db:         AsyncSession,
    session_id: str,
    frame_data: dict,
) -> SpeechFrame:
    vocal = frame_data.get("vocal", {})

    sf = SpeechFrame(
        session_id        = session_id,
        chunk_index       = frame_data.get("chunk_index", 0),
        timestamp         = frame_data.get("timestamp", 0.0),
        transcript        = frame_data.get("transcript", ""),
        confidence        = frame_data.get("confidence", 0.0),
        language          = frame_data.get("language", "en"),
        is_speaking       = frame_data.get("is_speaking", False),
        audio_duration    = frame_data.get("audio_duration", 0.0),
        pitch_mean_hz     = vocal.get("pitch_mean_hz", 0.0),
        pitch_std_hz      = vocal.get("pitch_std_hz", 0.0),
        energy_mean       = vocal.get("energy_mean", 0.0),
        energy_std        = vocal.get("energy_std", 0.0),
        speech_rate_wpm   = vocal.get("speech_rate_wpm", 0.0),
        pause_count       = vocal.get("pause_count", 0),
        pause_ratio       = vocal.get("pause_ratio", 0.0),
        spectral_centroid = vocal.get("spectral_centroid", 0.0),
        processing_ms     = frame_data.get("processing_ms", 0.0),
    )
    db.add(sf)
    await db.flush()
    return sf


# ── Scores ─────────────────────────────────────────────────────────────────────

async def save_score(
    db:         AsyncSession,
    session_id: str,
    score_data: dict,
) -> Score:
    score = Score(
        session_id          = session_id,
        overall_score       = score_data.get("overall_score", 0.0),
        communication_score = score_data.get("communication_score", 0.0),
        confidence_score    = score_data.get("confidence_score", 0.0),
        engagement_score    = score_data.get("engagement_score", 0.0),
        eye_contact_score   = score_data.get("eye_contact_score", 0.0),
        posture_score       = score_data.get("posture_score", 0.0),
        strengths           = score_data.get("strengths", ""),
        improvements        = score_data.get("improvements", ""),
        summary             = score_data.get("summary", ""),
        raw_claude_response = score_data.get("raw_claude_response", {}),
    )
    db.add(score)
    await db.flush()
    return score


async def get_score(
    db:         AsyncSession,
    session_id: str,
) -> Optional[Score]:
    result = await db.execute(
        select(Score).where(Score.session_id == session_id)
    )
    return result.scalar_one_or_none()


# ── Session summary for Claude scoring ────────────────────────────────────────

async def get_session_summary(
    db:         AsyncSession,
    session_id: str,
) -> dict:
    # CV summary
    cv_result = await db.execute(
        select(
            sa.func.avg(CVFrame.slouch_score).label("avg_slouch"),
            sa.func.avg(CVFrame.gaze_confidence).label("avg_gaze_conf"),
            sa.func.sum(
                sa.cast(CVFrame.gaze_on_camera, sa.Integer)
            ).label("on_camera_count"),
            sa.func.sum(
                sa.cast(CVFrame.is_upright, sa.Integer)
            ).label("upright_count"),
            sa.func.count(CVFrame.id).label("total_cv_frames"),
        ).where(CVFrame.session_id == session_id)
    )
    cv = cv_result.first()

    # Emotion distribution
    em_result = await db.execute(
        select(
            EmotionFrame.dominant_emotion,
            sa.func.count(EmotionFrame.id).label("count")
        )
        .where(EmotionFrame.session_id == session_id)
        .group_by(EmotionFrame.dominant_emotion)
    )
    emotion_distribution = {
        row.dominant_emotion: row.count for row in em_result
    }

    # Speech summary
    sp_result = await db.execute(
        select(
            sa.func.avg(SpeechFrame.speech_rate_wpm).label("avg_wpm"),
            sa.func.avg(SpeechFrame.pitch_mean_hz).label("avg_pitch"),
            sa.func.avg(SpeechFrame.pause_ratio).label("avg_pause"),
        ).where(
            SpeechFrame.session_id == session_id,
            SpeechFrame.is_speaking == True,
        )
    )
    sp = sp_result.first()

    # Full transcript
    tr_result = await db.execute(
        select(SpeechFrame.transcript)
        .where(
            SpeechFrame.session_id == session_id,
            SpeechFrame.is_speaking == True,
        )
        .order_by(SpeechFrame.chunk_index)
    )
    transcripts = [row.transcript for row in tr_result if row.transcript]
    full_transcript = " ".join(transcripts)

    total = cv.total_cv_frames or 1

    return {
        "session_id":           session_id,
        "gaze_on_camera_rate":  round((cv.on_camera_count or 0) / total, 3),
        "posture_upright_rate": round((cv.upright_count or 0) / total, 3),
        "avg_slouch_score":     round(float(cv.avg_slouch or 0), 3),
        "emotion_distribution": emotion_distribution,
        "avg_speech_rate_wpm":  round(float(sp.avg_wpm or 0), 1),
        "avg_pitch_hz":         round(float(sp.avg_pitch or 0), 2),
        "avg_pause_ratio":      round(float(sp.avg_pause or 0), 3),
        "full_transcript":      full_transcript,
    }