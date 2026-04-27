"""
WebSocket endpoint — Emotion Analysis Module (Module 2)
=======================================================
Route: /ws/emotion-stream

Protocol (server → client):
  { "type": "emotion_frame",   "data": <EmotionFrame.to_dict()> }
  { "type": "emotion_summary", "data": <EmotionAggregator.summary()> }
  { "type": "error",           "message": str }
"""

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from modules.cv_camera import CameraStream
from modules.emotion_analyzer import EmotionAnalyser, EmotionAggregator

logger = logging.getLogger(__name__)
router = APIRouter()

SUMMARY_INTERVAL_FRAMES = 30


@router.websocket("/ws/emotion-stream")
async def emotion_stream_endpoint(
    websocket:    WebSocket,
    camera_index: int = 0,
    fps:          int = 15,
):
    await websocket.accept()
    logger.info("Emotion WebSocket client connected")

    # Shares the same camera stream as CV module in production
    # For standalone testing, opens its own stream
    stream     = CameraStream(camera_index=camera_index, target_fps=fps, emit_thumbnails=False)
    analyser   = EmotionAnalyser(analyse_every=3)
    aggregator = EmotionAggregator(window_size=fps * 10)

    async def send(payload: dict):
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    frame_count = 0
    try:
        async for cv_frame in stream.frames():
            frame_count += 1

            # Emotion analysis is CPU-heavy — run in thread
            emotion_frame = await asyncio.to_thread(
                analyser.analyse_frame,
                cv_frame,           # Pass raw frame — extend CameraStream to yield raw frames
                frame_count,
            )

            aggregator.push(emotion_frame)

            await send({
                "type": "emotion_frame",
                "data": emotion_frame.to_dict(),
            })

            if frame_count % SUMMARY_INTERVAL_FRAMES == 0:
                await send({
                    "type": "emotion_summary",
                    "data": aggregator.summary(),
                })

    except WebSocketDisconnect:
        logger.info("Emotion WebSocket client disconnected")
    except Exception as exc:
        logger.error("Emotion stream error: %s", exc, exc_info=True)
        await send({"type": "error", "message": str(exc)})
    finally:
        await stream.stop()
        logger.info("Emotion WebSocket session ended (frames=%d)", frame_count)