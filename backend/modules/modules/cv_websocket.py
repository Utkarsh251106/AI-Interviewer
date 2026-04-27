"""
WebSocket endpoint — CV Camera Module (Module 1)
=================================================
Streams CVFrame JSON payloads to connected clients at the configured frame rate.

Route: /ws/cv-stream

Protocol (server → client):
  { "type": "cv_frame",   "data": <CVFrame.to_dict()> }
  { "type": "cv_summary", "data": <CVMetricsAggregator.summary()> }
  { "type": "error",      "message": str }

Protocol (client → server):
  { "type": "ping" }               → { "type": "pong" }
  { "type": "toggle_thumbnail" }   → toggles base64 thumbnail emission
  { "type": "stop" }               → gracefully stops the stream
"""

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from modules.cv_camera import CameraStream, CVMetricsAggregator, CVFrame

logger = logging.getLogger(__name__)
router = APIRouter()

# Emit a rolling summary every N frames
SUMMARY_INTERVAL_FRAMES = 30


@router.websocket("/ws/cv-stream")
async def cv_stream_endpoint(
    websocket: WebSocket,
    camera_index: int = 0,
    fps: int          = 15,
):
    await websocket.accept()
    logger.info("CV WebSocket client connected")

    stream     = CameraStream(camera_index=camera_index, target_fps=fps, emit_thumbnails=True)
    aggregator = CVMetricsAggregator(window_size=fps * 10)

    async def send_json(payload: dict):
        """Best-effort send; log and swallow on disconnect."""
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    # ── Client message listener (runs concurrently) ──────────────────────────
    async def listen_for_commands():
        try:
            while True:
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                match msg.get("type"):
                    case "ping":
                        await send_json({"type": "pong"})
                    case "toggle_thumbnail":
                        stream.emit_thumbnails = not stream.emit_thumbnails
                    case "stop":
                        await stream.stop()
                        return
                    case _:
                        logger.debug("Unknown client message: %s", msg)
        except WebSocketDisconnect:
            await stream.stop()
        except Exception as exc:
            logger.warning("Command listener error: %s", exc)
            await stream.stop()

    listener_task = asyncio.create_task(listen_for_commands())

    # ── Frame streaming loop ──────────────────────────────────────────────────
    try:
        frame_count = 0
        async for cv_frame in stream.frames():
            aggregator.push(cv_frame)
            frame_count += 1

            await send_json({
                "type": "cv_frame",
                "data": cv_frame.to_dict(),
            })

            # Periodic summary
            if frame_count % SUMMARY_INTERVAL_FRAMES == 0:
                await send_json({
                    "type": "cv_summary",
                    "data": aggregator.summary(),
                })

    except WebSocketDisconnect:
        logger.info("CV WebSocket client disconnected")
    except Exception as exc:
        logger.error("CV stream error: %s", exc, exc_info=True)
        await send_json({"type": "error", "message": str(exc)})
    finally:
        listener_task.cancel()
        await stream.stop()
        logger.info("CV WebSocket session ended (frames=%d)", frame_count if 'frame_count' in dir() else 0)