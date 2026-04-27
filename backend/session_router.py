"""
Module 6: Session WebSocket Router
====================================
Route: /ws/session

Handles the full interview session over a single WebSocket connection.

Client → Server messages (JSON):
  { "type": "start",         "config": { candidate_name, job_role, ... } }
  { "type": "next_question" }
  { "type": "end_session"   }
  { "type": "ping"          }
  <binary bytes>             — JPEG frame from browser canvas (for CV analysis)

Server → Client events (JSON):
  session_started, question_ready, cv_update, emotion_update,
  speech_update, answer_scored, session_report, session_ended, error

FIX — event streaming:
  The original code called `async for event in orchestrator.events()` inside a
  `while True` loop, which created a brand-new generator on every iteration and
  reset all state. The fix is to create the generator ONCE and iterate it in a
  dedicated task that runs concurrently with the command listener.

FIX — camera:
  Browser holds camera 0 exclusively on Windows. OpenCV cannot open the same
  device. The fix is to receive JPEG frames from the browser (sent as binary
  WebSocket messages) and feed them directly into the CV/emotion pipeline,
  bypassing OpenCV's VideoCapture entirely.
"""

import asyncio
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from session_orchestrator import SessionOrchestrator, SessionConfig

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/session")
async def session_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("Session WebSocket client connected")

    orchestrator: SessionOrchestrator | None = None

    async def send(payload: dict):
        """Best-effort JSON send — swallow errors on disconnect."""
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    # ── Event streamer ─────────────────────────────────────────────────────────
    # Created once and iterated to completion. Runs as a background task so it
    # does not block the command listener below.
    async def stream_events():
        """Forward orchestrator events to the WebSocket client."""
        try:
            async for event in orchestrator.events():
                await send(event)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Event streamer error: %s", e)
            await send({"type": "error", "message": str(e)})

    # ── Command + frame listener ───────────────────────────────────────────────
    streamer_task: asyncio.Task | None = None

    try:
        while True:
            # receive() returns either {"type": "websocket.receive"} with
            # "text" or "bytes" depending on what the client sent, or
            # {"type": "websocket.disconnect"} when the client disconnects.
            message = await websocket.receive()

            # ── Client disconnected cleanly ────────────────────────────────
            if message.get("type") == "websocket.disconnect":
                logger.info("Session client disconnected (disconnect message)")
                break

            # ── Binary message = JPEG frame from browser canvas ────────────
            if message.get("bytes"):
                if orchestrator and orchestrator._running:
                    await orchestrator.ingest_frame(message["bytes"])
                continue

            # ── Text message = JSON command ────────────────────────────────
            raw = message.get("text", "")
            if not raw:
                continue

            msg = json.loads(raw)

            match msg.get("type"):

                case "start":
                    cfg_data = msg.get("config", {})
                    config   = SessionConfig(
                        candidate_name = cfg_data.get("candidate_name", "Candidate"),
                        job_role       = cfg_data.get("job_role", "Software Engineer"),
                        num_questions  = cfg_data.get("num_questions", 5),
                        difficulty     = cfg_data.get("difficulty", "medium"),
                        whisper_model  = cfg_data.get("whisper_model", "base"),
                        mic_device     = cfg_data.get("mic_device", None),
                        # camera_index no longer needed — frames come from browser
                    )
                    orchestrator = SessionOrchestrator(config)
                    await orchestrator.start()

                    # Start event streamer NOW (after orchestrator is ready)
                    streamer_task = asyncio.create_task(
                        stream_events(), name="event_streamer"
                    )

                case "next_question":
                    if orchestrator:
                        await orchestrator.next_question()

                case "end_session":
                    if orchestrator:
                        await orchestrator.end_session()

                case "ping":
                    await send({"type": "pong"})

                case _:
                    logger.debug("Unknown message type: %s", msg.get("type"))

    except WebSocketDisconnect:
        logger.info("Session client disconnected")
    except Exception as e:
        logger.error("Session endpoint error: %s", e, exc_info=True)
        await send({"type": "error", "message": str(e)})
    finally:
        if streamer_task:
            streamer_task.cancel()
        if orchestrator:
            await orchestrator.stop()
        logger.info("Session WebSocket closed")