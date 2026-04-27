"""
WebSocket endpoint — Speech Analysis Module (Module 3)
======================================================
Route: /ws/speech-stream

Protocol (server → client):
  { "type": "speech_frame",   "data": <SpeechFrame.to_dict()> }
  { "type": "speech_summary", "data": <SpeechAggregator.summary()> }
  { "type": "transcript",     "text": str }
  { "type": "error",          "message": str }
"""

import asyncio
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from modules.speech_analyzer import MicrophoneStream, SpeechAnalyser, SpeechAggregator

logger = logging.getLogger(__name__)
router = APIRouter()

SUMMARY_INTERVAL_CHUNKS = 5


@router.websocket("/ws/speech-stream")
async def speech_stream_endpoint(
    websocket: WebSocket,
    model:     str = "base",
):
    await websocket.accept()
    logger.info("Speech WebSocket client connected")

    mic        = MicrophoneStream(sample_rate=16000, chunk_seconds=3.0)
    analyser   = SpeechAnalyser(whisper_model=model)
    aggregator = SpeechAggregator(window_size=20)

    async def send(payload: dict):
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    chunk_count = 0
    try:
        async for audio_chunk in mic.chunks():
            chunk_count += 1

            # Whisper is CPU-heavy — run in thread
            speech_frame = await asyncio.to_thread(
                analyser.analyse_chunk,
                audio_chunk,
            )

            aggregator.push(speech_frame)

            await send({
                "type": "speech_frame",
                "data": speech_frame.to_dict(),
            })

            # Stream transcript live as it comes in
            if speech_frame.transcript:
                await send({
                    "type": "transcript",
                    "text": speech_frame.transcript,
                })

            if chunk_count % SUMMARY_INTERVAL_CHUNKS == 0:
                await send({
                    "type": "speech_summary",
                    "data": aggregator.summary(),
                })

    except WebSocketDisconnect:
        logger.info("Speech WebSocket client disconnected")
    except Exception as exc:
        logger.error("Speech stream error: %s", exc, exc_info=True)
        await send({"type": "error", "message": str(exc)})
    finally:
        logger.info("Speech WebSocket session ended (chunks=%d)", chunk_count)
