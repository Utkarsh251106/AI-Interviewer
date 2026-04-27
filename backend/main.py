"""
Interview AI — FastAPI Application
====================================
Module 1: CV Camera       (MediaPipe gaze + posture)
Module 2: Emotion         (DeepFace)
Module 3: Speech          (Whisper + librosa)
Module 4: Database        (SQLAlchemy + MySQL)
Module 5: AI Scoring      (Groq)
Module 6: Orchestrator    (Session management)
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from database import init_db
from modules.cv_camera         import CVAnalyser
from modules.cv_websocket      import router as cv_router
from modules.emotion_websocket import router as emotion_router
from modules.speech_websocket  import router as speech_router
from session_router            import router as session_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

_log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()

    # Pre-warm CVAnalyser so MediaPipe model files are downloaded NOW at
    # server startup, not on the first WebSocket connection (which would
    # cause a multi-minute timeout for the first user).
    _log.info("Pre-warming CVAnalyser — downloading models if needed…")
    _cv = await asyncio.to_thread(CVAnalyser)
    _cv.close()
    _log.info("CVAnalyser pre-warm complete — models ready")

    _log.info("Interview AI backend starting up")
    yield
    _log.info("Interview AI backend shutting down")


app = FastAPI(
    title="Interview AI",
    version="6.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cv_router)
app.include_router(emotion_router)
app.include_router(speech_router)
app.include_router(session_router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "modules": ["cv_camera", "emotion", "speech", "database", "claude", "orchestrator"]
    }