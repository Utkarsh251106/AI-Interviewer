"""
Module 1: Computer Vision Camera Module
========================================
Real-time gaze tracking, posture analysis, and facial landmark detection
using MediaPipe. Designed for async WebSocket streaming via FastAPI.

Pipeline:
  Camera Frame → MediaPipe FaceMesh + Pose → Gaze Vector → Posture Score
              → CVFrame dataclass → JSON payload → WebSocket broadcast
"""

import asyncio
import base64
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Optional, AsyncGenerator

import urllib.request
import pathlib
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core import base_options as mp_base
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Data contracts — typed, serialisable, version-stable
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GazeData:
    """Gaze direction derived from iris + eye-corner landmarks."""
    pitch: float = 0.0          # Up/down angle in degrees  (+ = looking up)
    yaw: float   = 0.0          # Left/right angle in degrees (+ = looking right)
    is_looking_at_camera: bool = True
    confidence: float = 0.0     # 0–1 based on landmark visibility scores

@dataclass
class PostureData:
    """Upper-body posture from MediaPipe Pose landmarks."""
    shoulder_alignment: float = 0.0   # Horizontal tilt in degrees (0 = level)
    head_tilt: float          = 0.0   # Head roll in degrees
    slouch_score: float       = 0.0   # 0 (perfect) → 1 (severe slouch)
    is_upright: bool          = True

@dataclass
class FacePresenceData:
    """Face detection metadata."""
    face_detected: bool        = False
    face_count: int            = 0
    face_bbox: Optional[dict]  = None  # {x, y, w, h} normalised 0–1
    detection_confidence: float = 0.0

@dataclass
class CVFrame:
    """Complete CV analysis result for one video frame."""
    timestamp: float                 = field(default_factory=time.time)
    frame_index: int                 = 0
    gaze: GazeData                   = field(default_factory=GazeData)
    posture: PostureData             = field(default_factory=PostureData)
    face: FacePresenceData           = field(default_factory=FacePresenceData)
    # Base64-encoded JPEG thumbnail (optional, for debugging/UI preview)
    thumbnail_b64: Optional[str]     = None
    processing_ms: float             = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


# ──────────────────────────────────────────────────────────────────────────────
# Core analyser
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# Adapters — bridge mediapipe 0.10.x Tasks API results to the same interface
# the parsers below expect (previously provided by mp.solutions).
# This avoids rewriting _parse_face / _parse_gaze / _parse_posture.
# ──────────────────────────────────────────────────────────────────────────────

class _LandmarkList:
    """Wraps a List[NormalizedLandmark] to expose a .landmark attribute."""
    def __init__(self, landmarks):
        self.landmark = landmarks  # list of NormalizedLandmark


class _FaceResultAdapter:
    """Adapts FaceLandmarkerResult → result.multi_face_landmarks[i].landmark"""
    def __init__(self, result):
        if result.face_landmarks:
            self.multi_face_landmarks = [
                _LandmarkList(face) for face in result.face_landmarks
            ]
        else:
            self.multi_face_landmarks = None


class _PoseResultAdapter:
    """Adapts PoseLandmarkerResult → result.pose_landmarks.landmark"""
    def __init__(self, result):
        if result.pose_landmarks:
            self.pose_landmarks = _LandmarkList(result.pose_landmarks[0])
        else:
            self.pose_landmarks = None


class CVAnalyser:
    """
    Wraps MediaPipe FaceMesh + Pose into a single, frame-level analysis call.

    Designed for use inside an async generator that reads frames from OpenCV.
    Thread-safe: MediaPipe solutions are NOT thread-safe — keep one analyser
    per coroutine / per camera stream. For multi-stream deployments, instantiate
    one CVAnalyser per WebSocket connection.

    Key MediaPipe landmarks used
    ────────────────────────────
    FaceMesh (468 points):
      Left iris centre  → 468  (point 0 of iris ring)
      Right iris centre → 473
      Left eye corners  → 33 (inner), 133 (outer)
      Right eye corners → 362 (inner), 263 (outer)
      Nose tip          → 1
      Chin              → 152
      Left cheek        → 234
      Right cheek       → 454

    Pose (33 body landmarks):
      Left shoulder  → 11
      Right shoulder → 12
      Left ear       → 7
      Right ear      → 8
    """

    # Landmark index constants — named for readability
    _IRIS_LEFT_CENTER  = 468
    _IRIS_RIGHT_CENTER = 473
    _EYE_LEFT_INNER    = 133
    _EYE_LEFT_OUTER    = 33
    _EYE_RIGHT_INNER   = 362
    _EYE_RIGHT_OUTER   = 263
    _NOSE_TIP          = 1
    _CHIN              = 152
    _LEFT_CHEEK        = 234
    _RIGHT_CHEEK       = 454

    _SHOULDER_LEFT     = 11
    _SHOULDER_RIGHT    = 12
    _EAR_LEFT          = 7
    _EAR_RIGHT         = 8

    # Gaze thresholds (degrees) — tune per deployment environment
    GAZE_OFF_CAMERA_PITCH_DEG = 20.0
    GAZE_OFF_CAMERA_YAW_DEG   = 25.0

    # URLs for MediaPipe 0.10.x task model files (downloaded once on first run)
    _FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    _POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

    def __init__(
        self,
        face_mesh_max_faces: int = 1,
        min_face_detection_confidence: float = 0.6,
        min_face_tracking_confidence: float  = 0.5,
        min_pose_detection_confidence: float = 0.6,
        min_pose_tracking_confidence: float  = 0.5,
        thumbnail_size: tuple[int, int]      = (160, 120),
        emit_thumbnails: bool                = False,
    ):
        self.thumbnail_size  = thumbnail_size
        self.emit_thumbnails = emit_thumbnails

        # ── Download model files on first run (cached in project root) ──────
        face_model_path = self._ensure_model("face_landmarker.task", self._FACE_MODEL_URL)
        pose_model_path = self._ensure_model("pose_landmarker_lite.task", self._POSE_MODEL_URL)

        # ── FaceLandmarker (replaces FaceMesh in mediapipe 0.10.x) ──────────
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=face_model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=face_mesh_max_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_detection_confidence,
            min_tracking_confidence=min_face_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._face_mesh = mp_vision.FaceLandmarker.create_from_options(face_opts)

        # ── PoseLandmarker (replaces Pose in mediapipe 0.10.x) ──────────────
        pose_opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_base.BaseOptions(model_asset_path=pose_model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_detection_confidence,
            min_tracking_confidence=min_pose_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._pose = mp_vision.PoseLandmarker.create_from_options(pose_opts)

        self._frame_index = 0
        logger.info("CVAnalyser initialised — FaceLandmarker + PoseLandmarker ready")

    @staticmethod
    def _ensure_model(filename: str, url: str) -> str:
        """Download a .task model file if not already present. Returns local path."""
        model_dir = pathlib.Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / filename
        if not model_path.exists():
            logger.info("Downloading model %s …", filename)
            urllib.request.urlretrieve(url, model_path)
            logger.info("Model saved to %s", model_path)
        return str(model_path)

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyse_frame(self, frame_bgr: np.ndarray) -> CVFrame:
        """
        Analyse a single BGR frame (from OpenCV) and return a CVFrame.
        This is a synchronous call — wrap with asyncio.to_thread() for async use.
        """
        t0 = time.perf_counter()
        self._frame_index += 1

        # MediaPipe Tasks API requires RGB as mp.Image
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # ── Run inference ───────────────────────────────────────────────────
        face_result = self._face_mesh.detect(mp_image)
        pose_result = self._pose.detect(mp_image)

        # ── Adapt results to legacy-compatible structure for parsers ────────
        # FaceLandmarkerResult: face_landmarks = List[List[NormalizedLandmark]]
        # PoseLandmarkerResult: pose_landmarks = List[List[NormalizedLandmark]]
        face_result_adapted = _FaceResultAdapter(face_result)
        pose_result_adapted  = _PoseResultAdapter(pose_result)

        # ── Parse results ───────────────────────────────────────────────────
        face_data    = self._parse_face(face_result_adapted, w, h)
        gaze_data    = self._parse_gaze(face_result_adapted, w, h)
        posture_data = self._parse_posture(pose_result_adapted, w, h)

        # ── Optional thumbnail ──────────────────────────────────────────────
        thumbnail = None
        if self.emit_thumbnails:
            thumbnail = self._encode_thumbnail(frame_bgr)

        processing_ms = (time.perf_counter() - t0) * 1000

        return CVFrame(
            frame_index     = self._frame_index,
            gaze            = gaze_data,
            posture         = posture_data,
            face            = face_data,
            thumbnail_b64   = thumbnail,
            processing_ms   = round(processing_ms, 2),
        )

    def close(self):
        """Release MediaPipe resources."""
        self._face_mesh.close()
        self._pose.close()
        logger.info("CVAnalyser closed")

    # ── Face presence ──────────────────────────────────────────────────────────

    def _parse_face(self, face_result, w: int, h: int) -> FacePresenceData:
        if not face_result.multi_face_landmarks:
            return FacePresenceData(face_detected=False)

        lms = face_result.multi_face_landmarks[0].landmark

        # Bounding box from extreme landmarks
        xs = [lm.x for lm in lms]
        ys = [lm.y for lm in lms]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Average visibility as a crude detection confidence proxy
        # In MediaPipe 0.10.x Tasks API, visibility attribute exists but may be None
        avg_vis = np.mean([lm.visibility if (lm.visibility is not None) else 1.0 for lm in lms])

        return FacePresenceData(
            face_detected=True,
            face_count=len(face_result.multi_face_landmarks),
            face_bbox=dict(x=x_min, y=y_min, w=x_max - x_min, h=y_max - y_min),
            detection_confidence=float(np.clip(avg_vis, 0, 1)),
        )

    # ── Gaze estimation ────────────────────────────────────────────────────────

    def _parse_gaze(self, face_result, w: int, h: int) -> GazeData:
        """
        Iris-based gaze estimation using the ratio of iris position within
        the eye bounding box — a robust approach that doesn't need head-pose
        estimation for interview-quality gaze classification.

        Pitch and yaw are estimated separately using different landmark sets:
          • Yaw  (left/right): iris centre x vs. eye-corner midpoint x
          • Pitch (up/down):   iris centre y vs. eye-corner midpoint y
        """
        if not face_result.multi_face_landmarks:
            return GazeData(confidence=0.0)

        lms = face_result.multi_face_landmarks[0].landmark

        try:
            # ── Left iris ──────────────────────────────────────────────────
            l_iris  = lms[self._IRIS_LEFT_CENTER]
            l_inner = lms[self._EYE_LEFT_INNER]
            l_outer = lms[self._EYE_LEFT_OUTER]

            l_eye_width = abs(l_outer.x - l_inner.x)
            l_eye_midx  = (l_inner.x + l_outer.x) / 2
            l_eye_midy  = (l_inner.y + l_outer.y) / 2
            l_ratio_x   = (l_iris.x - l_inner.x) / (l_eye_width + 1e-6)  # 0=leftmost, 1=rightmost
            l_ratio_y   = (l_iris.y - l_eye_midy) / (l_eye_width * 0.5 + 1e-6)

            # ── Right iris ─────────────────────────────────────────────────
            r_iris  = lms[self._IRIS_RIGHT_CENTER]
            r_inner = lms[self._EYE_RIGHT_INNER]
            r_outer = lms[self._EYE_RIGHT_OUTER]

            r_eye_width = abs(r_outer.x - r_inner.x)
            r_eye_midx  = (r_inner.x + r_outer.x) / 2
            r_eye_midy  = (r_inner.y + r_outer.y) / 2
            # FIX: use inner corner (nose side) as baseline for BOTH eyes,
            # matching the left eye formula. The old code used r_outer as
            # baseline which injected a permanent +25° yaw bias.
            r_ratio_x   = (r_iris.x - r_inner.x) / (r_eye_width + 1e-6)
            r_ratio_y   = (r_iris.y - r_eye_midy) / (r_eye_width * 0.5 + 1e-6)

            # Average both eyes; subtract 0.5 from both to centre around 0
            avg_ratio_x = ((l_ratio_x - 0.5) + (r_ratio_x - 0.5)) / 2
            avg_ratio_y = (l_ratio_y + r_ratio_y) / 2

            # Convert ratio to degrees (empirically calibrated: ratio 0.4 → ~20°)
            yaw_deg   = float(avg_ratio_x * 50.0)
            pitch_deg = float(-avg_ratio_y * 40.0)   # Invert: positive = looking up

            is_on_camera = (
                abs(yaw_deg)   < self.GAZE_OFF_CAMERA_YAW_DEG and
                abs(pitch_deg) < self.GAZE_OFF_CAMERA_PITCH_DEG
            )

            # Visibility from iris landmarks as confidence proxy
            # In MediaPipe 0.10.x Tasks API, visibility may be None
            l_vis = l_iris.visibility if (l_iris.visibility is not None) else 1.0
            r_vis = r_iris.visibility if (r_iris.visibility is not None) else 1.0
            confidence = float(np.clip((l_vis + r_vis) / 2, 0, 1))

            return GazeData(
                pitch=round(pitch_deg, 2),
                yaw=round(yaw_deg, 2),
                is_looking_at_camera=is_on_camera,
                confidence=round(confidence, 3),
            )

        except (IndexError, ZeroDivisionError) as exc:
            logger.debug("Gaze estimation failed: %s", exc)
            return GazeData(confidence=0.0)

    # ── Posture analysis ───────────────────────────────────────────────────────

    def _parse_posture(self, pose_result, w: int, h: int) -> PostureData:
        """
        Shoulder alignment and slouch score derived from Pose landmarks.

        Shoulder alignment: angle of the shoulder line from horizontal.
        Slouch score:       how far the shoulder midpoint has dropped relative
                            to the ear midpoint — normalised to body height proxy.
        Head tilt:          angle of the ear-to-ear line from horizontal.
        """
        if not pose_result.pose_landmarks:
            return PostureData()

        lms = pose_result.pose_landmarks.landmark

        def lm(idx) -> tuple[float, float, float]:
            p = lms[idx]
            return p.x, p.y, (p.visibility if (p.visibility is not None) else 1.0)

        ls_x, ls_y, ls_v = lm(self._SHOULDER_LEFT)
        rs_x, rs_y, rs_v = lm(self._SHOULDER_RIGHT)
        le_x, le_y, le_v = lm(self._EAR_LEFT)
        re_x, re_y, re_v = lm(self._EAR_RIGHT)

        # Shoulder alignment (degrees from horizontal; 0 = perfect)
        shoulder_dx = rs_x - ls_x
        shoulder_dy = rs_y - ls_y
        shoulder_angle = float(np.degrees(np.arctan2(shoulder_dy, shoulder_dx)))

        # Head tilt (ear line angle)
        ear_dx = re_x - le_x
        ear_dy = re_y - le_y
        head_tilt = float(np.degrees(np.arctan2(ear_dy, ear_dx)))

        # Slouch: measure how far shoulders are above ears (in normalised coords).
        # When upright, shoulders are well BELOW ears in image space (higher y value).
        # Slouching pulls shoulders up toward ears, reducing the y gap.
        shoulder_mid_y = (ls_y + rs_y) / 2
        ear_mid_y      = (le_y + re_y) / 2
        # Positive = shoulders below ears (good); smaller = more slouched
        vertical_gap   = shoulder_mid_y - ear_mid_y
        # Normalise: typical gap when upright ≈ 0.18 (18% of frame height)
        slouch_score   = float(np.clip(1.0 - (vertical_gap / 0.18), 0.0, 1.0))

        is_upright = slouch_score < 0.45 and abs(shoulder_angle) < 10.0

        return PostureData(
            shoulder_alignment = round(shoulder_angle, 2),
            head_tilt          = round(head_tilt, 2),
            slouch_score       = round(slouch_score, 3),
            is_upright         = is_upright,
        )

    # ── Thumbnail helper ───────────────────────────────────────────────────────

    def _encode_thumbnail(self, frame_bgr: np.ndarray) -> str:
        """Encode a small JPEG thumbnail as base64 for WebSocket payloads."""
        thumb = cv2.resize(frame_bgr, self.thumbnail_size, interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return base64.b64encode(buf).decode('utf-8')


# ──────────────────────────────────────────────────────────────────────────────
# Async camera capture generator
# ──────────────────────────────────────────────────────────────────────────────

class CameraStream:
    """
    Async generator that wraps OpenCV VideoCapture and runs CVAnalyser
    frame-by-frame. Designed to be consumed by a FastAPI WebSocket endpoint.

    Usage:
        stream = CameraStream(camera_index=0, target_fps=15)
        async for cv_frame in stream.frames():
            await websocket.send_json(cv_frame.to_dict())
    """

    def __init__(
        self,
        camera_index: int    = 0,
        target_fps: int      = 15,
        frame_width: int     = 640,
        frame_height: int    = 480,
        emit_thumbnails: bool = True,
        analyser_kwargs: dict = None,
    ):
        self.camera_index    = camera_index
        self.target_fps      = target_fps
        self.frame_width     = frame_width
        self.frame_height    = frame_height
        self.emit_thumbnails = emit_thumbnails
        self._analyser_kw    = analyser_kwargs or {}
        self._cap: Optional[cv2.VideoCapture] = None
        self._analyser: Optional[CVAnalyser]  = None
        self._running = False

    async def start(self):
        """Initialise hardware capture and CV analyser."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.camera_index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS,          self.target_fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)  # Minimise latency

        self._analyser = CVAnalyser(
            emit_thumbnails=self.emit_thumbnails,
            **self._analyser_kw,
        )
        self._running = True
        logger.info("CameraStream started (index=%d, %dx%d @ %dfps)",
                    self.camera_index, self.frame_width, self.frame_height, self.target_fps)

    async def stop(self):
        """Release camera and close MediaPipe."""
        self._running = False
        if self._cap:
            self._cap.release()
        if self._analyser:
            self._analyser.close()
        logger.info("CameraStream stopped")

    async def frames(self) -> AsyncGenerator[CVFrame, None]:
        """
        Async generator that yields CVFrame objects at ~target_fps.

        Heavy lifting (MediaPipe inference) is offloaded to a thread pool
        via asyncio.to_thread so the event loop stays unblocked.
        """
        if not self._running:
            await self.start()

        frame_interval = 1.0 / self.target_fps

        try:
            while self._running:
                loop_start = asyncio.get_event_loop().time()

                # Read frame (blocking I/O — run in thread)
                ret, frame = await asyncio.to_thread(self._cap.read)

                if not ret or frame is None:
                    logger.warning("Frame read failed — retrying")
                    await asyncio.sleep(0.1)
                    continue

                # CV analysis (CPU-bound — run in thread)
                cv_frame = await asyncio.to_thread(self._analyser.analyse_frame, frame)

                yield cv_frame

                # Pace output to target_fps
                elapsed = asyncio.get_event_loop().time() - loop_start
                sleep_time = max(0.0, frame_interval - elapsed)
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)

        except asyncio.CancelledError:
            logger.info("CameraStream generator cancelled")
        finally:
            await self.stop()


# ──────────────────────────────────────────────────────────────────────────────
# Rolling metrics aggregator (per-session summaries)
# ──────────────────────────────────────────────────────────────────────────────

class CVMetricsAggregator:
    """
    Maintains rolling statistics over a sliding window of CVFrames.
    Used to produce summary scores for the session dashboard and Claude prompts.

    Thread-safe for single-writer (one async producer) + single-reader (one scorer).
    """

    def __init__(self, window_size: int = 150):  # ~10s at 15fps
        self.window_size = window_size
        self._frames: list[CVFrame] = []

    def push(self, frame: CVFrame):
        self._frames.append(frame)
        if len(self._frames) > self.window_size:
            self._frames.pop(0)

    def summary(self) -> dict:
        if not self._frames:
            return {}

        # Face presence rate
        face_presence_rate = sum(
            1 for f in self._frames if f.face.face_detected
        ) / len(self._frames)

        # Gaze on-camera rate (only where face detected)
        face_frames = [f for f in self._frames if f.face.face_detected]
        gaze_on_camera_rate = (
            sum(1 for f in face_frames if f.gaze.is_looking_at_camera) / len(face_frames)
            if face_frames else 0.0
        )

        # Average gaze angles
        avg_pitch = float(np.mean([f.gaze.pitch for f in face_frames])) if face_frames else 0.0
        avg_yaw   = float(np.mean([f.gaze.yaw   for f in face_frames])) if face_frames else 0.0

        # Posture
        posture_frames = [f for f in self._frames if f.posture.is_upright is not None]
        upright_rate   = (
            sum(1 for f in posture_frames if f.posture.is_upright) / len(posture_frames)
            if posture_frames else 0.0
        )
        avg_slouch = float(np.mean([f.posture.slouch_score for f in posture_frames])) if posture_frames else 0.0

        # Processing performance
        avg_proc_ms = float(np.mean([f.processing_ms for f in self._frames]))

        return {
            "window_frames":        len(self._frames),
            "face_presence_rate":   round(face_presence_rate, 3),
            "gaze_on_camera_rate":  round(gaze_on_camera_rate, 3),
            "avg_gaze_pitch_deg":   round(avg_pitch, 2),
            "avg_gaze_yaw_deg":     round(avg_yaw, 2),
            "posture_upright_rate": round(upright_rate, 3),
            "avg_slouch_score":     round(avg_slouch, 3),
            "avg_processing_ms":    round(avg_proc_ms, 2),
        }