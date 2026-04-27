"""
Module 5: AI Service
=====================
Uses Google Gemini free API via the new google-genai package.
"""

import os
import json
import logging
from dotenv import load_dotenv

load_dotenv()

logger   = logging.getLogger(__name__)
PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()

# ── Initialise client ──────────────────────────────────────────────────────────
if PROVIDER == "groq":
    from groq import Groq
    _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    GROQ_MODEL = "llama-3.3-70b-versatile"
    logger.info("AI provider: Groq (%s)", GROQ_MODEL)

else:
    from google import genai
    _gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    GEMINI_MODEL   = "gemini-2.0-flash"
    logger.info("AI provider: Google Gemini (%s)", GEMINI_MODEL)


# ── Unified completion helper ──────────────────────────────────────────────────
def _complete(prompt: str, max_tokens: int = 1000) -> str:
    """Calls the right provider and returns raw text."""
    if PROVIDER == "groq":
        response = _groq_client.chat.completions.create(
            model      = GROQ_MODEL,
            messages   = [{"role": "user", "content": prompt}],
            max_tokens = max_tokens,
        )
        return response.choices[0].message.content.strip()

    else:
        response = _gemini_client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = prompt,
        )
        return response.text.strip()


def _parse_json(raw: str) -> dict | list:
    """Strip markdown fences and parse JSON."""
    if raw.startswith("```"):
        parts = raw.split("```")
        raw   = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw.strip())


# ──────────────────────────────────────────────────────────────────────────────
# Question Generation
# ──────────────────────────────────────────────────────────────────────────────

async def generate_questions(
    job_role:           str,
    num_questions:      int       = 5,
    difficulty:         str       = "medium",
    previous_questions: list[str] = None,
) -> list[dict]:
    """Generate interview questions for a given job role."""

    previous = "\n".join(previous_questions) if previous_questions else "None"

    prompt = f"""You are an expert technical interviewer.
Generate {num_questions} interview questions for a {job_role} position.

Difficulty level: {difficulty}
Previously asked questions (do not repeat): {previous}

Return ONLY a valid JSON array with this exact structure, no other text:
[
  {{
    "id": 1,
    "question": "the interview question here",
    "category": "technical|behavioural|situational|motivational",
    "expected_duration_seconds": 60,
    "key_points": ["key point 1", "key point 2", "key point 3"]
  }}
]

Guidelines:
- Mix question categories
- Behavioural questions should use STAR method format
- Technical questions should be specific to {job_role}
- expected_duration_seconds should be between 60 and 180
- key_points are what a strong answer should cover"""

    try:
        raw       = _complete(prompt, max_tokens=1000)
        questions = _parse_json(raw)
        logger.info("Generated %d questions for role: %s", len(questions), job_role)
        return questions

    except json.JSONDecodeError as e:
        logger.error("Failed to parse questions response: %s", e)
        return _fallback_questions(job_role, num_questions)
    except Exception as e:
        logger.error("Question generation failed: %s", e)
        return _fallback_questions(job_role, num_questions)


def _fallback_questions(job_role: str, num: int) -> list[dict]:
    base = [
        {
            "id": 1,
            "question": "Tell me about yourself and your background.",
            "category": "behavioural",
            "expected_duration_seconds": 120,
            "key_points": ["relevant experience", "skills", "career goals"]
        },
        {
            "id": 2,
            "question": f"Why do you want to work as a {job_role}?",
            "category": "motivational",
            "expected_duration_seconds": 90,
            "key_points": ["passion", "alignment with role", "career growth"]
        },
        {
            "id": 3,
            "question": "Describe a challenging situation and how you handled it.",
            "category": "behavioural",
            "expected_duration_seconds": 150,
            "key_points": ["situation", "action taken", "result achieved"]
        },
        {
            "id": 4,
            "question": "Where do you see yourself in 5 years?",
            "category": "motivational",
            "expected_duration_seconds": 90,
            "key_points": ["career vision", "skill development", "commitment"]
        },
        {
            "id": 5,
            "question": "Do you have any questions for us?",
            "category": "general",
            "expected_duration_seconds": 60,
            "key_points": ["curiosity", "preparation", "engagement"]
        },
    ]
    return base[:num]


# ──────────────────────────────────────────────────────────────────────────────
# Answer Scoring
# ──────────────────────────────────────────────────────────────────────────────

async def score_answer(
    question:        str,
    transcript:      str,
    cv_summary:      dict,
    emotion_summary: dict,
    speech_summary:  dict,
    key_points:      list[str] = None,
) -> dict:
    """Score a single answer using transcript + behavioural signals."""

    key_points_str = "\n".join(f"- {p}" for p in key_points) if key_points else "Not specified"
    gaze_pct       = round(cv_summary.get("gaze_on_camera_rate", 0) * 100)
    upright_pct    = round(cv_summary.get("posture_upright_rate", 0) * 100)
    slouch         = cv_summary.get("avg_slouch_score", 0)
    emotion_dist   = emotion_summary.get("dominant_distribution", {"neutral": 1})
    dominant_emo   = max(emotion_dist, key=emotion_dist.get)
    wpm            = speech_summary.get("avg_speech_rate_wpm", 0)
    pause_ratio    = speech_summary.get("avg_pause_ratio", 0)
    engagement     = speech_summary.get("engagement_score", 0)

    prompt = f"""You are an expert interview coach scoring a candidate's answer.

QUESTION ASKED:
{question}

KEY POINTS EXPECTED:
{key_points_str}

CANDIDATE TRANSCRIPT:
{transcript if transcript else "No speech detected"}

BEHAVIOURAL SIGNALS:
- Eye contact: {gaze_pct}% of time looking at camera
- Posture: {upright_pct}% of time sitting upright
- Slouch score: {slouch:.2f} (0=perfect, 1=severe)
- Dominant emotion: {dominant_emo}
- Speech rate: {wpm:.0f} WPM (ideal: 120-160)
- Pause ratio: {pause_ratio:.2f} (0=no pauses, 1=all pauses)
- Engagement score: {engagement:.2f} (-1 to 1)

Score on these dimensions (0-100) and return ONLY valid JSON:
{{
  "content_score":     0,
  "confidence_score":  0,
  "clarity_score":     0,
  "eye_contact_score": 0,
  "posture_score":     0,
  "overall_score":     0,
  "feedback":          "2-3 sentence overall feedback",
  "strengths":         ["strength 1", "strength 2"],
  "improvements":      ["improvement 1", "improvement 2"]
}}"""

    try:
        raw    = _complete(prompt, max_tokens=1000)
        result = _parse_json(raw)
        logger.info("Answer scored — overall: %s", result.get("overall_score"))
        return result

    except json.JSONDecodeError as e:
        logger.error("Failed to parse score response: %s", e)
        return _fallback_score()
    except Exception as e:
        logger.error("Answer scoring failed: %s", e)
        return _fallback_score()


def _fallback_score() -> dict:
    return {
        "content_score":     50.0,
        "confidence_score":  50.0,
        "clarity_score":     50.0,
        "eye_contact_score": 50.0,
        "posture_score":     50.0,
        "overall_score":     50.0,
        "feedback":          "Unable to generate feedback at this time.",
        "strengths":         ["Participated in the interview"],
        "improvements":      ["Please try again for detailed feedback"]
    }


# ──────────────────────────────────────────────────────────────────────────────
# Final Session Report
# ──────────────────────────────────────────────────────────────────────────────

async def generate_session_report(
    job_role:        str,
    candidate_name:  str,
    session_summary: dict,
    answer_scores:   list[dict],
) -> dict:
    """Generate a comprehensive end-of-session report."""

    avg_overall = (
        sum(s.get("overall_score", 0) for s in answer_scores) / len(answer_scores)
        if answer_scores else 0
    )
    avg_content = (
        sum(s.get("content_score", 0) for s in answer_scores) / len(answer_scores)
        if answer_scores else 0
    )
    avg_clarity = (
        sum(s.get("clarity_score", 0) for s in answer_scores) / len(answer_scores)
        if answer_scores else 0
    )

    gaze_pct   = round(session_summary.get("gaze_on_camera_rate", 0) * 100)
    upright_pct = round(session_summary.get("posture_upright_rate", 0) * 100)
    wpm        = session_summary.get("avg_speech_rate_wpm", 0)
    transcript = session_summary.get("full_transcript", "")

    prompt = f"""You are a senior hiring manager writing a final interview report.

CANDIDATE: {candidate_name}
ROLE: {job_role}

SESSION STATISTICS:
- Average answer score:    {avg_overall:.1f}/100
- Content quality:         {avg_content:.1f}/100
- Communication clarity:   {avg_clarity:.1f}/100
- Eye contact maintained:  {gaze_pct}% of session
- Good posture maintained: {upright_pct}% of session
- Average speech rate:     {wpm:.0f} WPM
- Transcript: {transcript[:400]}

INDIVIDUAL SCORES:
{json.dumps(answer_scores, indent=2)}

Write a comprehensive hiring assessment.
Return ONLY valid JSON:
{{
  "overall_score":        0,
  "communication_score":  0,
  "confidence_score":     0,
  "engagement_score":     0,
  "eye_contact_score":    0,
  "posture_score":        0,
  "summary":              "3-4 sentence executive summary",
  "strengths":            "paragraph about strengths",
  "improvements":         "paragraph about improvements",
  "hire_recommendation":  "recommended|consider|not_recommended"
}}"""

    try:
        raw    = _complete(prompt, max_tokens=1500)
        result = _parse_json(raw)
        logger.info(
            "Report generated — overall: %s, recommendation: %s",
            result.get("overall_score"),
            result.get("hire_recommendation")
        )
        return result

    except json.JSONDecodeError as e:
        logger.error("Failed to parse report response: %s", e)
        return _fallback_report()
    except Exception as e:
        logger.error("Report generation failed: %s", e)
        return _fallback_report()


def _fallback_report() -> dict:
    return {
        "overall_score":       50.0,
        "communication_score": 50.0,
        "confidence_score":    50.0,
        "engagement_score":    50.0,
        "eye_contact_score":   50.0,
        "posture_score":       50.0,
        "summary":             "Unable to generate report at this time.",
        "strengths":           "Please try again for detailed feedback.",
        "improvements":        "Please try again for detailed feedback.",
        "hire_recommendation": "consider"
    }