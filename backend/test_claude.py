"""
Test Module 5 — Claude API question generation and scoring.
Run from backend/ with: python test_claude.py
"""

import asyncio
import json
from claude_service import generate_questions, score_answer, generate_session_report


async def test():
    print("=" * 55)
    print("Testing Module 5 — Claude API Service")
    print("=" * 55)

    # ── Test 1: Question generation ───────────────────────────
    print("\n1. Generating interview questions...")
    questions = await generate_questions(
        job_role="Python Backend Developer",
        num_questions=3,
        difficulty="medium"
    )
    print(f"   Generated {len(questions)} questions:")
    for q in questions:
        print(f"   [{q['category']}] {q['question'][:70]}...")

    # ── Test 2: Answer scoring ─────────────────────────────────
    print("\n2. Scoring a sample answer...")
    score = await score_answer(
        question    = questions[0]["question"],
        transcript  = """I have 3 years of experience building REST APIs with
                        FastAPI and Django. I led a project where I reduced
                        API response time by 40% through query optimisation
                        and caching. I enjoy solving complex backend problems
                        and writing clean, testable code.""",
        cv_summary      = {"gaze_on_camera_rate": 0.85, "posture_upright_rate": 0.90, "avg_slouch_score": 0.15},
        emotion_summary = {"dominant_distribution": {"neutral": 0.6, "happy": 0.3, "confident": 0.1}},
        speech_summary  = {"avg_speech_rate_wpm": 135.0, "avg_pause_ratio": 0.12, "engagement_score": 0.6},
        key_points      = questions[0].get("key_points", [])
    )
    print(f"   Overall score:    {score['overall_score']}/100")
    print(f"   Content score:    {score['content_score']}/100")
    print(f"   Confidence score: {score['confidence_score']}/100")
    print(f"   Feedback: {score['feedback'][:100]}...")

    # ── Test 3: Session report ─────────────────────────────────
    print("\n3. Generating session report...")
    report = await generate_session_report(
        job_role       = "Python Backend Developer",
        candidate_name = "John Doe",
        session_summary = {
            "gaze_on_camera_rate":  0.82,
            "posture_upright_rate": 0.88,
            "avg_slouch_score":     0.18,
            "avg_speech_rate_wpm":  132.0,
            "avg_pause_ratio":      0.14,
            "full_transcript":      "Sample transcript of the interview session."
        },
        answer_scores = [score]
    )
    print(f"   Overall score:      {report['overall_score']}/100")
    print(f"   Recommendation:     {report['hire_recommendation']}")
    print(f"   Summary: {report['summary'][:120]}...")

    print("\n" + "=" * 55)
    print("Module 5 tests passed!")
    print("=" * 55)


asyncio.run(test())