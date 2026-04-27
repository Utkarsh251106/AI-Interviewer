"""
Test Module 6 — Session Orchestrator (no camera/mic required).
Tests the full session flow with mocked CV and speech data.
Run from backend/ with: python test_orchestrator.py
"""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import asyncio
import json
from session_orchestrator import SessionOrchestrator, SessionConfig


async def test():
    print("=" * 55)
    print("Testing Module 6 — Session Orchestrator")
    print("=" * 55)

    config = SessionConfig(
        candidate_name = "Jane Doe",
        job_role       = "Python Backend Developer",
        num_questions  = 2,
        difficulty     = "medium",
    )

    orchestrator = SessionOrchestrator(config)

    # ── Patch camera and mic to avoid needing hardware ─────────────────────────
    async def mock_cv_loop():
        print("   [CV]     Mock camera running")
        await asyncio.sleep(5)

    async def mock_speech_loop():
        print("   [SPEECH] Mock microphone running")
        await asyncio.sleep(5)

    orchestrator._cv_loop     = mock_cv_loop
    orchestrator._speech_loop = mock_speech_loop

    # ── Start session ──────────────────────────────────────────────────────────
    print("\n1. Starting session...")
    session_id = await orchestrator.start()
    print(f"   Session ID: {session_id}")

    # ── Collect events for 3 seconds ──────────────────────────────────────────
    print("\n2. Collecting session events...")
    events_seen = []

    async def collect_events():
        async for event in orchestrator.events():
            events_seen.append(event["type"])
            print(f"   Event: {event['type']}")
            if event["type"] == "question_ready":
                print(f"   Question: {event['data']['question'][:70]}...")
            if len(events_seen) >= 3:
                break

    await asyncio.wait_for(collect_events(), timeout=10.0)

    # ── Score an answer ────────────────────────────────────────────────────────
    print("\n3. Simulating answer scoring...")

    # Inject mock aggregator data
    orchestrator._cv_agg._frames = []
    orchestrator._emotion_agg._frames = []
    orchestrator._speech_agg._all_transcripts = [
        "I have extensive experience with Python and FastAPI.",
        "I have built several REST APIs and microservices."
    ]

    await orchestrator._score_current_answer()
    print(f"   Answer scores collected: {len(orchestrator._answer_scores)}")
    if orchestrator._answer_scores:
        s = orchestrator._answer_scores[0]
        print(f"   Overall score: {s.get('overall_score')}/100")

    # ── Stop session ───────────────────────────────────────────────────────────
    print("\n4. Stopping session...")
    await orchestrator.stop()
    print(f"   Session {session_id} stopped")

    print("\n" + "=" * 55)
    print("Module 6 test complete!")
    print("=" * 55)


asyncio.run(test())