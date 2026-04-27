import asyncio
from database import init_db, engine
from models import Session, CVFrame, EmotionFrame, SpeechFrame, Score
from database import Base

async def test():
    print("Connecting to MySQL...")
    try:
        await init_db()
        print("Connection successful!")
        print("\nTables created:")
        for table in Base.metadata.sorted_tables:
            print(f"  ✓ {table.name}")
    except Exception as e:
        print(f"  ✗ Connection failed: {e}")
    finally:
        await engine.dispose()
        print("\nDone.")

asyncio.run(test())