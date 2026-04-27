# test_speech.py
import sounddevice as sd
import numpy as np
from speech_analyzer import SpeechAnalyser

analyser = SpeechAnalyser(whisper_model="base")

print("Recording 3 seconds — speak now...")
audio = sd.rec(int(16000 * 3), samplerate=16000, channels=1, dtype=np.float32)
sd.wait()

result = analyser.analyse_chunk(audio[:, 0])
print(f"Transcript:  {result.transcript}")
print(f"Pitch:       {result.vocal.pitch_mean_hz:.1f} Hz")
print(f"Speech rate: {result.vocal.speech_rate_wpm:.0f} WPM")
print(f"Pauses:      {result.vocal.pause_count}")
print(f"Processing:  {result.processing_ms}ms")