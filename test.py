"""
Audio device probe + recording test.
Run this before starting the backend to confirm mic is working.

Usage:
    conda activate interview-ai
    python test.py
"""

import sounddevice as sd
import numpy as np

# ── Device probe ───────────────────────────────────────────────────────────────
CANDIDATES     = [1, 9, 13]
RATES_TO_TRY   = [16000, 48000, 44100, 22050]
RECORD_DEVICE  = None
RECORD_SR      = None
DURATION       = 3

print("=" * 60)
print("DEVICE PROBE")
print("=" * 60)

for dev_idx in CANDIDATES:
    info = sd.query_devices(dev_idx)
    print(f"\nDevice [{dev_idx}]: {info['name']}")
    print(f"  Max input channels : {info['max_input_channels']}")
    print(f"  Default sample rate: {info['default_samplerate']}")

    if info['max_input_channels'] < 1:
        print("  → SKIP (no input channels)")
        continue

    for sr in RATES_TO_TRY:
        try:
            sd.check_input_settings(
                device=dev_idx, channels=1, dtype='float32', samplerate=sr
            )
            print(f"  ✓ Supports {sr} Hz")
            if RECORD_DEVICE is None:
                RECORD_DEVICE = dev_idx
                RECORD_SR     = sr
        except Exception as e:
            print(f"  ✗ {sr} Hz — {e}")

print("\n" + "=" * 60)
if RECORD_DEVICE is None:
    print("ERROR: No working device/samplerate combo found!")
    exit(1)

print(f"BEST COMBO → device={RECORD_DEVICE}, samplerate={RECORD_SR}")
print("=" * 60)

# ── Live recording test ────────────────────────────────────────────────────────
print(f"\nRecording {DURATION}s from device [{RECORD_DEVICE}] at {RECORD_SR} Hz")
print(">>> Speak clearly now! <<<\n")

recording = sd.rec(
    int(DURATION * RECORD_SR),
    samplerate = RECORD_SR,
    channels   = 1,
    dtype      = 'float32',
    device     = RECORD_DEVICE,
)
sd.wait()

rms  = float(np.sqrt(np.mean(recording ** 2)))
peak = float(np.max(np.abs(recording)))

print(f"RMS energy : {rms:.5f}")
print(f"Peak level : {peak:.5f}")

print()
if rms > 0.01:
    print("✓ GREAT  — audio captured clearly")
elif rms > 0.005:
    print("~ OK     — audio captured, should work fine")
elif rms > 0.002:
    print("~ WEAK   — barely above VAD threshold, consider boosting mic gain")
elif rms > 0.001:
    print("✗ TOO QUIET — boost mic gain in Windows Sound Settings → Recording → Levels")
else:
    print("✗ SILENT — nothing captured, mic may be muted or wrong device")

# ── VAD threshold finder ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("VAD THRESHOLD FINDER")
print("=" * 60)
thresholds = [0.001, 0.002, 0.003, 0.005, 0.008, 0.01]
for t in thresholds:
    detected = rms > t
    marker   = "← USE THIS" if (rms * 0.5) < t < rms else ""
    print(f"  threshold={t:.3f} → {'DETECTED ✓' if detected else 'MISSED   ✗'}  {marker}")

print(f"\nYour RMS  : {rms:.5f}")
print(f"Set threshold just below RMS × 0.7 = {rms * 0.7:.5f}")
print("\nCopy these into speech_analyzer.py:")
print(f"  PREFERRED_DEVICES  : keep as [1, 9, 13]")
print(f"  vad_threshold      : {max(0.001, round(rms * 0.5, 4))}")