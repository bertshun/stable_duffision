# run_all.py
import subprocess, os
from config import OUT_DIR, FINAL_VIDEO

steps = [
    ("Generate background", "python3 gen_background.py"),
    ("Generate character (ControlNet + LoRA)", "python3 gen_character.py"),
    ("Generate character motion (SVD or fallback)", "python3 gen_video.py"),
    ("Generate narration (TTS)", "python3 synth_voice.py"),
    ("Merge into final video", "python3 merge_video.py"),
]

for name, cmd in steps:
    print(f"\n=== {name} ===")
    r = os.system(cmd)
    if r != 0:
        print(f"⚠️ Step failed: {name} (exit {r}). Stopping.")
        break
else:
    print("\n🎉 Pipeline finished. Final video at:", FINAL_VIDEO)
