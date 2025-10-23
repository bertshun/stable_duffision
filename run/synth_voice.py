# synth_voice.py
from gtts import gTTS
from config import VOICE_PATH, LANG
import os

def text_to_speech(text, out_path=VOICE_PATH, lang=LANG):
    tts = gTTS(text=text, lang=lang, slow=False)
    tts.save(out_path)
    print("✅ Saved voice:", out_path)

if __name__ == "__main__":
    sample = "これはAIが解説する知識系コンテンツのサンプルです。ここに台本を入れてください。"
    text_to_speech(sample)
