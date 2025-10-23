# tts_gen.py
from gtts import gTTS

with open("script.txt") as f:
    text = f.read()

tts = gTTS(text=text, lang="en", slow=False)
tts.save("voice.mp3")
print("✅ Generated: voice.mp3")
