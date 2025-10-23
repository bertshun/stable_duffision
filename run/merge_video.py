# merge_video.py
from moviepy.editor import ImageClip, VideoFileClip, AudioFileClip, CompositeVideoClip
from config import BG_PATH, CHAR_VIDEO, VOICE_PATH, FINAL_VIDEO
from pathlib import Path

# Duration: take audio duration or video duration
audio = AudioFileClip(VOICE_PATH)
video = VideoFileClip(CHAR_VIDEO)

# background as image clip, match video duration
bg = ImageClip(BG_PATH).set_duration(video.duration).resize(video.size)
char = video.set_position("center")  # already has background transparency? if not, overlay
# If character video does not have alpha, we can blend with simple mask or use center composition
final = CompositeVideoClip([bg, char])
final = final.set_audio(audio)
final.write_videofile(FINAL_VIDEO, fps=video.fps, audio_codec="aac")
print("✅ Final merged video:", FINAL_VIDEO)
