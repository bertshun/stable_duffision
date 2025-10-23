# merge_video.py
from moviepy.editor import VideoFileClip, AudioFileClip, CompositeVideoClip, ImageClip

bg_clip = ImageClip("background.png").set_duration(10).resize((1024, 576))
motion_clip = VideoFileClip("character_motion.mp4").set_duration(10)
audio = AudioFileClip("voice.mp3")

final_clip = CompositeVideoClip([bg_clip, motion_clip.set_position("center")])
final_clip = final_clip.set_audio(audio)
final_clip.write_videofile("final_video.mp4", fps=15)

print("✅ Exported final_video.mp4")
