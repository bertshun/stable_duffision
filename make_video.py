from moviepy.editor import ImageSequenceClip
from pathlib import Path

# ==============================
# 設定
# ==============================
IMAGE_DIR = Path("outputs/images")
OUTPUT_VIDEO = Path("outputs/video/mythical_creatures.mp4")
FPS = 12  # 秒間フレーム数
DURATION = 30  # 秒（自動的に画像枚数に応じて調整も可能）

# ==============================
# 画像読み込み
# ==============================
images = sorted(IMAGE_DIR.glob("*.png"))
print(f"🖼️ Found {len(images)} images")

if not images:
    raise ValueError("No images found. Please run generate_images.py first.")

# ==============================
# 動画生成
# ==============================
clip = ImageSequenceClip([str(img) for img in images], fps=FPS)
clip = clip.set_duration(DURATION)

OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
clip.write_videofile(str(OUTPUT_VIDEO), codec="libx264", audio=False)

print(f"✅ Video saved to {OUTPUT_VIDEO}")
