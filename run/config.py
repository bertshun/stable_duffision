# config.py
import os

# デバイス設定: MPS を優先
DEVICE = "mps" if __import__("torch").backends.mps.is_available() else "cpu"

# モデル（必要に応じて差し替え）
BACKGROUND_MODEL = "runwayml/stable-diffusion-v1-5"   # 軽量で安定
CHAR_MODEL = "runwayml/stable-diffusion-v1-5"         # ControlNetと組み合わせる
CONTROLNET_ID = "lllyasviel/sd-controlnet-openpose"   # openpose 等
SVD_MODEL = "stabilityai/stable-video-diffusion-img2vid-xt"  # 動画（重い）

# LoRA 重み（ローカルパス） - put your LoRA here
LORA_PATH = "assets/lora_weights/my_char_lora.safetensors"  # 存在しない場合は読み飛ばし

# 出力
OUT_DIR = "/Volumes/ExternalSSD/character_motion_outputs"
BG_PATH = os.path.join(OUT_DIR, "background.png")
CHAR_PATH = os.path.join(OUT_DIR, "character.png")
CHAR_VIDEO = os.path.join(OUT_DIR, "character_motion.mp4")
VOICE_PATH = os.path.join(OUT_DIR, "narration.mp3")
FINAL_VIDEO = os.path.join(OUT_DIR, "final_video.mp4")

# TTS 設定
LANG = "en"

# SVD パラメータ（調整可）
SVD_NUM_FRAMES = 25
SVD_MOTION_BUCKET = 110
SVD_NOISE_AUG = 0.08
SVD_FPS = 15
