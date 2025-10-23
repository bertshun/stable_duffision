import torch
from diffusers import StableVideoDiffusionPipeline
from PIL import Image
import imageio
import os

# 💻 MPS (Metal) 対応デバイス設定
device = "mps" if torch.backends.mps.is_available() else "cpu"

# ✅ モデルの読み込み
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16 if device == "mps" else torch.float32,
    variant="fp16"
)
pipe = pipe.to(device)

# 🔹 入力画像の指定
input_image_path = "base.png"  # Stable Diffusionなどで作成した画像
init_image = Image.open(input_image_path).convert("RGB").resize((1024, 576))

# 🎥 動画生成
generator = torch.manual_seed(42)
frames = pipe(
    init_image,
    decode_chunk_size=8,
    motion_bucket_id=127,   # 動きの強さ（0〜255）
    noise_aug_strength=0.1, # 動きにノイズを混ぜる程度
    num_frames=25,          # フレーム数（約5秒）
    generator=generator
).frames[0]

# 📁 出力保存
os.makedirs("outputs", exist_ok=True)
output_path = "outputs/generated_video.mp4"
imageio.mimsave(output_path, frames, fps=15)
print(f"✅ 動画生成完了: {output_path}")
