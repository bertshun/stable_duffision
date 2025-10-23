import torch
from diffusers import DiffusionPipeline
import imageio
from tqdm import tqdm
import os

# Apple GPU対応
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🧠 Using device: {device}")

# モデルロード（動画生成対応のモデル）
model_id = "cerspense/zeroscope_v2_576w"

print("🚀 Loading video generation model...")
pipe = DiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
)
pipe = pipe.to(device)
pipe.enable_attention_slicing()
pipe.enable_sequential_cpu_offload()


prompt = "Realistically generated mythical creatures"
num_frames = 240  # 生成するフレーム数（約1秒）
fps = 8  # 出力動画のフレームレート

os.makedirs("videos", exist_ok=True)
frames = []

print("🎨 Generating frames...")
for i in tqdm(range(num_frames)):
    frame = pipe(prompt, num_inference_steps=25, guidance_scale=7.5).images[0]
    frame_path = f"videos/frame_{i:03d}.png"
    frame.save(frame_path)
    frames.append(frame_path)

print("🎥 Combining frames into video...")
video_path = "videos/output.mp4"
writer = imageio.get_writer(video_path, fps=fps)

for frame_path in frames:
    img = imageio.imread(frame_path)
    writer.append_data(img)
writer.close()

print(f"✅ Video saved as {video_path}")
