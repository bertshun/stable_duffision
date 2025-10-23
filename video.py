# generate_video_from_image.py
import torch
from diffusers import StableDiffusionPipeline
import imageio
import numpy as np
import os

device = "mps" if torch.backends.mps.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1",
    torch_dtype=torch.float16 if device == "mps" else torch.float32
).to(device)

prompt = "メタリックサイボーグ、筋肉質でイケメンで半壊してる、人間からのアクセスで涙を流してる, 4k"

# 静止画生成
image = pipe(prompt, num_inference_steps=30, guidance_scale=8.5).images[0]
image.save("base.png")

# 疑似的な「動き」を作る（ズーム・揺らぎ）
frames = []
img = np.array(image)
for i in range(30):  # 約2秒
    zoom = 1 + i * 0.01
    center = (img.shape[1]//2, img.shape[0]//2)
    M = np.float32([[zoom, 0, -center[0]*(zoom-1)], [0, zoom, -center[1]*(zoom-1)]])
    frame = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    frames.append(frame)

# 動画として保存
os.makedirs("outputs", exist_ok=True)
imageio.mimsave("outputs/mythical_dragon.mp4", frames, fps=15)
print("✅ 動画生成完了: outputs/mythical_dragon.mp4")
