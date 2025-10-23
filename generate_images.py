import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path
from datetime import datetime

MODEL_BASE = "runwayml/stable-diffusion-v1-5"
OUTPUT_DIR = Path("outputs/images")
PROMPT = "Thumbnail for video, content is education, font is gold, background is company, with numbers"
NUM_IMAGES = 5  # テスト用に少なめ

device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_BASE,
    torch_dtype=torch.float16 if device != "cpu" else torch.float32,
).to(device)

pipe.safety_checker = None
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for i in range(NUM_IMAGES):
    image = pipe(PROMPT, guidance_scale=8.0, num_inference_steps=40).images[0]
    file_path = OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i:03d}.png"
    image.save(file_path)
    print(f"✅ Saved {file_path}")
