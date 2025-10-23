# gen_background.py
from diffusers import StableDiffusionPipeline
import torch, os
from PIL import Image
from config import DEVICE, BACKGROUND_MODEL, OUT_DIR, BG_PATH

os.makedirs(OUT_DIR, exist_ok=True)
device = DEVICE

print("🔁 Background: loading pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    BACKGROUND_MODEL,
    torch_dtype=torch.float32,
    use_safetensors=True,
)
# memory optimizations
pipe.vae.enable_slicing()
pipe.enable_attention_slicing()
pipe.enable_sequential_cpu_offload()

prompt = "beautiful mystical landscape, fantasy style, cinematic lighting, highly detailed"

print("🎯 Generating background (low-memory, may take a while)...")
out = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5,
    height=512,
    width=512,
)
image = out.images[0]
image.save(BG_PATH)
print("✅ Saved background:", BG_PATH)
