# video_gen.py
import torch, imageio
from diffusers import StableVideoDiffusionPipeline
from PIL import Image

device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16 if device == "mps" else torch.float32,
    variant="fp16"
).to(device)

init_image = Image.open("thumbnail.png").convert("RGB").resize((1024, 576))
frames = pipe(init_image, motion_bucket_id=127, noise_aug_strength=0.1, num_frames=25).frames[0]
imageio.mimsave("character_motion.mp4", frames, fps=15)
print("✅ Generated: character_motion.mp4")
