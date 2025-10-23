from diffusers import StableDiffusionPipeline
import torch

print("🚀 Loading Stable Diffusion model...")
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
)
# Apple GPU (MPS) を使用
pipe = pipe.to("mps")

prompt = "Ultra-realistic mythical creature, cinematic lighting, detailed anatomy, photorealistic texture, 8k render, fantasy artbook style"
print("🎨 Generating image...")
image = pipe(prompt, num_inference_steps=25, guidance_scale=7.5).images[0]

image.save("output.png")
print("✅ Image saved as output.png")
