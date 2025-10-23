from diffusers import StableDiffusionPipeline
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"

# まず to(device) は指定しないでロード
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32,  # 黒画面対策
    use_safetensors=True,
)

# VAEスライスの警告対応
pipe.vae.enable_slicing()

# Attention slicing 有効
pipe.enable_attention_slicing()

# CPU・GPUの自動切替
pipe.enable_sequential_cpu_offload()

# ★ ここでは pipe.to(device) を呼ばない！ ← これがmeta tensorエラーの原因
# pipe = pipe.to(device) は不要！

prompt = "beautiful mystical landscape, fantasy style, cinematic lighting, detailed, ultra quality"

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.0,
    height=512,
    width=512,
).images[0]

image.save("background.png")
print("✅ 背景画像を background.png に保存しました（meta tensor対応済み）")
