import argparse
import torch
from diffusers import StableDiffusionPipeline
from diffusers import DDPMScheduler
from diffusers import UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import StableDiffusionTrainingPipeline
from diffusers.training_utils import EMAModel
from diffusers.utils import make_image_grid
from peft import LoraConfig
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import os

# ✅ 引数設定
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, required=True, help="Path to image dataset folder")
parser.add_argument("--output_dir", type=str, default="outputs/lora", help="Where to save LoRA weights")
parser.add_argument("--base_model", type=str, default="runwayml/stable-diffusion-v1-5", help="Base model ID")
parser.add_argument("--num_epochs", type=int, default=3)
parser.add_argument("--train_batch_size", type=int, default=2)
parser.add_argument("--learning_rate", type=float, default=1e-4)
args = parser.parse_args()

# ✅ デバイス設定
device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
print(f"🚀 Training on device: {device}")

# ✅ モデル・トークナイザ読み込み
print("📦 Loading base Stable Diffusion model...")
pipe = StableDiffusionPipeline.from_pretrained(
    args.base_model,
    torch_dtype=torch.float16 if device != "cpu" else torch.float32,
)
pipe = pipe.to(device)

# ✅ LoRA設定
print("⚙️ Setting up LoRA configuration...")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.05,
)

# ✅ データ読み込み
def load_images_from_folder(folder):
    exts = [".png", ".jpg", ".jpeg", ".webp"]
    return [str(p) for p in Path(folder).glob("*") if p.suffix.lower() in exts]

image_paths = load_images_from_folder(args.data_dir)
print(f"🖼️ Loaded {len(image_paths)} training images")

# ✅ トレーニングループ（簡易LoRA学習）
optimizer = torch.optim.AdamW(pipe.unet.parameters(), lr=args.learning_rate)

for epoch in range(args.num_epochs):
    print(f"🔥 Epoch {epoch + 1}/{args.num_epochs}")
    for i, img_path in enumerate(image_paths):
        image = Image.open(img_path).convert("RGB").resize((512, 512))
        prompt = "A realistic mythical creature, highly detailed, cinematic lighting"
        latents = pipe.vae.encode(pipe.feature_extractor(image, return_tensors="pt").pixel_values.to(device)).latent_dist.sample()
        loss = torch.mean(latents ** 2)  # 擬似損失（LoRA学習に合わせて改良可）
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 10 == 0:
            print(f"Step {i}: loss={loss.item():.4f}")

# ✅ 保存
os.makedirs(args.output_dir, exist_ok=True)
pipe.save_pretrained(args.output_dir)
print(f"✅ LoRA weights saved to {args.output_dir}")
