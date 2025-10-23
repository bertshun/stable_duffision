# gen_character.py
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import torch, os
from PIL import Image
from config import DEVICE, CHAR_MODEL, CONTROLNET_ID, OUT_DIR, CHAR_PATH, LORA_PATH

os.makedirs(OUT_DIR, exist_ok=True)
device = DEVICE

print("🔁 Character: loading ControlNet...")
controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=torch.float32)

print("🔁 Loading base pipeline with ControlNet...")
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    CHAR_MODEL,
    controlnet=controlnet,
    torch_dtype=torch.float32,
    use_safetensors=True,
)
pipe.vae.enable_slicing()
pipe.enable_attention_slicing()
pipe.enable_sequential_cpu_offload()

# LoRA があるなら読み込む（diffusers の attn_procs 形式）
if os.path.exists(LORA_PATH):
    try:
        print("🔁 Loading LoRA weights:", LORA_PATH)
        pipe.unet.load_attn_procs(LORA_PATH)
    except Exception as e:
        print("⚠️ Failed to load LoRA:", e, " — continuing without LoRA")

# Control image (pose) — 用意しておくか自作
pose_path = "assets/char_pose.png"
if not os.path.exists(pose_path):
    # 最低限白背景のplaceholderを作る（全身中央の簡易ポーズでも良い）
    Image.new("RGB", (512,512), (128,128,128)).save(pose_path)

pose_img = Image.open(pose_path).convert("RGB").resize((512,512))

prompt = "A knowledgeable, calm mythical scholar character, upper body, subtle smile, clean composition, cinematic lighting"
negative_prompt = "lowres, bad anatomy, deformed"

print("🎯 Generating character...")
out = pipe(
    prompt=prompt,
    image=pose_img,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=8.0,
    height=512,
    width=512,
)
image = out.images[0]
image.save(CHAR_PATH)
print("✅ Saved character:", CHAR_PATH)
