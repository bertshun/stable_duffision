from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
import torch
from PIL import Image

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-openpose", torch_dtype=torch.float16
)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16
).to("mps")

pose = Image.open("pose.png")  # OpenPose形式
prompt = "mythical scholar character, anime style, upper body, calm expression, cinematic light"
image = pipe(prompt, image=pose, guidance_scale=8).images[0]
image.save("character.png")
