# gen_video.py
import os, imageio, traceback
from PIL import Image
from config import DEVICE, SVD_MODEL, CHAR_PATH, CHAR_VIDEO, SVD_NUM_FRAMES, SVD_MOTION_BUCKET, SVD_NOISE_AUG, SVD_FPS, OUT_DIR

os.makedirs(OUT_DIR, exist_ok=True)
device = DEVICE

def fallback_pseudo_motion(in_path, out_path, frames=30, fps=15):
    import cv2, numpy as np
    img = cv2.imread(in_path)
    h,w = img.shape[:2]
    frames_list = []
    for i in range(frames):
        # gentle zoom + slight rotation
        scale = 1.0 + 0.002 * i
        M = cv2.getRotationMatrix2D((w/2,h/2), (i-frames/2)*0.05, scale)
        frame = cv2.warpAffine(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)
        frames_list.append(frame[..., ::-1])  # BGR->RGB
    imageio.mimsave(out_path, frames_list, fps=fps)
    print("✅ Fallback video saved:", out_path)

# Try Stable Video Diffusion (may be heavy)
try:
    print("🔁 Trying Stable Video Diffusion pipeline...")
    from diffusers import StableVideoDiffusionPipeline
    import torch
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        SVD_MODEL,
        torch_dtype=torch.float32,
        variant="fp32" if device=="cpu" else None
    )
    # Use offload if available
    try:
        pipe.enable_sequential_cpu_offload()
    except Exception:
        pass

    # do NOT call pipe.to(device) if offload is enabled (diffusers handles movement)
    init_image = Image.open(CHAR_PATH).convert("RGB").resize((1024,576))
    frames = pipe(
        init_image,
        motion_bucket_id=SVD_MOTION_BUCKET,
        noise_aug_strength=SVD_NOISE_AUG,
        num_frames=SVD_NUM_FRAMES,
        generator=None,
    ).frames[0]
    imageio.mimsave(CHAR_VIDEO, frames, fps=SVD_FPS)
    print("✅ SVD video saved:", CHAR_VIDEO)

except Exception as e:
    print("⚠️ SVD failed or too heavy on this machine:", str(e))
    traceback.print_exc()
    print("➡️ Falling back to pseudo motion (fast, reliable).")
    fallback_pseudo_motion(CHAR_PATH, CHAR_VIDEO, frames=max(SVD_NUM_FRAMES,24), fps=SVD_FPS)
