import torch
from diffusers import StableDiffusionPipeline

from config import MODEL_ID

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading model on {device}...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    safety_checker=None
)

pipe = pipe.to(device)

print("Model loaded successfully.")
