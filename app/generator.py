from pathlib import Path

from model import pipe
from config import *

output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

print("\n===== AI Image Generation Studio =====\n")

while True:

    prompt = input("Enter Prompt (or 'quit'): ")

    if prompt.lower() == "quit":
        break

    print("\nGenerating image...\n")

    image = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=IMAGE_HEIGHT,
        width=IMAGE_WIDTH,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_INFERENCE_STEPS
    ).images[0]

    filename = output_dir / (
        prompt.replace(" ", "_")[:40] + ".png"
    )

    image.save(filename)

    print(f"\nSaved: {filename}\n")
