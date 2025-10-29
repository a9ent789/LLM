#Tecumseh McMullin
#MS548

#importing libraries
import torch
from PIL import Image
from diffusers import StableDiffusionXLImg2ImgPipeline, EulerAncestralDiscreteScheduler
from datetime import datetime
import imageio

# Paths to your models
base_model = "../Models/animagine-xl-3.0.safetensors"
lora_folder = "../Models"
lora_filename = "Expressive_H-000001.safetensors"

#function that edits the generated photos.
def anime_it(prompt_in, im_in):
    # Load and resize input image
    input_image = Image.open(im_in).convert("RGB").resize((950, 950))

    # Load SDXL image-to-image pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
        base_model,
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        safety_checker=None
    )

    # Set scheduler and move to GPU
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")

    # Inject anime-style LoRA
    pipe.load_lora_weights(lora_folder, weight_name=lora_filename)

    # Prompt setup
    prompt = prompt_in
    negative_prompt = (
        "lowres, bad anatomy, bad hands, text, error, cropped, worst quality, blurry, bad eyes"
    )

    # Run image-to-image transformation
    frames = []
    for i in range(16):
        edited_image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=input_image,
            strength=0.6,  # Controls stylization intensity
            guidance_scale=12,
            num_inference_steps=50
        ).images[0]
        frames.append(edited_image)
    # Save with timestamp
    formatted_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"AniGenerated_{formatted_time}.gif"
    imageio.mimsave(name, frames, fps=8)
    #edited_image.save(name)
    #returns name so the image can be opened elsewhere
    return name
