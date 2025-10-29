#Tecumseh McMullin
#MS548

#importing libraries
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline, StableDiffusionPipeline, EulerAncestralDiscreteScheduler, StableDiffusionImg2ImgPipeline
from Models import checker as check
from PIL import Image
import torch
import imageio
from datetime import datetime

#generate image function for SDXL model
def generaterealimgXL(posPrompt, negPrompt, model):
    #gets date and time for file name
    current_time = datetime.now()
    #loads safetensors model using cuda cores from my gpu
    pipe = StableDiffusionXLPipeline.from_single_file(
        model,
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    #creates string to use for file name


    formatted_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    #prompt = ""
    #generates the image
    image = pipe(prompt=posPrompt, negative_prompt=negPrompt).images[0]
    #creates name for image
    name = f"ImgGenerated_{formatted_time}.png"
    #saves image
    image.save(name)
    #returns to be able to be used in other files.
    return name
#edit image function for SDXL model
def anime_itXL(pos_prompt, neg_prompt, im_in, b_model, e_model, strength_i):
    # Load and resize input image
    input_image = Image.open(im_in).convert("RGB").resize((1280, 720))
    strength = float(strength_i)
    strength = strength / 10
    # Loads model
    pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
        b_model,
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        safety_checker=None
    ).to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to("cuda")
    #Injects weights
    pipe.load_lora_weights(e_model)


    # Run image to image transformation
    edited_image = pipe(
        prompt=pos_prompt,
        negative_prompt=neg_prompt,
        image=input_image,
        strength=strength,
        guidance_scale=12,
        num_inference_steps=50
    ).images[0]
    # Save with timestamp
    formatted_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"AniGenerated_{formatted_time}.png"
    edited_image.save(name)
    return name
#generate image function for SD15 model
def generaterealimg15(posPrompt, negPrompt, model):
    # gets date and time for file name
    current_time = datetime.now()
    # loads safetensors model using cuda cores from my gpu
    pipe = StableDiffusionPipeline.from_single_file(
        model,
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    # creates string to use for file name

    formatted_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    # generates the image
    image = pipe(prompt=posPrompt, negative_prompt=negPrompt).images[0]
    # creates name for image
    name = f"ImgGenerated_{formatted_time}.png"
    # saves image
    image.save(name)
    return name

#edit image function for SD15 model
def anime_it15(pos_prompt, neg_prompt, im_in, b_model, e_model, strength_i, device="cuda"):
    # Load and resize input image
    input_image = Image.open(im_in).convert("RGB").resize((1280, 720))
    strength = float(strength_i) / 10.0

    # Load SD15 image-to-image pipeline
    pipe = StableDiffusionImg2ImgPipeline.from_single_file(
        b_model,
        torch_dtype=torch.float16,
        use_safetensors=True,
        variant="fp16",
        safety_checker=None
    ).to("cuda")

    # Set scheduler
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)

    # Inject weights
    pipe.load_lora_weights(e_model)

    # Run image to image transformation
    edited_image = pipe(
        prompt=pos_prompt,
        negative_prompt=neg_prompt,
        image=input_image,
        strength=strength,
        guidance_scale=12,
        num_inference_steps=50
    ).images[0]

    # Save with timestamp
    formatted_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    name = f"AniGenerated_{formatted_time}.png"
    edited_image.save(name)

    return name

#function to check the compatibility for the generations
def check_comp_gen(pos_prompt, neg_prompt, b_model):
    name = ""
    if check.base_model_check(b_model) == "SD15":
        name = generaterealimg15(pos_prompt, neg_prompt, b_model)
    if check.base_model_check(b_model) == "SDXL":
        name = generaterealimgXL(pos_prompt, neg_prompt, b_model)
    return name

#function to check the compatibility for the edits
def check_comp_edit(pos_prompt, neg_prompt, im_in, b_model, e_model, strength_i):
    name = ""
    if check.base_model_check(b_model) == "SD15":
        name = anime_it15(pos_prompt, neg_prompt, im_in, b_model, e_model, strength_i)
    if check.base_model_check(b_model) == "SDXL":
        name = anime_itXL(pos_prompt, neg_prompt, im_in, b_model, e_model, strength_i)
    return name