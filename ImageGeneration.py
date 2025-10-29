#Tecumseh McMullin
#MS548

#importing libraries
from diffusers import StableDiffusionXLPipeline
from datetime import datetime
import torch
from PIL import Image

#generate image function.
def generaterealimg(prompt):
    #gets date and time for file name
    current_time = datetime.now()
    #loads safetensors model using cuda cores from my gpu
    pipe = StableDiffusionXLPipeline.from_single_file(
        "../Models/ponyRealism_V23ULTRA.safetensors",
        torch_dtype=torch.float16,
        safety_checker=None
    ).to("cuda")
    #creates string to use for file name


    formatted_time = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    #prompt = ""
    #generates the image
    image = pipe(prompt).images[0]
    #creates name for image
    name = f"ImgGenerated_{formatted_time}.png"
    #saves image
    image.save(name)
    #returns to be able to be used in other files.
    return name
