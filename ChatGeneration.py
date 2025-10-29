#Tecumseh McMullin
#MS548

#importing libraries
import os
from llama_cpp import Llama



# Load model
def load_model(path):
    #checks to see if the file is found
    if not os.path.isfile(path):
        print("Error: No model found at", path)
        exit()
    #creates a global model that can be used throughout other files
    global model
    model = Llama(model_path=path, n_gpu_layers=35)

#this gets the response out of the input
def gen_response(prompt):
    response = model(prompt, max_tokens=100, stop=["\n"])
    return response["choices"][0]["text"].strip()