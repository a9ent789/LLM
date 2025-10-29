#Tecumseh McMullin
#MS548

#importing libraries
import os
import tkinter as tk
import random
from tkinter import scrolledtext
from llama_cpp import Llama
import ImageGeneration as ig
import ChatGeneration as cg
from PIL import Image, ImageTk
import threading

# LLM
model_path = "../Models/qwen32.gguf"

# Load model
def load_model():
    if not os.path.isfile(model_path):
        print("Error: No model found at", model_path)
        exit()
    global model
    model = Llama(model_path=model_path, seed=random.randint(1, 2 ** 31))

# start the thread for generating responses
def threaded_response(input_tokens, prompt_input_text):
    loading_label.config(text="JARVIS is thinking...")
    generate_response(model, input_tokens, prompt_input_text, text_area_display)
    loading_label.config(text="")

#this generates the response using the input prompt
def generate_response(model, input_tokens, prompt_input_text, text_widget):
    text_widget.insert(tk.END, '\n\nMr.Stark: ' + prompt_input_text + '\n')
    text_widget.insert(tk.END, '\n\nJARVIS: ')

    count = 0
    response_accumulator = ""
    #Generating responses and outputing the response to the TK box
    for token in model.generate(input_tokens, top_k=40, top_p=0.95, temp=0.7, repeat_penalty=1.1):
        response_text = model.detokenize([token])
        output_response_text = response_text.decode()
        response_accumulator += output_response_text
        text_widget.insert(tk.END, output_response_text)
        text_widget.see(tk.END)
        root.update_idletasks()
        count += 1

        # Stop if model starts generating another user prompt or reaches limits
        if "### Human:" in output_response_text or "##" in output_response_text or count > 1000 or token == model.token_eos():
            break

    # Optional: Trim anything after a second role tag
    trimmed_response = response_accumulator.split("###")[0]
    text_widget.insert(tk.END, "\n")
    text_area_main_user_input.delete('1.0', tk.END)

#this is the function for the send message button that starts the thread
def send_message():
    user_prompt_input_text = text_area_main_user_input.get('1.0', 'end-1c').strip()
    prompt = (
        f"### System: You are JARVIS, a helpful assistant.\n"
        f"### Human: {user_prompt_input_text}\n"
        f"### Assistant:"
    ).encode('utf-8')
    input_tokens = model.tokenize(prompt)
    print("Input Tokens:", input_tokens)
    threading.Thread(target=threaded_response, args=(input_tokens, user_prompt_input_text)).start()

#this starts the thread for generating an image.
def threaded_image():
    loading_label.config(text="Generating image...")
    user_prompt_input_text = text_area_main_user_input.get('1.0', 'end-1c').strip()
    name = ig.generaterealimg(user_prompt_input_text)
    image = Image.open(name)
    photo = ImageTk.PhotoImage(image)
    text_area_display.insert(tk.END, '\n\nMr.Stark: ' + user_prompt_input_text + '\n')
    text_area_display.image_create(tk.END, image=photo)
    text_area_display.images.append(photo)
    text_area_display.see(tk.END)
    text_area_main_user_input.delete('1.0', tk.END)
    loading_label.config(text="")

#this generates the image
def generate_Image():
    user_prompt_input_text = text_area_main_user_input.get('1.0', 'end-1c').strip()
    #gets the name of the image created that was saved from the image generation.
    name = ig.generaterealimg(user_prompt_input_text)
    image = Image.open(name)
    photo = ImageTk.PhotoImage(image)
    text_area_display.insert(tk.END, '\n\nMr.Stark: ' + prompt_input_text + '\n')
    # Insert the image into the ScrolledText widget
    text_area_display.image_create(tk.END, image=photo)
    # Keep a reference to the image to prevent garbage collection
    text_area_display.images.append(photo)
    text_area_display.see(tk.END)
    #clears the input box
    text_area_main_user_input.delete('1.0', tk.END)


# Main GUI
def main():
    load_model()

    #creates tk box
    global root
    root = tk.Tk()
    root.title("ButterFingers")

    #scrollbar for ui
    frame_display = tk.Frame(root)
    scrollbar_frame_display = tk.Scrollbar(frame_display)

    #user input box
    global text_area_main_user_input
    text_area_main_user_input = scrolledtext.ScrolledText(root, wrap=tk.WORD, width=100, height=5, borderwidth=5)

    #the loading text at the top
    global loading_label
    loading_label = tk.Label(root, text="", font=("Courier", 12), fg="white", bg="#202020")
    loading_label.pack()

    #main screen
    global text_area_display
    text_area_display = scrolledtext.ScrolledText(frame_display, width=100, height=25, yscrollcommand=scrollbar_frame_display.set)

    text_area_display.images = []
    #colors
    my_light_yellow = "#FFFF33"
    my_dark_grey = "#202020"

    text_area_display.config(background=my_dark_grey, foreground=my_light_yellow, font=("Courier", 12))
    scrollbar_frame_display.config(command=text_area_display.yview)

    #buttons
    button_send_message = tk.Button(root, text="Send Message", command=send_message)
    button_generate_image = tk.Button(root, text="Generate Image", command=lambda: threading.Thread(target=threaded_image).start())
    #tk layout
    text_area_display.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar_frame_display.pack(side=tk.RIGHT, fill=tk.Y)
    frame_display.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
    button_generate_image.pack()
    button_send_message.pack()
    text_area_main_user_input.pack()
    root.mainloop()

main()