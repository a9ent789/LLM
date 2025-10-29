#Tecumseh McMullin
#MS548

#importing libraries
import customtkinter as ctk
import threading
from PIL import Image
import ImageGeneration as ig
import ChatGeneration as cg
import anime as anime
model_path = "../Models/qwen32.gguf"

#function for the send message button to start the thread
def thread_send():
    message_button.configure(state="disabled")
    output.configure(state="normal")
    prompt = user_input.get('1.0', 'end-1c').strip()
    output.insert(ctk.END, '\n\nMr.Stark: ' + prompt + '\n')
    output.see("end")
    user_input.delete("1.0", "end")

    #starts the generating response function.
    threading.Thread(target=ai_response, args=(prompt,)).start()

#function to start the response
def ai_response(prompt):
    ch_label.configure(text="JARVIS is Thinking")

    #uses function from ChatGeneration file to generate response
    response = cg.gen_response(prompt)
    output.insert(ctk.END, '\n\nJarvis: ' + response + '\n')
    message_button.configure(state="normal")
    output.see("end")
    output.configure(state="disabled")
    ch_label.configure(text="")

#function for the generate image button to start the thread
def thread_gen():
    generate_button.configure(state="disabled")
    output.configure(state="normal")
    prompt = user_input.get('1.0', 'end-1c').strip()
    output.insert(ctk.END, '\n\nMr.Stark: ' + prompt + '\n')
    output.see("end")
    user_input.delete('1.0', ctk.END)
    #Starts the thread for the generating image function.
    threading.Thread(target=img_popup, args=(prompt,)).start()
    output.configure(state="disabled")

#when the image is generated it creates a popup of the image.
def img_popup(prompt):
    #ctk stuff
    im_label.configure(text="JARVIS is Generating")
    name = ig.generaterealimg(prompt)
    popup = ctk.CTkToplevel(Display)
    ctk_image = ctk.CTkImage( light_image=Image.open(name), dark_image=Image.open(name), size=(950, 950))
    image = ctk.CTkLabel(master=popup, image=ctk_image, text="")
    image.pack()
    # Create a popup window
    popup.after(100, lambda: popup.lift())
    generate_button.configure(state="normal")
    im_label.configure(text="")
    #button to animefy the generated picture.
    anime_bt = ctk.CTkButton(popup, command=lambda: threading.Thread(target=an_it, args=(prompt, name, image)).start(), text="Anime It")
    anime_bt.pack(pady=5)

#a function to start the thread of animeing the generated photo.
def an_it(prompt, name, label):
    #uses the generate function from the anime file.
    name = anime.anime_it(prompt, name)
    ctk_image = ctk.CTkImage( light_image=Image.open(name), dark_image=Image.open(name), size=(950, 950))
    label.configure(image=ctk_image)

#ctk appearance stuff.
ctk.set_appearance_mode("System")
Display = ctk.CTk()
Display.title("ButterFingers")
output = ctk.CTkTextbox(Display, state="disabled")
user_input = ctk.CTkTextbox(Display, width=500, height=150, fg_color="white", text_color="black")
loading_frame=ctk.CTkFrame(Display)
ch_label=ctk.CTkLabel(loading_frame, text="")
im_label=ctk.CTkLabel(loading_frame, text="")
button_frame = ctk.CTkFrame(Display)
#button configuration
message_button = ctk.CTkButton(button_frame, command=thread_send, text="Send Message")
generate_button = ctk.CTkButton(button_frame, command=thread_gen, text="Generate Image")
#packing everything so that you can see everything.
loading_frame.pack()
output.pack(fill="both", expand=True)
button_frame.pack(pady=10)
ch_label.pack(side="left", padx=20)
im_label.pack(side="right", padx=20)
message_button.pack(side="left", padx=20)
generate_button.pack(side="right", padx=20)
user_input.pack(pady=10, padx=20)

#loads the chat model during startup
cg.load_model(model_path)
#ctk main loop
Display.mainloop()