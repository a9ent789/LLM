#Tecumseh McMullin
#MS548

#importing libraries
import Generation as gen
from Models import checker as check
import cv2
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
import time
import os
import threading


#camera class for the view for with the camera in it
class Camera:
    #initialization function
    def __init__(self, window):
        #initializing variables
        self.window = window
        self.cam = cv2.VideoCapture(0)
        self.cam_view = [None]
        self.baseModel = ""
        self.LORA = ""

        #all the display stuff
        self.main = ctk.CTkFrame(window, width=1280, height=720)
        self.test = ctk.CTkLabel(self.main, text="")
        self.error_label = ctk.CTkLabel(self.main, text="")
        self.input_frame = ctk.CTkFrame(self.main)
        self.btn_frame = ctk.CTkFrame(self.input_frame)
        self.bt1 = ctk.CTkButton(self.btn_frame, text="Take Picture", command=lambda: self.take_picture(self.cam))
        self.bt2 = ctk.CTkButton(self.btn_frame, text="Generate", command=lambda: self.gen_from_pic(self.cam))
        self.sel_baseModel = ctk.CTkButton(self.btn_frame, text="Select Base Model",command=lambda: self.select_model("baseModel"))
        self.sel_LORAenhance = ctk.CTkButton(self.btn_frame, text="Select Enhancer Model",command=lambda: self.select_model("LORA"))
        self.slider_label = ctk.CTkLabel(self.btn_frame, text="Edit Strength")
        self.slider = ctk.CTkSlider(self.btn_frame, from_=1, to=10)
        self.pos_Prompt = ctk.CTkTextbox(self.input_frame, width=525)
        self.neg_Prompt = ctk.CTkTextbox(self.input_frame, width=525)


        #packing display stuff
        self.main.pack()
        self.error_label.pack()
        self.test.pack()
        self.input_frame.pack()
        self.pos_Prompt.pack(side="left")
        self.btn_frame.pack(side="left")
        self.neg_Prompt.pack(side="left")
        self.slider_label.pack()
        self.slider.pack()
        self.bt1.pack(padx=40,pady=5)
        self.bt2.pack(padx=40,pady=5)
        self.sel_baseModel.pack(padx=40,pady=5)
        self.sel_LORAenhance.pack(padx=40,pady=5)
        threading.Thread(target=lambda: self.live_camera(self.cam, self.test), daemon=True).start()

    #function to show the live camera
    def live_camera(self, camera, label):
        #inside function that updates regularly to show constant images from camera
        def update_frame():
            ret, frame = camera.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                temp = Image.fromarray(frame)
                img = ctk.CTkImage(light_image=temp, dark_image=temp, size=(1280, 720))
                label.configure(image=img)
            self.cam_view[0] = self.window.after(10, update_frame)

        update_frame()

    #function to take picture from the camera
    def take_picture(self, camera):

        #gits current frame and saves it
        ret, frame = camera.read()
        if ret:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = os.path.join(f"Picture_{timestamp}.png")
            cv2.imwrite(filename, frame)
            return filename

    #function to generate ai from picture
    def gen_from_pic(self, camera):
        #checks to see if the models work together
        if not check.compare_model(self.baseModel,self.LORA):
            self.error_label.configure(text="Incompatible Models")
        if self.baseModel=="":
            self.error_label.configure(text="No base model selected")
            return
        if self.LORA=="":
            self.error_label.configure(text="No enhancer model selected")
            return
        image = self.take_picture(camera)
        #runs the edit generation
        self.edit_popup(image,self.baseModel, self.LORA, self.slider.get())
        self.error_label.configure(text="")

    #function for edit generation
    def edit_popup(self,image, b_model, e_model, strength):
        #gets input prompts
        pos = self.pos_Prompt.get('1.0', 'end-1c').strip()
        neg = self.neg_Prompt.get('1.0', 'end-1c').strip()
        #creates image
        name = gen.check_comp_edit(pos, neg, image, b_model, e_model, strength)
        #makes a popup to show the image
        popup = ctk.CTkToplevel(self.main)
        ctk_image = ctk.CTkImage(light_image=Image.open(name), dark_image=Image.open(name), size=(1280, 720))
        image = ctk.CTkLabel(master=popup, image=ctk_image, text="")
        image.pack()
        # Create a popup window
        popup.after(100, lambda: popup.lift())

    #releases the camera so it doesn't stay on
    def stop_camera(self):
        self.cam.release()

    #Allows the users to select the models and saves the file names
    def select_model(self, model):
        filename = filedialog.askopenfilename(filetypes=[("Model Files", "*.safetensors"), ("All files", "*.*")])
        if model == "baseModel":
            self.baseModel=filename
        if model == "LORA":
            self.LORA = filename

#class for the edit, and generation view
class EditGeneration:
    def __init__(self, window):
        # initializing variables
        self.window = window
        self.cam = cv2.VideoCapture(0)
        self.cam_view = [None]
        self.baseModel = ""
        self.LORA = ""
        self.image = ""
        self.main = ctk.CTkFrame(window, width=1280, height=720)

        #all the display stuff
        self.input_frame = ctk.CTkFrame(self.main)
        self.btn_frame = ctk.CTkFrame(self.input_frame)
        self.t1= ctk.CTkLabel(self.btn_frame, text="Select Base Model")
        self.t2 = ctk.CTkLabel(self.btn_frame, text="Select Enhancer Model")
        self.t3 = ctk.CTkLabel(self.btn_frame, text="Select Image")
        self.sel_baseModel = ctk.CTkButton(self.btn_frame, text="Select Base Model", command=lambda: self.select_model("baseModel", self.t1))
        self.sel_LORAenhance = ctk.CTkButton(self.btn_frame, text="Select Enhancer Model", command= lambda: self.select_model("LORA", self.t2))
        self.sel_image = ctk.CTkButton(self.btn_frame, text="Select Image", command= lambda: self.select_img( self.t3))
        self.bt1 = ctk.CTkButton(self.btn_frame, text="Generate", command=lambda: self.gen_thread(self.baseModel))
        self.bt2 = ctk.CTkButton(self.btn_frame, text="Edit", command=lambda: self.edit_thread(self.image, self.baseModel, self.LORA, self.slider.get()))
        self.slider_label = ctk.CTkLabel(self.btn_frame, text="Edit Strength")
        self.slider = ctk.CTkSlider(self.btn_frame, from_=1, to=10)
        self.pos_Prompt=ctk.CTkTextbox(self.input_frame, width=525, height=500)
        self.neg_Prompt=ctk.CTkTextbox(self.input_frame, width=525, height=500)
        self.error_label=ctk.CTkLabel(self.input_frame, text="")
        self.main.pack()
        self.error_label.pack()

        #packing all of the display stuff
        self.input_frame.pack()
        self.pos_Prompt.pack(side="left")
        self.btn_frame.pack(side="left")
        self.neg_Prompt.pack(side="left")
        self.sel_baseModel.pack(padx=40, pady=5)
        self.t1.pack()
        self.sel_LORAenhance.pack(padx=40, pady=5)
        self.t2.pack()
        self.sel_image.pack()
        self.t3.pack()
        self.bt1.pack(padx=40,pady=5)
        self.bt2.pack(padx=40,pady=5)
        self.slider_label.pack()
        self.slider.pack()

    #function for the user to be able to select the image for editing
    def select_img(self, label):
        filename = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg"), ("All files", "*.*")])
        self.image = filename
        label.configure(text=filename)

    #function for the user to be able to select the models for editing and generation
    def select_model(self, model, label):
        filename = filedialog.askopenfilename(filetypes=[("Model Files", "*.safetensors"), ("All files", "*.*")])
        if model == "baseModel":
            self.baseModel=filename
        if model == "LORA":
            self.LORA = filename
        label.configure(text=filename)
    #function for generating image
    def img_popup(self, model):
        #checks to see if a model is selected
        if self.baseModel=="":
            self.error_label.configure(text="No base model selected")
            return
        #gets prompts
        pos = self.pos_Prompt.get('1.0', 'end-1c').strip()
        neg = self.neg_Prompt.get('1.0', 'end-1c').strip()
        #generates image
        name = gen.check_comp_gen(pos, neg, model)
        #makes a popup for the image
        popup = ctk.CTkToplevel(self.main)
        ctk_image = ctk.CTkImage(light_image=Image.open(name), dark_image=Image.open(name), size=(1920, 1080))
        image = ctk.CTkLabel(master=popup, image=ctk_image, text="")
        image.pack()
        # Create a popup window
        popup.after(100, lambda: popup.lift())

    #function for the edit generation
    def edit_popup(self,image, b_model, e_model, strength):
        #checks to see if the models are compatible first
        if not check.compare_model(self.baseModel,self.LORA):
            self.error_label.configure(text="Incompatible Models")
        if self.baseModel=="":
            self.error_label.configure(text="No base model selected")
            return
        if self.LORA=="":
            self.error_label.configure(text="No enhancer model selected")
            return
        if self.image == None:
            self.error_label.configure(text="No Image selected")
            return

        #gets prompts
        pos = self.pos_Prompt.get('1.0', 'end-1c').strip()
        neg = self.neg_Prompt.get('1.0', 'end-1c').strip()
        #edits the image
        name = gen.check_comp_edit(pos, neg, image, b_model, e_model, strength)
        #makes popup for the image
        popup = ctk.CTkToplevel(self.main)
        ctk_image = ctk.CTkImage(light_image=Image.open(name), dark_image=Image.open(name), size=(950, 950))
        image = ctk.CTkLabel(master=popup, image=ctk_image, text="")
        image.pack()
        # Create a popup window
        popup.after(100, lambda: popup.lift())
        self.error_label.configure(text="")

    #function to be able to run the editing under a thread
    def edit_thread(self, image, b_model, e_model, strength):
        thread = threading.Thread(target=self.edit_popup, args=(image, b_model, e_model, strength))
        thread.start()

    #function to be able to run the generation under a thread
    def gen_thread(self, model):
        thread = threading.Thread(target=self.img_popup, args=(model,))
        thread.start()
#class for the initialization of the program to be able to switch the viewports
class ViewSwitcher:
    #initialization function
    def __init__(self, root):
        #initialization
        self.root = root
        self.camera_view = None
        self.edit_view = None
        self.active_view = None

    #shows the camera class
    def show_camera(self):
        #sets active views
        if self.active_view:
            if self.active_view==self.camera_view:
                self.camera_view.stop_camera()
            self.active_view.main.pack_forget()
        self.camera_view = Camera(self.root)
        self.active_view = self.camera_view

    #shows the editgen class
    def show_edit(self):
        #sets active views
        if self.active_view:
            if self.active_view==self.camera_view:
                self.camera_view.stop_camera()
            self.active_view.main.pack_forget()
        self.edit_view = EditGeneration(self.root)
        self.active_view = self.edit_view