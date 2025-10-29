import cv2
import customtkinter as ctk
from PIL import Image, ImageTk

root = ctk.CTk()
cam = cv2.VideoCapture(0)

cam_view = [None]

def live_camera(camera):
    ret, frame = camera.read()
    if ret:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        temp = Image.fromarray(frame)
        img = ctk.CTkImage(light_image=temp, dark_image=temp, size=(500, 500))
        return img

def test_switch(frame):
    newBtn=ctk.CTkButton(frame, text="here")
    newBtn.pack()

main = ctk.CTkFrame(root, width=1000, height=800)
test = ctk.CTkLabel(main)
bt1 = ctk.CTkButton(root, text="Take Picture", command=lambda: start(cam,test, cam_view))
bt2 = ctk.CTkButton(root, text="Generate", command=lambda: clear_frame(test, cam_view))
bt3 = ctk.CTkButton(root, text="test", command=lambda: test_switch(main))
main.pack()
test.pack()
bt1.pack()
bt2.pack()
bt3.pack()
def clear_frame(frame, view):
    frame.configure(image=None)
    root.after_cancel(view[0])

def start(camera,label, view):
    def update_frame():
        test_img = live_camera(camera)
        if test_img:
            label.configure(image=test_img)
        view[0]=root.after(10, update_frame)  # Schedule next frame
    update_frame()

root.mainloop()