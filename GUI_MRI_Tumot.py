import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
from PIL import Image, ImageTk

# --- متغیرهای سراسری ---
model = None
output_image = None

# --- توابع ---
def load_model():
    global model
    path = filedialog.askopenfilename(filetypes=[("PyTorch Model", "*.pt")])
    if path:
        model = YOLO(path)
        messagebox.showinfo("Model Loaded", f"Model loaded:\n{path}")

def load_image():
    global input_image_path
    input_image_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if input_image_path:
        img = Image.open(input_image_path).resize((300, 300))
        img_tk = ImageTk.PhotoImage(img)
        panel.config(image=img_tk)
        panel.image = img_tk

def predict():
    global model, output_image
    if not model:
        messagebox.showwarning("No Model", "Please load a model first.")
        return
    if not input_image_path:
        messagebox.showwarning("No Image", "Please select an image.")
        return

    results = model.predict(input_image_path, save=True, conf=0.25)
    out_path = results[0].save_dir + "/image0.jpg"

    # نمایش خروجی
    output_image = Image.open(out_path).resize((300, 300))
    img_tk = ImageTk.PhotoImage(output_image)
    panel.config(image=img_tk)
    panel.image = img_tk

# --- UI ---
root = tk.Tk()
root.title("Brain Tumor Detection - YOLO")
root.geometry("400x500")

btn_model = tk.Button(root, text="Load Model (best.pt)", command=load_model)
btn_model.pack(pady=10)

btn_image = tk.Button(root, text="Load Test Image", command=load_image)
btn_image.pack(pady=10)

btn_predict = tk.Button(root, text="Predict", command=predict, bg="green", fg="white")
btn_predict.pack(pady=10)

panel = tk.Label(root)
panel.pack()

root.mainloop()
