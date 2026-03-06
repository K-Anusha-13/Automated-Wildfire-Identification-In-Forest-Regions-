import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -------------------------------
# INITIALIZE GUI
# -------------------------------
root = tk.Tk()
root.title("🔥 Automated Wildfire Identification in Forest Regions 🔥")
root.geometry("1100x700")
root.config(bg="#f0f0f0")

# Header
header = tk.Label(
    root,
    text="Automated Wildfire Identification in Forest Regions",
    font=("Arial", 18, "bold"),
    bg="#0046d1",
    fg="white",
    pady=10
)
header.pack(fill="x")

# Frame for buttons
button_frame = tk.Frame(root, bg="#f0f0f0")
button_frame.pack(pady=10)

# Output box
output_box = scrolledtext.ScrolledText(root, width=130, height=35, font=("Consolas", 10))
output_box.pack(padx=10, pady=10)

# -------------------------------
# GLOBAL VARIABLES
# -------------------------------
dataset_path = ""
test_images = []
model = None
CLASS_NAMES = ["No Fire", "Fire"]

# -------------------------------
# LOG FUNCTION
# -------------------------------
def log(msg):
    output_box.insert(tk.END, msg + "\n")
    output_box.see(tk.END)

# -------------------------------
# UPLOAD DATASET
# -------------------------------
def upload_dataset():
    global dataset_path
    dataset_path = filedialog.askdirectory(title="Select Dataset Folder")
    if dataset_path:
        log(f"✅ Dataset Selected: {dataset_path}")
        log("Expected structure:")
        log("   Fire/")
        log("   No Fire/")
    else:
        log("❌ No dataset selected!")

# -------------------------------
# PROCESS & TRAIN MODEL
# -------------------------------
def process_and_train():
    global model
    if not dataset_path:
        messagebox.showerror("Error", "Please select a dataset folder first!")
        return

    log("\n📂 Loading dataset...")

    images = []
    labels = []

    for label, folder in enumerate(CLASS_NAMES):
        folder_path = os.path.join(dataset_path, folder)
        if not os.path.exists(folder_path):
            log(f"⚠️ Folder missing: {folder_path}")
            continue

        for file in os.listdir(folder_path):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(folder_path, file)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (64, 64))
                    images.append(img)
                    labels.append(label)

    if len(images) == 0:
        messagebox.showerror("Error", "No images found in dataset!")
        return

    X = np.array(images) / 255.0
    y = to_categorical(np.array(labels), num_classes=2)

    log(f"✅ Loaded {len(X)} images.")
    log("Splitting into train and test sets...")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    log("📈 Training CNN model... Please wait...")

    # CNN Model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train
    history = model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=0)

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    log(f"✅ Training completed!\nAccuracy: {acc:.2f}")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    log(f"\nClassification Report:\n{report}")

# -------------------------------
# UPLOAD TEST IMAGES
# -------------------------------
def upload_test_images():
    global test_images
    test_images = filedialog.askopenfilenames(title="Select Test Images", filetypes=[("Image Files", "*.jpg *.png *.jpeg")])
    if test_images:
        log(f"\n✅ Selected {len(test_images)} test images:")
        for img in test_images:
            log(f"   - {os.path.basename(img)}")
    else:
        log("❌ No test images selected!")

# -------------------------------
# PREDICT FUNCTION
# -------------------------------
def predict():
    if model is None:
        messagebox.showerror("Error", "Please train the model first!")
        return

    if not test_images:
        messagebox.showerror("Error", "Please upload test images first!")
        return

    log("\n🚀 Predicting images...")

    for img_path in test_images:
        img = cv2.imread(img_path)
        img_resized = cv2.resize(img, (64, 64)) / 255.0
        img_array = np.expand_dims(img_resized, axis=0)
        pred = model.predict(img_array)
        predicted_class = np.argmax(pred)
        label = CLASS_NAMES[predicted_class]
        log(f"{os.path.basename(img_path)} ➤ 🔥 {label}")

    log("✅ Prediction Completed!\n")

# -------------------------------
# BUTTONS
# -------------------------------
tk.Button(button_frame, text="Upload Dataset", command=upload_dataset, width=20, bg="#0046d1", fg="white").grid(row=0, column=0, padx=10, pady=10)
tk.Button(button_frame, text="Process & Train Model", command=process_and_train, width=20, bg="#0046d1", fg="white").grid(row=0, column=1, padx=10, pady=10)
tk.Button(button_frame, text="Upload Test Images", command=upload_test_images, width=20, bg="#0046d1", fg="white").grid(row=0, column=2, padx=10, pady=10)
tk.Button(button_frame, text="Predict", command=predict, width=20, bg="#0046d1", fg="white").grid(row=0, column=3, padx=10, pady=10)

# -------------------------------
# RUN GUI
# -------------------------------
root.mainloop()
