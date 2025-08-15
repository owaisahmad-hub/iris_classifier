# 🌸 IRIS FLOWER CLASSIFICATION - Full GUI with Real Confusion Matrix

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tkinter as tk 
from tkinter import messagebox
from PIL import Image, ImageTk
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np
import csv
import os
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import ttk
  
# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
X = df.drop('species', axis=1)
y = df['species']

# Train/Test split and model train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
# Train model
model.fit(X_train, y_train)

# 🌙 Dark mode toggle tracker
dark_mode = False

# Real Confusion Matrix
y_pred = model.predict(X_test)
real_cm = confusion_matrix(y_test, y_pred, labels=['setosa', 'versicolor', 'virginica'])
real_accuracy = accuracy_score(y_test, y_pred)
species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

# ============ GUI Setup ============
root = tk.Tk()
root.title("🌼 Iris Flower Predictor")
root.configure(bg="#f0f4f7")
root.resizable(True, True)

root.update_idletasks()
window_width = 1000
window_height = 700
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
x_cordinate = int((screen_width / 2) - (window_width / 2))
y_cordinate = int((screen_height / 2) - (window_height / 2))
root.geometry(f"{window_width}x{window_height}+{x_cordinate}+{y_cordinate}")
root.configure(bg="#2973ab")

main_canvas = tk.Canvas(root, bg="#080808")
main_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

scrollbar = tk.Scrollbar(root, orient="vertical", command=main_canvas.yview)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
main_canvas.configure(yscrollcommand=scrollbar.set)
main_canvas.bind('<Configure>', lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all")))

main_frame = tk.Frame(main_canvas, bg="#053d10")
main_canvas.create_window((0, 0), window=main_frame, anchor="nw")

# --- Input Frame ---
input_frame = tk.Frame(main_frame, bg="#ede484")
input_frame.pack(pady=20)

tk.Label(input_frame, text="🌸 Iris Flower Classification", font=("Helvetica", 16, "bold"),
         bg="#5a262e", fg="#333").grid(row=0, column=0, columnspan=2, pady=(0, 10))

labels = ["Sepal Length (cm):", "Sepal Width (cm):", "Petal Length (cm):", "Petal Width (cm):"]
entries = []
for i, label in enumerate(labels):
    tk.Label(input_frame, text=label, font=("Arial", 11), bg="#ce7a7a").grid(row=i+1, column=0, sticky="e", padx=10, pady=5)
    entry = tk.Entry(input_frame, font=("Arial", 11), width=25)
    entry.grid(row=i+1, column=1, pady=5, padx=10)
    entries.append(entry)

entry_sl, entry_sw, entry_pl, entry_pw = entries

result_label = tk.Label(input_frame, text="", font=("Arial", 12, "bold"),
                        bg="#f0f4f7", fg="#004d00")
result_label.grid(row=6, column=0, columnspan=2, pady=10)

# --- Graph/Image Frame ---
graph_frame = tk.Frame(main_frame, bg="#ffffff", bd=2, relief="sunken")
graph_frame.pack(fill="both", expand=True, padx=20, pady=10)
# --- Progress Bar ---
progress = ttk.Progressbar(main_frame, orient="horizontal", mode="indeterminate", length=250)

# --- CSV Save Function ---
def save_prediction_to_csv(sl, sw, pl, pw, predicted_class):
    filename = "prediction_history.csv"
    file_exists = os.path.isfile(filename)
    with open(filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["SepalLength", "SepalWidth", "PetalLength", "PetalWidth", "PredictedSpecies"])
        writer.writerow([sl, sw, pl, pw, predicted_class])

# --- Reset ---
def reset_fields():
    for entry in entries:
        entry.delete(0, tk.END)
    result_label.config(text="")
    for widget in graph_frame.winfo_children():
        widget.destroy()

# --- Dark Mode Toggle ---
def toggle_theme():
    global dark_mode
    dark_mode = not dark_mode

    # Color settings
    bg_root     = "#1c1c1c" if dark_mode else "#2973ab"
    bg_canvas   = "#121212" if dark_mode else "#080808"
    bg_main     = "#1e1e1e" if dark_mode else "#053d10"
    bg_input    = "#2b2b2b" if dark_mode else "#ede484"
    bg_label    = "#333333" if dark_mode else "#ce7a7a"
    fg_text     = "#FFFFFF" if dark_mode else "#000000"
    bg_entry    = "#3c3c3c" if dark_mode else "#ffffff"
    fg_result   = "#00ff00" if dark_mode else "#004d00"
    bg_result   = "#1e1e1e" if dark_mode else "#f0f4f7"
    bg_graph    = "#202020" if dark_mode else "#ffffff"

    # Apply dark/light theme to main components
    root.configure(bg=bg_root)
    main_canvas.configure(bg=bg_canvas)
    main_frame.configure(bg=bg_main)
    input_frame.configure(bg=bg_input)
    graph_frame.configure(bg=bg_graph)

    for widget in input_frame.winfo_children():
        if isinstance(widget, tk.Label):
            widget.config(bg=bg_label, fg=fg_text)
        elif isinstance(widget, tk.Entry):
            widget.config(bg=bg_entry, fg=fg_text, insertbackground=fg_text)
        elif isinstance(widget, tk.Button):
            widget.config(fg="white")

    result_label.config(bg=bg_result, fg=fg_result)


# --- Predict ---
def predict_species():
    # Clear previous results
    for widget in graph_frame.winfo_children():
        widget.destroy()
    progress.pack(pady=10)
    progress.start(10)
    root.update()

    try:
        # Parse input values
        sl = float(entry_sl.get())
        sw = float(entry_sw.get())
        pl = float(entry_pl.get())
        pw = float(entry_pw.get())

        # Input validation
        if any(val < 0 for val in [sl, sw, pl, pw]) or any(val > 10 for val in [sl, sw, pl, pw]):
            messagebox.showerror("Input Error", "⚠️ Please enter values between 0 and 10 cm.")
            progress.stop()
            progress.pack_forget()
            return

        sample = [[sl, sw, pl, pw]]
        pred = model.predict(sample)[0]
        result_label.config(text=f"🔮 Predicted Species: {pred}")

        save_prediction_to_csv(sl, sw, pl, pw, pred)

        # Show species image
        img_path = f"images/{pred}.jpg"
        try:
            image = Image.open(img_path).resize((220, 220))
            photo = ImageTk.PhotoImage(image)
            img_label = tk.Label(graph_frame, image=photo, bg="#ffffff")
            img_label.image = photo
            img_label.pack(pady=10)
        except FileNotFoundError:
            tk.Label(graph_frame, text="[Image not found]", bg="#ffffff", fg="red").pack(pady=10)
        except Exception as e:
            tk.Label(graph_frame, text=f"[Error loading image: {e}]", bg="#ffffff", fg="red").pack(pady=10)

        # Stop progress bar after image handling
        progress.stop()
        progress.pack_forget()

        # Distribution Plots
        filtered_df = df[df['species'] == pred]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, col in enumerate(X.columns[:2]):
            sns.histplot(filtered_df[col], kde=True, ax=axes[i], color='teal')
            axes[i].set_title(f"{col} distribution")
        fig.tight_layout()
        canvas1 = FigureCanvasTkAgg(fig, master=graph_frame)
        canvas1.draw()
        canvas1.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        plt.close(fig)  # Free memory

        # Real Confusion Matrix
        fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
        sns.heatmap(real_cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=species_map.values(),
                    yticklabels=species_map.values(), ax=ax_cm)
        ax_cm.set_title(f"📌 Real Confusion Matrix\nAccuracy: {real_accuracy * 100:.2f}%")
        fig_cm.tight_layout()
        canvas2 = FigureCanvasTkAgg(fig_cm, master=graph_frame)
        canvas2.draw()
        canvas2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        plt.close(fig_cm)  # Free memory

    except ValueError:
        messagebox.showerror("Input Error", "⚠️ Please enter valid numeric values.")

# --- Buttons ---
tk.Button(input_frame, text="🔮 Predict", command=predict_species, bg="#4CAF50", fg="white",
          font=("Arial", 11, "bold"), padx=10, pady=5, cursor="hand2").grid(row=5, column=0, columnspan=2, pady=(20, 10))

tk.Button(input_frame, text="🔁 Reset", command=reset_fields, bg="#f44336", fg="white",
          font=("Arial", 11, "bold"), padx=10, pady=5, cursor="hand2").grid(row=7, column=0, columnspan=2, pady=(10, 10))

tk.Button(input_frame, text="🌓 Toggle Theme", command=toggle_theme, bg="#3333aa", fg="white",
          font=("Arial", 11, "bold"), padx=10, pady=5, cursor="hand2").grid(row=8, column=0, columnspan=2, pady=(0, 20))

root.mainloop()
