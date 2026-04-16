# ==============================
# SMART NOTIFICATION GUI APP
# ==============================

import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# ==============================
# Load Dataset
# ==============================

data = pd.read_csv("notifications.csv")

# Encode categorical data
le_app = LabelEncoder()
le_time = LabelEncoder()

data['app_type'] = le_app.fit_transform(data['app_type'])
data['time_of_day'] = le_time.fit_transform(data['time_of_day'])

# Features & Target
X = data[['app_type', 'frequency', 'time_of_day', 'user_interaction']]
y = data['label']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# ==============================
# Model Evaluation
# ==============================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# ==============================
# GUI Window
# ==============================

root = tk.Tk()
root.title("Smart Notification Filter")
root.geometry("420x500")
root.configure(bg="#f2f2f2")

# Title
title = tk.Label(root, text="Smart Notification Filter",
                 font=("Arial", 16, "bold"), bg="#f2f2f2")
title.pack(pady=10)

# ==============================
# Inputs
# ==============================

# App Type
tk.Label(root, text="App Type:", bg="#f2f2f2").pack()
app_combo = ttk.Combobox(root, values=list(le_app.classes_))
app_combo.pack(pady=5)

# Frequency
tk.Label(root, text="Notification Frequency:", bg="#f2f2f2").pack()
freq_entry = tk.Entry(root)
freq_entry.pack(pady=5)

# Time of Day
tk.Label(root, text="Time of Day:", bg="#f2f2f2").pack()
time_combo = ttk.Combobox(root, values=list(le_time.classes_))
time_combo.pack(pady=5)

# User Interaction
tk.Label(root, text="User Interaction (1=Clicked, 0=Ignored):", bg="#f2f2f2").pack()
interaction_entry = tk.Entry(root)
interaction_entry.pack(pady=5)

# ==============================
# Prediction Function
# ==============================

def predict():
    try:
        if app_combo.get() == "" or time_combo.get() == "":
            messagebox.showerror("Error", "Select all dropdowns")
            return

        freq = int(freq_entry.get())
        interaction = int(interaction_entry.get())

        if interaction not in [0, 1]:
            messagebox.showerror("Error", "Interaction must be 0 or 1")
            return

        app = le_app.transform([app_combo.get()])[0]
        time = le_time.transform([time_combo.get()])[0]

        input_data = [[app, freq, time, interaction]]

        result = model.predict(input_data)[0]

        if result == 1:
            output_label.config(text="Important Notification ✅", fg="green")
        else:
            output_label.config(text="Ignore Notification ❌", fg="red")

    except ValueError:
        messagebox.showerror("Error", "Enter valid numeric values")

# ==============================
# Confusion Matrix Function
# ==============================

def show_confusion_matrix():
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(len(cm)):
        for j in range(len(cm[0])):
            plt.text(j, i, cm[i][j], ha='center', va='center')

    plt.show()

# ==============================
# Buttons
# ==============================

predict_btn = tk.Button(root, text="Predict", command=predict,
                        bg="#4CAF50", fg="white", font=("Arial", 12))
predict_btn.pack(pady=10)

cm_btn = tk.Button(root, text="Show Confusion Matrix",
                   command=show_confusion_matrix,
                   bg="#2196F3", fg="white")
cm_btn.pack(pady=10)

# ==============================
# Output
# ==============================

output_label = tk.Label(root, text="", font=("Arial", 12, "bold"), bg="#f2f2f2")
output_label.pack(pady=10)

# Metrics Display
metrics_text = f"Accuracy: {accuracy:.2f}\nPrecision: {precision:.2f}\nRecall: {recall:.2f}"
metrics_label = tk.Label(root, text=metrics_text, bg="#f2f2f2", font=("Arial", 10))
metrics_label.pack(pady=10)

# ==============================
# Run App
# ==============================

root.mainloop()