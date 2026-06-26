import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

# =====================================================
# 1. LOAD THE DATASET & MODEL IN ONE GO
# =====================================================
try:
    # A. Load your actual data file to instantly rebuild the 73 columns on startup
    # (Make sure "road_accident.csv" perfectly matches your actual dataset filename!)
    df = pd.read_csv("road_accident.csv") 
    X_categories = df[['Light_Conditions', 'Weather_Conditions', 'Road_Surface_Conditions']]
    X_dummies = pd.get_dummies(X_categories)
    feature_names = list(X_dummies.columns)
    print(f"✅ Rebuilt layout matrix smoothly with {len(feature_names)} features!")

    # B. Load your pre-trained model from Colab
    # (Make sure "road_accident_model.pkl" perfectly matches your model filename!)
    model = joblib.load("road_accident_model.pkl")
    print("✅ Machine Learning model loaded successfully!")

except FileNotFoundError as fe:
    print(f"❌ File Missing Error: {fe}. Check your filenames in the folder!")
except Exception as e:
    print(f"❌ Initialization Error: {e}")

# =====================================================
# 2. CREATE THE VISUAL DASHBOARD WINDOW
# =====================================================
root = tk.Tk()
root.title("Road Accident Risk Analyzer")
root.geometry("600x600")
root.configure(bg="#F9FAFB") # Clean white mode background

# Top Title Banner
title = tk.Label(
    root, text="Accident Severity Prediction Dashboard", 
    font=("Arial", 16, "bold"), bg="#1F2937", fg="white", pady=15
)
title.pack(fill="x")

# Container frame to center our grid elements
frame = tk.Frame(root, bg="#F9FAFB")
frame.pack(pady=25)

# Quick helper function to draw text labels
def add_label(row, text):
    tk.Label(
        frame, text=text, font=("Arial", 11, "bold"), bg="#F9FAFB", fg="#374151"
    ).grid(row=row, column=0, padx=15, pady=12, sticky="w")

# --- DRAWING THE 3 USER-FRIENDLY DROPDOWNS ---

# Menu 1: Light Conditions
add_label(0, "Light Conditions:")
light_box = ttk.Combobox(frame, width=32, state="readonly", values=[
    'Daylight', 'Darkness - lights lit', 'Darkness - no lights', 
    'Darkness - lights unlit', 'Darkness - lighting unknown'
])
light_box.current(0)
light_box.grid(row=0, column=1, pady=12)

# Menu 2: Weather Conditions
add_label(1, "Weather Conditions:")
weather_box = ttk.Combobox(frame, width=32, state="readonly", values=[
    'Fine no high winds', 'Raining no high winds', 'Raining + high winds', 
    'Fine + high winds', 'Snowing no high winds', 'Fog or mist', 'Other', 'Snowing + high winds'
])
weather_box.current(0)
weather_box.grid(row=1, column=1, pady=12)

# Menu 3: Road Surface Conditions
add_label(2, "Road Surface Conditions:")
road_box = ttk.Combobox(frame, width=32, state="readonly", values=[
    'Dry', 'Wet or damp', 'Frost or ice', 'Snow', 'Flood over 3cm deep'
])
road_box.current(0)
road_box.grid(row=2, column=1, pady=12)

# A blank text placeholder that will show our final prediction result
result_label = tk.Label(root, text="", font=("Arial", 15, "bold"), bg="#F9FAFB", fg="#2563EB")
result_label.pack(pady=15)

# =====================================================
# 3. THE TRANSLATION ENGINE & PREDICTION LOGIC
# =====================================================
def predict_accident_severity():
    try:
        # Step A: Create a single blank data row completely filled with 73 ZEROS
        input_df = pd.DataFrame(0, index=[0], columns=feature_names)

        # Step B: Grab whatever clean words the user selected on the screen
        user_light = light_box.get()
        user_weather = weather_box.get()
        user_road = road_box.get()

        # Step C: Glue the category name to the user choice to reconstruct the dummy column text
        light_column_name = f"Light_Conditions_{user_light}"
        weather_column_name = f"Weather_Conditions_{user_weather}"
        road_column_name = f"Road_Surface_Conditions_{user_road}"

        # Step D: Flip the switch from 0 to 1 for the 3 selected features!
        if light_column_name in input_df.columns:
            input_df.at[0, light_column_name] = 1
            
        if weather_column_name in input_df.columns:
            input_df.at[0, weather_column_name] = 1
            
        if road_column_name in input_df.columns:
            input_df.at[0, road_column_name] = 1

        # Step E: Force the row columns to perfectly line up with what the model expects
        input_df = input_df.reindex(columns=feature_names, fill_value=0)

        # Step F: Pass the 73 columns to your Random Forest model to get a prediction!
        prediction = model.predict(input_df)

        # Step G: Update the screen text with the model's guess
        result_label.config(text=f"Predicted Accident Severity: {prediction[0]}")

    except Exception as e:
        messagebox.showerror("System Error", f"Something went wrong during prediction:\n{str(e)}")

# =====================================================
# 4. THE ACTION BUTTON
# =====================================================
predict_btn = tk.Button(
    root, text="Run Safety Analysis", font=("Arial", 12, "bold"),
    bg="#2563EB", fg="white", bd=0, padx=25, pady=12, command=predict_accident_severity
)
predict_btn.pack(pady=10)

# Start the application loop
root.mainloop()