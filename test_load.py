import pandas as pd
import joblib

try:
    # 1. Load your actual data file
    # (Change "your_dataset.csv" to your actual dataset filename, like "road_accident.csv")
    df = pd.read_csv(r"D:\road_accident\traffic_accidents.csv") 
    
    # 2. Select only your 3 main features just like you did in your screenshots
    X_categories = df[['lighting_condition', 'weather_condition', 'roadway_surface_cond']]
    
    # 3. Run get_dummies to instantly expand it to those 73 columns
    X_dummies = pd.get_dummies(X_categories)
    
    # 4. Turn those columns into a list and save them to a file!
    feature_names = list(X_dummies.columns)
    joblib.dump(feature_names, "feature_names.pkl")
    
    print(f"✅ Success! Extracted and saved {len(feature_names)} features into 'feature_names.pkl'!")

except Exception as e:
    print(f"❌ Something went wrong: {e}")