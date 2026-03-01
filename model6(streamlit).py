import streamlit as st
import joblib
import json
import numpy as np
from bs4 import BeautifulSoup
import base64
import streamlit.components.v1 as components
from PIL import Image
import os


model = joblib.load('model7.pkl')
target_s = joblib.load('target7.pkl')
features_s = joblib.load('features7.pkl')

st.title("Hydration Level Identifier")

tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "📊 Graphs", "📖 Model Explanation"])

features_s = [
    "Age",
    "Weight (kg)",
    "Daily Water Intake (liters)",
    "Physical Activity Level",
    "Weather"
]

with tab1:
    st.header("Hydration Level ")
    st.write("Enter measurements level")

    user_input = []
    for feature in features_s:
      if feature == "Age":
        value = st.number_input(
            "enter age",
            min_value=0,
            max_value=100,
            step=1,
        )
      elif feature == "Weight (kg)":
        value = st.number_input(
            "enter wieght",
            min_value=20,
            max_value=200,
            step=1,
        )
      elif feature == "Daily Water Intake (liters)":
        value = st.number_input(
            "enter level",
            min_value=0.0,
            max_value=10.0,
            step=0.01,
        )
      elif feature == "Physical Activity Level":
        value = st.number_input(
            "Physical Activity Level (0 = high, 1 = moderate, 2= low)",
            min_value=0,
            max_value=2,
            step=1,
        )
      elif feature == "Weather":
        value = st.number_input(
            "Weather (0 = Hot, 1= cold, 2= normal)",
            min_value=0,
            max_value=1,
            step=1,
        )  
                  
      else:
        value = st.number_input(f"{feature}", step=0.5, format="%.4f")

      user_input.append(value)
    if st.button("Predict"):
      input_array = np.array(user_input).reshape(1, -1)
      pred = model.predict(input_array)[0]
      st.success(f"Predicted level: **{pred}**")

with tab2:
    st.header("Data Analysis (EDA)")

    with open("model7C.html", "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")

    
    for img_tag in soup.find_all("img"):
        src = img_tag.get("src", "")
        if src.startswith("data:image"):
            base64_data = src.split(",")[1]
            image_bytes = base64.b64decode(base64_data)
            st.image(image_bytes, use_container_width=True)  



with tab3:
    st.header("Model Explanation and Summary")
    st.markdown("""
### 📊 Dataset Explanation: Daily Water Intake

This dataset contains information about people and their daily water consumption.  
It is used to understand how factors like age, gender, activity level, and weather
affect how much water a person drinks and their hydration status.

### 🧾 Explanation of the Columns:

- **Age**:  
  The age of the person (in years).

- **Gender**:  
  The gender of the person (Male or Female).

- **Weight (kg)**:  
  The body weight of the person measured in kilograms.

- **Daily Water Intake (liters)**:  
  The amount of water the person drinks in one day, measured in liters.  
  This is an important feature to understand hydration habits.

- **Physical Activity Level**:  
  Shows how active the person is during the day.  
  Possible values include:
  - Low  
  - Moderate  
  - High  

- **Weather**:  
  The weather conditions on that day, such as:
  - Hot  
  - Normal  
  - Cold  

- **Hydration Level**:  
  Indicates the hydration status of the person based on their water intake.  
  Possible values include:
  - Good  
  - Poor  

### 🎯 Purpose of the Dataset:

This dataset can be used to:
- Analyze daily water intake patterns  
- Study the effect of activity level and weather on hydration  
- Build a machine learning model to predict **Hydration Level**

""")
