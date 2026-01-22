import streamlit as st
import torch
import torch.nn as nn
import pickle
import numpy as np

# Define the model architecture
class TitanicModel(nn.Module):
    def __init__(self):
        super(TitanicModel, self).__init__()
        self.fc1 = nn.Linear(3, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

# Load model and scaler
@st.cache_resource
def load_model_and_scaler():
    model = TitanicModel()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    return model, scaler

# Load model and scaler
model, scaler = load_model_and_scaler()

# Streamlit UI
st.title("🚢 Titanic Survival Prediction")
st.markdown("Enter passenger details to predict survival probability")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=0.0, value=25.0, step=0.1)

with col2:
    sex = st.number_input("Sex (0=Male, 1=Female)", min_value=0.0, max_value=1.0, value=0.0, step=1.0)

with col3:
    fare = st.number_input("Fare (£)", min_value=0.0, value=50.0, step=1.0)

if st.button("🔍 Predict Survival", use_container_width=True):
    # Normalize input
    input_data = np.array([[age, sex, fare]])
    input_normalized = scaler.transform(input_data)
    
    # Make prediction
    input_tensor = torch.FloatTensor(input_normalized)
    with torch.no_grad():
        prediction = model(input_tensor).item()
    
    # Display result
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction > 0.5:
            st.success("✅ **SURVIVED**")
            st.write(f"Confidence: {prediction*100:.2f}%")
        else:
            st.error("❌ **NOT SURVIVED**")
            st.write(f"Confidence: {(1-prediction)*100:.2f}%")
    
    with col2:
        st.metric("Survival Probability", f"{prediction:.4f}")
