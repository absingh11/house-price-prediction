from fastapi import FastAPI
from pydantic import BaseModel

import numpy as np
import joblib

# Create FastAPI object
app = FastAPI()

# Load saved pipeline
pipeline = joblib.load(
    "../models/house_price_pipeline.pkl"
)

# Define input structure
class HouseData(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    age: int
    location_score: int

# Home route
@app.get("/")
def home():
    return {
        "message": "House Price Prediction API"
    }

# Prediction route
@app.post("/predict")
def predict(data: HouseData):

    features = np.array([
        [
            data.area,
            data.bedrooms,
            data.bathrooms,
            data.age,
            data.location_score
        ]
    ])

    prediction = pipeline.predict(features)

    return {
        "predicted_price": float(prediction[0])
    }