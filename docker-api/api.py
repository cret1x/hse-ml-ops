import os
import pickle
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import nan
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, FiniteFloat


class ListingFeatures(BaseModel):
    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: FiniteFloat
    bathrooms: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_path = Path(os.getenv("MODEL_DIR", ".")) / "model.pkl"
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Прогноз цены размещения", lifespan=lifespan)


@app.post("/predict")
def predict(listing: ListingFeatures, request: Request) -> Prediction:
    row = {
        name: nan if value is None else value
        for name, value in listing.model_dump().items()
    }
    features = pd.DataFrame([row])
    price = request.app.state.pipeline.predict(features)[0]
    return Prediction(prediction=float(price))
