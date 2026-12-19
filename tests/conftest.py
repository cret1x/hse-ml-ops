import pandas as pd
import pytest

from train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame(
        {
            "listing_id": ["001", "001", "002", "003", "004", None],
            "latitude": [52.52, 52.52, 52.50, 52.55, 52.53, 52.51],
            "longitude": [13.40, 13.40, 13.42, 13.36, 13.39, 13.41],
            "accommodates": [2, 2, 4, 1, 2, 3],
            "bathrooms": [1.0, None, 2.0, 1.0, 1.0, 1.0],
            "bedrooms": [1, 1, 2, 1, 1, 2],
            "beds": [1, 1, 2, 1, 1, 2],
            "minimum_nights": [2, 2, 3, 1, 2, 2],
            "neighbourhood_cleansed": ["Mitte", "Mitte", "Pankow", "Pankow", "Mitte", "Mitte"],
            "property_type": ["Apartment"] * 6,
            "room_type": ["Entire home/apt"] * 6,
            "price": [80.0, 90.0, 160.0, 60.0, None, 120.0],
        }
    )


@pytest.fixture
def fitted_pipeline(listings):
    training = listings.dropna(subset=["listing_id", "price"])
    model = build_pipeline().set_params(
        regressor__n_estimators=3,
        regressor__min_samples_leaf=1,
        regressor__n_jobs=1,
    )
    return model.fit(training[NUMERIC_FEATURES + CATEGORICAL_FEATURES], training["price"])


@pytest.fixture
def prediction_features(listings):
    features = listings.loc[[1, 2], NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    features.loc[2, "neighbourhood_cleansed"] = "Unknown"
    return features
