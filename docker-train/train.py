import os
import pickle
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RANDOM_STATE = 42
NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]


def read_listings() -> pd.DataFrame:
    bucket = os.environ["S3_BUCKET"]
    key = os.environ["S3_KEY"]
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        region_name=os.getenv("S3_DEFAULT_REGION"),
        aws_access_key_id=os.getenv("S3_KEY_ID"),
        aws_secret_access_key=os.getenv("S3_ACCESS_KEY"),
    )
    body = s3.get_object(Bucket=bucket, Key=key)["Body"]
    try:
        return pd.read_csv(body, dtype={"listing_id": "string"})
    finally:
        body.close()


def build_pipeline() -> Pipeline:
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    min_samples_leaf=3,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def save_pipeline(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / path.name
        with temporary_path.open("wb") as file:
            pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)


def split_listings(
    listings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    listings = listings.dropna(subset=["listing_id", "price"])
    features = listings[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = listings["price"]
    groups = listings["listing_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(features, groups=groups))
    return (
        features.iloc[train_idx],
        features.iloc[test_idx],
        target.iloc[train_idx],
        target.iloc[test_idx],
    )


def main() -> None:
    listings = read_listings()
    print(f"Из S3 прочитано {len(listings):,} строк")
    X_train, X_test, y_train, y_test = split_listings(listings)
    print(f"Train: {len(X_train):,} строк. Test: {len(X_test):,} строк")

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"MAE  {mean_absolute_error(y_test, predictions):.3f}")
    print(f"RMSE {sqrt(mean_squared_error(y_test, predictions)):.3f}")
    print(f"R²   {r2_score(y_test, predictions):.3f}")

    model_path = Path(os.getenv("MODEL_DIR", ".")) / "model.pkl"
    save_pipeline(model, model_path)
    print(f"Pipeline сохранён в {model_path}")


if __name__ == "__main__":
    main()
