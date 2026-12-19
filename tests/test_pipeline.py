import pickle

import numpy as np

from train import CATEGORICAL_FEATURES, NUMERIC_FEATURES, save_pipeline


def test_preprocessing_and_prediction_count(fitted_pipeline, prediction_features):
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    numeric = preprocessor.named_transformers_["numeric"].transform(
        prediction_features[NUMERIC_FEATURES]
    )
    assert numeric[0, NUMERIC_FEATURES.index("bathrooms")] == 1.0

    categorical = preprocessor.named_transformers_["categorical"]
    encoded = categorical.transform(prediction_features[CATEGORICAL_FEATURES])
    neighbourhood_columns = [
        index
        for index, name in enumerate(categorical.get_feature_names_out())
        if name.startswith("neighbourhood_cleansed_")
    ]
    assert encoded[0, neighbourhood_columns].sum() == 1
    assert encoded[1, neighbourhood_columns].sum() == 0

    predictions = fitted_pipeline.predict(prediction_features)
    assert predictions.shape == (len(prediction_features),)
    assert np.isfinite(predictions).all()


def test_pipeline_predictions_match_after_loading(fitted_pipeline, prediction_features, tmp_path):
    model_path = tmp_path / "artifacts" / "model.pkl"
    save_pipeline(fitted_pipeline, model_path)

    with model_path.open("rb") as file:
        restored = pickle.load(file)

    np.testing.assert_array_equal(
        fitted_pipeline.predict(prediction_features),
        restored.predict(prediction_features),
    )
