from io import BytesIO
from unittest.mock import Mock

import train


def test_read_and_split_listings(listings, monkeypatch):
    body = BytesIO(listings.to_csv(index=False).encode())
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    client = Mock(return_value=s3)
    monkeypatch.setattr(train.boto3, "client", client)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")

    data = train.read_listings()

    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/listings.csv")
    assert client.call_args.kwargs["endpoint_url"] == "https://s3.example.test"
    assert body.closed
    assert data.loc[0, "listing_id"] == "001"
    assert data.loc[0, "price"] == 80.0

    X_train, X_test, y_train, y_test = train.split_listings(data)

    assert list(X_train.columns) == list(X_test.columns) == (
        train.NUMERIC_FEATURES + train.CATEGORICAL_FEATURES
    )
    assert sorted([*X_train.index, *X_test.index]) == [0, 1, 2, 3]
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    train_groups = set(data.loc[X_train.index, "listing_id"])
    test_groups = set(data.loc[X_test.index, "listing_id"])
    assert train_groups and test_groups and train_groups.isdisjoint(test_groups)
