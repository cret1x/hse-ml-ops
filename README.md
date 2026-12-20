# HSE MLOps

## ДЗ 1

## Запуск в Docker

В корневом `.env` задайте `S3_ENDPOINT_URL`, `S3_DEFAULT_REGION`, `S3_BUCKET`, `S3_KEY=prepared/listings.csv`, `S3_KEY_ID` и `S3_ACCESS_KEY`.

```bash
docker compose -f docker/compose.yaml up --build
```

`train` сохраняет `model.pkl` в том `model_data`. После завершения обучения запускается API. Swagger доступен по адресу [localhost:8000/docs](http://127.0.0.1:8000/docs).

## Пример запроса

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 52.52,
    "longitude": 13.405,
    "accommodates": 2,
    "neighbourhood_cleansed": "Mitte",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

## Ноутбуки

```bash
python3.15 -m venv .venv
.venv/bin/python -m pip install -r nb/requirements.txt
```

## ДЗ 2

Запустите [03_mlflow.ipynb](nb/03_mlflow.ipynb)

### Тесты

```bash
source .venv/bin/activate
python -m pip install -r tests/requirements.txt
pytest
```

### Streamlit

```bash
source .venv/bin/activate
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

Для сравнения загрузите [базовый CSV](examples/baseline.csv) и [новый CSV](examples/current.csv)
