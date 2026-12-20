from csv import Error, Sniffer
from dataclasses import dataclass
from io import BytesIO
from math import sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


SAMPLE_COLORS = {
    "Базовая выборка": "#2463B5",
    "Новая выборка": "#B74925",
}


@dataclass
class PredictionSample:
    values: np.ndarray
    row_count: int


def read_csv(contents: bytes) -> tuple[pd.DataFrame, str]:
    stream = BytesIO(contents)
    header = stream.readline().decode("utf-8-sig")
    try:
        delimiter = Sniffer().sniff(header, delimiters=",;\t").delimiter
    except Error:
        delimiter = ","
    stream.seek(0)
    decimal = "," if delimiter == ";" else "."
    table = pd.read_csv(
        stream,
        sep=delimiter,
        decimal=decimal,
        encoding="utf-8-sig",
    )
    return table, decimal


def upload_sample(label: str) -> PredictionSample | None:
    uploaded = st.file_uploader(label, type="csv", key=label)
    if uploaded is None:
        return None

    try:
        table, decimal = read_csv(uploaded.getvalue())
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error("Не удалось прочитать CSV")
        return None

    columns = table.columns.to_list()
    field = st.selectbox(
        "Предсказания",
        columns,
        index=columns.index("prediction") if "prediction" in columns else 0,
        key=f"{label}-prediction",
    )
    predictions = table[field]
    if decimal == "," and not pd.api.types.is_numeric_dtype(predictions):
        predictions = predictions.astype("string").str.replace(",", ".", regex=False)
    numbers = pd.to_numeric(predictions, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    values = numbers[np.isfinite(numbers)]
    if len(values) == 0:
        st.warning("В выбранном столбце нет числовых предсказаний.")
        return None

    skipped = len(table) - len(values)
    if skipped:
        st.caption(f"Пропуенных строк — {skipped}")
    return PredictionSample(values, len(table))


def summarize(samples: dict[str, PredictionSample]) -> pd.DataFrame:
    rows = []
    for label, sample in samples.items():
        p05, median, p95 = np.quantile(sample.values, [0.05, 0.5, 0.95])
        rows.append(
            {
                "Выборка": label,
                "Строки CSV": sample.row_count,
                "Число прогнозов": len(sample.values),
                "Среднее": sample.values.mean(),
                "Медиана": median,
                "Ст. отклонение": sample.values.std(),
                "P05": p05,
                "P95": p95,
            }
        )
    return pd.DataFrame(rows).round(2)


def build_charts(samples: dict[str, PredictionSample]) -> tuple[go.Figure, go.Figure]:
    combined = np.concatenate([sample.values for sample in samples.values()])
    bin_count = max(5, min(40, int(sqrt(len(combined)))))
    edges = np.histogram_bin_edges(combined, bins=bin_count)
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2
    histogram = go.Figure()
    cumulative = go.Figure()

    for label, sample in samples.items():
        values = sample.values
        count = len(values)
        color = SAMPLE_COLORS[label]
        frequencies, _ = np.histogram(values, bins=edges)
        histogram.add_bar(
            name=label,
            x=centers,
            y=frequencies / count,
            width=widths,
            marker_color=color,
            opacity=0.6,
        )

        unique, counts = np.unique(values, return_counts=True)
        cumulative.add_scatter(
            name=label,
            x=np.r_[unique[0], unique],
            y=np.r_[0, counts.cumsum() / count],
            mode="lines",
            line={"color": color, "shape": "hv"},
        )

    histogram.update_layout(barmode="overlay")
    for chart in (histogram, cumulative):
        chart.update_layout(
            height=390,
            margin={"l": 8, "r": 8, "t": 8, "b": 8},
            xaxis_title="Предсказание",
            yaxis_title="Доля объектов",
            yaxis_tickformat=".0%",
            legend={"orientation": "h", "y": -0.25},
        )
    return histogram, cumulative


def main() -> None:
    st.set_page_config(page_title="Анализ", layout="wide")
    st.title("Анализ")

    samples = {}
    for label, column in zip(SAMPLE_COLORS, st.columns(2)):
        with column:
            sample = upload_sample(label)
            if sample is not None:
                samples[label] = sample
    if not samples:
        return

    st.subheader("Сводная статистика")
    st.dataframe(summarize(samples), hide_index=True)

    histogram, cumulative = build_charts(samples)
    left, right = st.columns(2)
    with left:
        st.subheader("Гистограмма")
        st.caption("Общие интервалы и доля объектов в каждом интервале.")
        st.plotly_chart(histogram, key="histogram")
    with right:
        st.subheader("Накопленное распределение")
        st.caption("Доля объектов с предсказанием не выше значения на оси X.")
        st.plotly_chart(cumulative, key="cumulative")


if __name__ == "__main__":
    main()
