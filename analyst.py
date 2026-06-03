"""
analyst.py — pure data analysis layer.

This module owns ALL pandas / numpy computation. It never imports llm.py.
Every public function returns plain Python structures (dict / list) so the
results can be serialized into a text summary for the LLM later.

Conventions
-----------
- Public functions return JSON-serializable dicts.
- All functions accept a pandas.DataFrame as their first argument (already
  loaded by the caller) so this module has no I/O responsibilities.
- Errors are raised as AnalystError so main.py can render a friendly message.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class AnalystError(Exception):
    """Raised when the analyst layer cannot process the input DataFrame."""


# ---------------------------------------------------------------------------
# Loading & validation
# ---------------------------------------------------------------------------

def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with light type inference.

    Args:
        path: Filesystem path to the CSV file.

    Returns:
        The loaded DataFrame. Date-like columns are parsed to datetime
        where possible so downstream time-series analysis works.

    Raises:
        AnalystError: If the file is missing, empty, or not a valid CSV.
    """
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise AnalystError(f"CSV file not found: {path}") from exc
    except pd.errors.EmptyDataError as exc:
        raise AnalystError(f"CSV file is empty: {path}") from exc
    except Exception as exc:  # parser errors, permission errors, etc.
        raise AnalystError(f"Could not read CSV '{path}': {exc}") from exc

    if df.empty:
        raise AnalystError(f"CSV file has no rows: {path}")

    # Best-effort date parsing on object columns whose name hints at a date.
    for col in df.columns:
        if df[col].dtype == "object" and "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Bucket columns into numeric, datetime, and categorical groups.

    Args:
        df: The input DataFrame.

    Returns:
        A dict with keys 'numeric', 'datetime', 'categorical' mapping to
        lists of column names. A column belongs to exactly one bucket.
    """
    numeric: list[str] = []
    datetime_cols: list[str] = []
    categorical: list[str] = []

    for col in df.columns:
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            numeric.append(col)
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            datetime_cols.append(col)
        else:
            categorical.append(col)

    return {"numeric": numeric, "datetime": datetime_cols, "categorical": categorical}


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------

def profile(df: pd.DataFrame) -> dict[str, Any]:
    """Build a comprehensive profile of the DataFrame.

    Returns a dict containing:
      - shape: (rows, columns)
      - missing: {column: missing_count}
      - dtypes: {column: dtype_name}
      - numeric_stats: {column: {mean, median, std, min, max, sum}}
      - categorical_stats: {column: {unique, top, top_freq}}
      - column_types: bucketed column lists (see detect_column_types)

    Args:
        df: The input DataFrame.

    Returns:
        A plain dict suitable for printing and for summarising to an LLM.
    """
    types = detect_column_types(df)
    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    dtypes = {col: str(df[col].dtype) for col in df.columns}

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in types["numeric"]:
        series = df[col].dropna()
        if series.empty:
            continue
        numeric_stats[col] = {
            "mean":   float(series.mean()),
            "median": float(series.median()),
            "std":    float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "min":    float(series.min()),
            "max":    float(series.max()),
            "sum":    float(series.sum()),
        }

    categorical_stats: dict[str, dict[str, Any]] = {}
    for col in types["categorical"]:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue
        top = series.value_counts()
        categorical_stats[col] = {
            "unique":   int(series.nunique()),
            "top":      str(top.index[0]),
            "top_freq": int(top.iloc[0]),
        }

    return {
        "shape":              (int(df.shape[0]), int(df.shape[1])),
        "missing":            missing,
        "dtypes":             dtypes,
        "numeric_stats":      numeric_stats,
        "categorical_stats":  categorical_stats,
        "column_types":       types,
    }


# ---------------------------------------------------------------------------
# Trend detection
# ---------------------------------------------------------------------------

def detect_trends(
    df: pd.DataFrame,
    date_col: str | None = None,
    value_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Detect simple monotonic trends in numeric columns over time.

    Strategy: aggregate by day (sum of the value column per date), then
    fit a least-squares slope. Classify as 'up', 'down', or 'flat' using
    a relative threshold of 1% per period of the series mean.

    Args:
        df: The input DataFrame.
        date_col: Datetime column to sort by. Auto-detected if None.
        value_cols: Numeric columns to analyze. Defaults to all numerics.

    Returns:
        Dict with 'date_col', 'series' (one entry per (column, period)),
        and 'trends' (one entry per column with slope, classification,
        first/last values, pct change, and daily series).

    Raises:
        AnalystError: If no datetime column is found or no numeric values.
    """
    types = detect_column_types(df)
    if date_col is None:
        if not types["datetime"]:
            raise AnalystError(
                "Trend detection needs a datetime column. "
                f"Found numeric={types['numeric']}, "
                f"datetime={types['datetime']}, "
                f"categorical={types['categorical']}."
            )
        date_col = types["datetime"][0]

    if value_cols is None:
        value_cols = types["numeric"]

    work = df[[date_col, *value_cols]].dropna(subset=[date_col]).copy()
    if work.empty:
        raise AnalystError("No rows with a valid date for trend detection.")

    # Daily aggregation: sum across rows on the same day.
    daily = work.groupby(work[date_col].dt.date)[value_cols].sum().sort_index()

    trends: dict[str, dict[str, Any]] = {}
    for col in value_cols:
        series = daily[col].astype(float)
        n = len(series)
        if n < 2:
            trends[col] = {
                "slope_per_day": 0.0,
                "direction":     "flat",
                "pct_change":    0.0,
                "first":         float(series.iloc[0]) if n else 0.0,
                "last":          float(series.iloc[-1]) if n else 0.0,
                "series":        [(str(idx), float(v)) for idx, v in series.items()],
            }
            continue

        x = np.arange(n, dtype=float)
        y = series.to_numpy(dtype=float)
        # Least-squares slope; safe even when n == 2.
        slope, _intercept = np.polyfit(x, y, 1)

        first_val = float(y[0])
        last_val = float(y[-1])
        mean_val = float(np.mean(y))

        # Use first-week-mean vs last-week-mean for pct_change so a single
        # noisy day can't dominate the read. Falls back to a 1-vs-1 ratio
        # when the series is shorter than a week.
        window = min(7, n // 2) if n >= 4 else 1
        first_window = float(np.mean(y[:window]))
        last_window = float(np.mean(y[-window:]))
        pct_change = (
            (last_window - first_window) / first_window * 100.0
            if first_window else 0.0
        )

        # Threshold: 1% of the series mean per period. Anything smaller is noise.
        threshold = abs(mean_val) * 0.01 if mean_val != 0 else 0.0
        if slope > threshold:
            direction = "up"
        elif slope < -threshold:
            direction = "down"
        else:
            direction = "flat"

        trends[col] = {
            "slope_per_day": float(slope),
            "direction":     direction,
            "pct_change":    float(pct_change),
            "first":         first_val,
            "last":          last_val,
            "series":        [(str(idx), float(v)) for idx, v in series.items()],
        }

    return {
        "date_col": date_col,
        "trends":   trends,
    }


# ---------------------------------------------------------------------------
# Anomaly detection (IQR method)
# ---------------------------------------------------------------------------

def detect_anomalies(
    df: pd.DataFrame,
    value_cols: list[str] | None = None,
    k: float = 1.5,
) -> dict[str, Any]:
    """Flag outliers in numeric columns using the IQR rule.

    A value is an outlier when it falls below Q1 - k*IQR or above
    Q3 + k*IQR, where IQR = Q3 - Q1.

    Args:
        df: The input DataFrame.
        value_cols: Numeric columns to scan. Defaults to all numerics.
        k: IQR multiplier. Standard is 1.5; use 3.0 for extreme outliers.

    Returns:
        Dict with 'k', 'anomalies' (per column list of outlier dicts),
        and 'summary' (per column count).
    """
    types = detect_column_types(df)
    if value_cols is None:
        value_cols = types["numeric"]

    anomalies: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, int] = {}

    for col in value_cols:
        series = df[col].dropna().astype(float)
        if series.empty:
            anomalies[col] = []
            summary[col] = 0
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr

        # Keep anomalies in their original row order so output is reproducible.
        outlier_mask = (series < lower) | (series > upper)
        flagged = df.loc[series.index[outlier_mask]].copy()
        flagged = flagged.assign(**{f"{col}_z_vs_iqr": series[outlier_mask] - (q3 + q1) / 2})

        records: list[dict[str, Any]] = []
        for idx, row in flagged.iterrows():
            record: dict[str, Any] = {"row_index": int(idx) if isinstance(idx, (int, np.integer)) else str(idx)}
            for c in df.columns:
                v = row[c]
                if isinstance(v, (np.integer,)):
                    record[c] = int(v)
                elif isinstance(v, (np.floating,)):
                    record[c] = float(v)
                elif pd.api.types.is_datetime64_any_dtype(type(v)) or hasattr(v, "isoformat"):
                    try:
                        record[c] = v.isoformat()
                    except Exception:
                        record[c] = str(v)
                else:
                    record[c] = v
            records.append(record)

        anomalies[col] = records
        summary[col] = len(records)

    return {
        "k":         float(k),
        "anomalies": anomalies,
        "summary":   summary,
    }


# ---------------------------------------------------------------------------
# Time-series summary (used by both --trends and --ask)
# ---------------------------------------------------------------------------

def summarize_for_llm(
    profile_data: dict[str, Any],
    trends_data: dict[str, Any] | None = None,
    anomalies_data: dict[str, Any] | None = None,
) -> str:
    """Render the analyst outputs as a compact text summary for the LLM.

    The LLM is only ever given this precomputed summary — never raw rows.

    Args:
        profile_data: Output of profile().
        trends_data: Optional output of detect_trends().
        anomalies_data: Optional output of detect_anomalies().

    Returns:
        A multi-line, human-readable string ready to embed in a prompt.
    """
    lines: list[str] = []
    rows, cols = profile_data["shape"]
    lines.append(f"Dataset: {rows} rows, {cols} columns")
    lines.append("Column types:")
    for kind, names in profile_data["column_types"].items():
        if names:
            lines.append(f"  {kind}: {', '.join(names)}")

    total_missing = sum(profile_data["missing"].values())
    lines.append(f"Missing values total: {total_missing}")

    if profile_data["numeric_stats"]:
        lines.append("Numeric columns (mean / std / min / max / sum):")
        for col, s in profile_data["numeric_stats"].items():
            lines.append(
                f"  {col}: {s['mean']:.2f} / {s['std']:.2f} / "
                f"{s['min']:.2f} / {s['max']:.2f} / {s['sum']:.2f}"
            )

    if profile_data["categorical_stats"]:
        lines.append("Categorical columns (unique / top / top_freq):")
        for col, s in profile_data["categorical_stats"].items():
            lines.append(f"  {col}: {s['unique']} unique, top='{s['top']}' ({s['top_freq']})")

    if trends_data:
        lines.append(f"Trends (over '{trends_data['date_col']}'):")
        for col, t in trends_data["trends"].items():
            lines.append(
                f"  {col}: {t['direction'].upper()} "
                f"(slope/day={t['slope_per_day']:.2f}, "
                f"first={t['first']:.2f} -> last={t['last']:.2f}, "
                f"pct_change={t['pct_change']:.2f}%)"
            )

    if anomalies_data:
        lines.append(f"Anomalies (IQR k={anomalies_data['k']}):")
        for col, count in anomalies_data["summary"].items():
            lines.append(f"  {col}: {count} outlier(s)")
            for rec in anomalies_data["anomalies"][col][:5]:  # cap detail
                snippet = ", ".join(f"{k}={v}" for k, v in rec.items())
                lines.append(f"    - {snippet}")
            if count > 5:
                lines.append(f"    ... and {count - 5} more")

    return "\n".join(lines)
