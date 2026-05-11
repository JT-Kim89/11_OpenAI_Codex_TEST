from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


GRAVITY = 9.80665
DEFAULT_SEA_STATE_DURATION_HOURS = 3.0
DEFAULT_TZ_FROM_TP_FACTOR = 1.0 / 1.285
_NORMAL = NormalDist()


HS_COLUMN_ALIASES = {
    "hs",
    "hm0",
    "hmo",
    "h13",
    "significantwaveheight",
    "sigwaveheight",
    "waveheight",
}
PERIOD_COLUMN_ALIASES = {
    "tp",
    "tz",
    "t02",
    "tm02",
    "tm",
    "peakperiod",
    "tpeak",
    "zerocrossingperiod",
    "period",
    "waveperiod",
}
WEIGHT_COLUMN_ALIASES = {
    "count",
    "counts",
    "n",
    "occurrence",
    "occurence",
    "frequency",
    "freq",
    "probability",
    "prob",
    "percent",
    "percentage",
    "hours",
}


def _canonical_name(value) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _parse_center(value) -> float:
    if pd.isna(value):
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip()
    if not text:
        return math.nan

    numbers = [float(match) for match in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        return math.nan

    range_markers = ["-", "to", "~"]
    if len(numbers) >= 2 and any(marker in text.lower() for marker in range_markers):
        return 0.5 * (numbers[0] + numbers[1])
    return numbers[0]


def _parse_weight(value) -> float:
    if pd.isna(value):
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip().replace(",", "")
    if not text:
        return math.nan
    if text.endswith("%"):
        text = text[:-1]
    try:
        return float(text)
    except ValueError:
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        return float(numbers[0]) if numbers else math.nan


def _find_column(columns, aliases: set[str], explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if explicit in columns else None
    for column in columns:
        if _canonical_name(column) in aliases:
            return column
    return None


def _candidate_matrix_period_columns(columns, hs_column: str) -> list[str]:
    period_columns = []
    for column in columns:
        if column == hs_column:
            continue
        if _canonical_name(column) in {"total", "sum", "all"}:
            continue
        if math.isfinite(_parse_center(column)):
            period_columns.append(column)
    return period_columns


def _normalize_scatter(long_df: pd.DataFrame, period_name: str = "Tp") -> pd.DataFrame:
    cleaned = long_df[["Hs", period_name, "weight"]].copy()
    cleaned = cleaned.rename(columns={period_name: "Tp"})
    cleaned["Hs"] = cleaned["Hs"].map(_parse_center)
    cleaned["Tp"] = cleaned["Tp"].map(_parse_center)
    cleaned["weight"] = cleaned["weight"].map(_parse_weight)
    cleaned = cleaned.dropna(subset=["Hs", "Tp", "weight"])
    cleaned = cleaned[(cleaned["Hs"] > 0) & (cleaned["Tp"] > 0) & (cleaned["weight"] > 0)]

    if cleaned.empty:
        raise ValueError("Wave scatter diagram does not contain positive Hs/Tp occurrence cells.")

    cleaned = cleaned.groupby(["Hs", "Tp"], as_index=False)["weight"].sum()
    total_weight = cleaned["weight"].sum()
    if total_weight <= 0:
        raise ValueError("Wave scatter occurrence total must be positive.")

    cleaned["probability"] = cleaned["weight"] / total_weight
    return cleaned.sort_values(["Hs", "Tp"]).reset_index(drop=True)


def parse_wave_scatter(
    df: pd.DataFrame,
    hs_column: str | None = None,
    period_column: str | None = None,
    value_column: str | None = None,
) -> pd.DataFrame:
    """Parse a wave scatter diagram into Hs, Tp, weight, probability rows.

    Supported inputs:
    - long form: columns such as Hs, Tp, count/probability/frequency
    - matrix form: first column is Hs bins/centers, remaining numeric headers are Tp bins/centers
    """

    raw = df.copy()
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        raise ValueError("Wave scatter diagram is empty.")

    hs_col = _find_column(raw.columns, HS_COLUMN_ALIASES, hs_column)
    period_col = _find_column(raw.columns, PERIOD_COLUMN_ALIASES, period_column)
    weight_col = _find_column(raw.columns, WEIGHT_COLUMN_ALIASES, value_column)

    if hs_col and period_col:
        if not weight_col:
            remaining = [column for column in raw.columns if column not in {hs_col, period_col}]
            numeric_scores = {
                column: raw[column].map(_parse_weight).notna().sum()
                for column in remaining
            }
            if numeric_scores:
                weight_col = max(numeric_scores, key=numeric_scores.get)
        if weight_col:
            long_df = raw.rename(
                columns={hs_col: "Hs", period_col: "Tp", weight_col: "weight"}
            )
            return _normalize_scatter(long_df)

    if not hs_col:
        hs_col = raw.columns[0]
    period_columns = _candidate_matrix_period_columns(raw.columns, hs_col)
    if not period_columns:
        raise ValueError(
            "Could not detect a wave scatter format. Use long columns Hs/Tp/count or "
            "a matrix whose period headers are numeric."
        )

    matrix = raw[[hs_col] + period_columns].copy()
    long_df = matrix.melt(id_vars=[hs_col], var_name="Tp", value_name="weight")
    long_df = long_df.rename(columns={hs_col: "Hs"})
    return _normalize_scatter(long_df)


def read_wave_scatter(path_or_buffer, sheet_name=0) -> pd.DataFrame:
    name = str(getattr(path_or_buffer, "name", path_or_buffer)).lower()
    if name.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path_or_buffer, sheet_name=sheet_name)
    else:
        raw = pd.read_csv(path_or_buffer)
    return parse_wave_scatter(raw)


def scatter_probability_matrix(scatter: pd.DataFrame) -> pd.DataFrame:
    matrix = scatter.pivot_table(
        index="Hs",
        columns="Tp",
        values="probability",
        aggfunc="sum",
        fill_value=0.0,
    )
    return matrix.sort_index().sort_index(axis=1)


def normal_cdf(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.array([_NORMAL.cdf(float(value)) for value in arr.ravel()]).reshape(arr.shape)


def normal_ppf(probability: float) -> float:
    clipped = min(max(float(probability), 1e-15), 1.0 - 1e-15)
    return _NORMAL.inv_cdf(clipped)


def sea_states_per_year(duration_hours: float = DEFAULT_SEA_STATE_DURATION_HOURS) -> float:
    if duration_hours <= 0:
        raise ValueError("Sea-state duration must be positive.")
    return 365.25 * 24.0 / duration_hours


def target_exceedance_probability(
    return_period_years: float,
    duration_hours: float = DEFAULT_SEA_STATE_DURATION_HOURS,
) -> float:
    if return_period_years <= 0:
        raise ValueError("Return period must be positive.")
    return 1.0 / (return_period_years * sea_states_per_year(duration_hours))


def reliability_index(
    return_period_years: float,
    duration_hours: float = DEFAULT_SEA_STATE_DURATION_HOURS,
) -> float:
    exceedance_probability = target_exceedance_probability(return_period_years, duration_hours)
    return normal_ppf(1.0 - exceedance_probability)


def _weighted_quantile(values: np.ndarray, probabilities: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    order = np.argsort(values)
    values = values[order]
    probabilities = probabilities[order]
    probabilities = probabilities / probabilities.sum()
    cdf = np.cumsum(probabilities)
    x_points = np.concatenate(([0.0], cdf))
    y_points = np.concatenate(([values[0]], values))
    return float(np.interp(min(max(q, 0.0), 1.0), x_points, y_points))


@dataclass
class EmpiricalIformModel:
    scatter: pd.DataFrame
    hs_values: np.ndarray
    hs_probabilities: np.ndarray
    period_by_hs: dict[float, tuple[np.ndarray, np.ndarray]]

    @classmethod
    def from_scatter(cls, scatter: pd.DataFrame) -> "EmpiricalIformModel":
        required = {"Hs", "Tp", "probability"}
        missing = required.difference(scatter.columns)
        if missing:
            raise ValueError(f"Parsed scatter is missing columns: {', '.join(sorted(missing))}")

        clean = scatter[["Hs", "Tp", "probability"]].dropna().copy()
        clean = clean[(clean["Hs"] > 0) & (clean["Tp"] > 0) & (clean["probability"] > 0)]
        if clean.empty:
            raise ValueError("Parsed scatter does not contain positive probability cells.")

        clean["probability"] = clean["probability"] / clean["probability"].sum()
        hs_table = clean.groupby("Hs", as_index=False)["probability"].sum().sort_values("Hs")
        period_by_hs = {}
        for hs, group in clean.groupby("Hs"):
            period_by_hs[float(hs)] = (
                group["Tp"].to_numpy(dtype=float),
                group["probability"].to_numpy(dtype=float) / group["probability"].sum(),
            )

        return cls(
            scatter=clean.sort_values(["Hs", "Tp"]).reset_index(drop=True),
            hs_values=hs_table["Hs"].to_numpy(dtype=float),
            hs_probabilities=hs_table["probability"].to_numpy(dtype=float),
            period_by_hs=period_by_hs,
        )

    def hs_quantile(self, q: float) -> float:
        return _weighted_quantile(self.hs_values, self.hs_probabilities, q)

    def period_quantile_at_hs_bin(self, hs: float, q: float) -> float:
        values, probabilities = self.period_by_hs[float(hs)]
        return _weighted_quantile(values, probabilities, q)

    def period_quantile_given_hs(self, hs: float, q: float) -> float:
        if len(self.hs_values) == 1:
            return self.period_quantile_at_hs_bin(self.hs_values[0], q)
        if hs <= self.hs_values[0]:
            return self.period_quantile_at_hs_bin(self.hs_values[0], q)
        if hs >= self.hs_values[-1]:
            return self.period_quantile_at_hs_bin(self.hs_values[-1], q)

        upper_index = int(np.searchsorted(self.hs_values, hs, side="right"))
        lower_hs = self.hs_values[upper_index - 1]
        upper_hs = self.hs_values[upper_index]
        span = upper_hs - lower_hs
        blend = 0.0 if span <= 0 else (hs - lower_hs) / span
        lower_tp = self.period_quantile_at_hs_bin(lower_hs, q)
        upper_tp = self.period_quantile_at_hs_bin(upper_hs, q)
        return float((1.0 - blend) * lower_tp + blend * upper_tp)

    def transform(self, z_hs: float, z_period: float) -> tuple[float, float]:
        u_hs = _NORMAL.cdf(float(z_hs))
        u_period = _NORMAL.cdf(float(z_period))
        hs = self.hs_quantile(u_hs)
        tp = self.period_quantile_given_hs(hs, u_period)
        return hs, tp


def compute_iform_contour(
    scatter: pd.DataFrame,
    return_period_years: float = 100.0,
    duration_hours: float = DEFAULT_SEA_STATE_DURATION_HOURS,
    n_points: int = 181,
) -> pd.DataFrame:
    if n_points < 16:
        raise ValueError("Use at least 16 contour points.")

    model = EmpiricalIformModel.from_scatter(scatter)
    beta = reliability_index(return_period_years, duration_hours)
    theta = np.linspace(0.0, 2.0 * math.pi, n_points)
    z_hs = beta * np.cos(theta)
    z_period = beta * np.sin(theta)
    u_hs = normal_cdf(z_hs)
    u_period = normal_cdf(z_period)

    hs_values = []
    tp_values = []
    for h_u, t_u in zip(u_hs, u_period):
        hs = model.hs_quantile(float(h_u))
        tp = model.period_quantile_given_hs(hs, float(t_u))
        hs_values.append(hs)
        tp_values.append(tp)

    contour = pd.DataFrame(
        {
            "theta_deg": np.degrees(theta),
            "beta": beta,
            "u_hs": u_hs,
            "u_period": u_period,
            "z_hs": z_hs,
            "z_period": z_period,
            "Hs": hs_values,
            "Tp": tp_values,
            "return_period_years": return_period_years,
            "sea_state_duration_hours": duration_hours,
        }
    )
    contour["L0"] = GRAVITY * contour["Tp"] ** 2 / (2.0 * math.pi)
    contour["steepness_Hs"] = 2.0 * math.pi * contour["Hs"] / (GRAVITY * contour["Tp"] ** 2)
    contour["target_exceedance_probability"] = target_exceedance_probability(
        return_period_years,
        duration_hours,
    )
    return contour


def _pick_unique_rows(contour: pd.DataFrame, picks: list[tuple[str, int]]) -> pd.DataFrame:
    rows = []
    seen = set()
    for criterion, index in picks:
        row = contour.loc[index].copy()
        identity = (round(float(row["Hs"]), 8), round(float(row["Tp"]), 8))
        if identity in seen:
            continue
        seen.add(identity)
        row["criterion"] = criterion
        rows.append(row)
    return pd.DataFrame(rows)


def extract_design_waves(
    contour: pd.DataFrame,
    design_duration_hours: float = DEFAULT_SEA_STATE_DURATION_HOURS,
    tz_from_tp_factor: float = DEFAULT_TZ_FROM_TP_FACTOR,
) -> pd.DataFrame:
    if contour.empty:
        raise ValueError("Contour is empty.")
    if design_duration_hours <= 0:
        raise ValueError("Design duration must be positive.")
    if tz_from_tp_factor <= 0:
        raise ValueError("Tz/Tp factor must be positive.")

    picks = [
        ("Max Hs", int(contour["Hs"].idxmax())),
        ("Max Tp", int(contour["Tp"].idxmax())),
        ("Min Tp", int(contour["Tp"].idxmin())),
        ("Max Hs steepness", int(contour["steepness_Hs"].idxmax())),
        ("Max deepwater wavelength", int(contour["L0"].idxmax())),
    ]
    selected = _pick_unique_rows(contour, picks)
    selected["Tz_estimated"] = selected["Tp"] * tz_from_tp_factor
    selected["N_waves"] = design_duration_hours * 3600.0 / selected["Tz_estimated"].clip(lower=1e-9)
    selected["Hmax_MPM"] = selected["Hs"] * np.sqrt(0.5 * np.log(selected["N_waves"].clip(lower=1.0)))
    selected["H_design"] = selected["Hmax_MPM"]
    selected["T_design"] = selected["Tp"]
    selected["steepness_Hdesign"] = (
        2.0 * math.pi * selected["H_design"] / (GRAVITY * selected["T_design"] ** 2)
    )

    columns = [
        "criterion",
        "Hs",
        "Tp",
        "H_design",
        "T_design",
        "Hmax_MPM",
        "Tz_estimated",
        "N_waves",
        "steepness_Hs",
        "steepness_Hdesign",
        "L0",
        "theta_deg",
        "beta",
        "return_period_years",
    ]
    return selected[columns].sort_values("criterion").reset_index(drop=True)


def build_sample_wave_scatter() -> pd.DataFrame:
    hs_bins = np.arange(0.5, 9.5, 1.0)
    tp_bins = np.arange(4.0, 18.0, 2.0)
    rows = []
    for hs in hs_bins:
        mean_tp = 5.0 + 1.15 * hs
        hs_weight = math.exp(-0.58 * hs)
        row = {"Hs": hs}
        for tp in tp_bins:
            period_weight = math.exp(-0.5 * ((tp - mean_tp) / 2.1) ** 2)
            row[f"{tp:g}"] = round(100000.0 * hs_weight * period_weight, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def _read_raw_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calculate an empirical IFORM wave contour.")
    parser.add_argument("input", type=Path, help="Wave scatter CSV/XLSX file")
    parser.add_argument("--return-period", type=float, default=100.0, help="Return period in years")
    parser.add_argument("--duration-hours", type=float, default=DEFAULT_SEA_STATE_DURATION_HOURS)
    parser.add_argument("--points", type=int, default=181, help="Number of contour points")
    parser.add_argument("--contour-output", type=Path, help="CSV path for contour output")
    parser.add_argument("--design-output", type=Path, help="CSV path for design wave output")
    args = parser.parse_args(argv)

    scatter = parse_wave_scatter(_read_raw_table(args.input))
    contour = compute_iform_contour(
        scatter,
        return_period_years=args.return_period,
        duration_hours=args.duration_hours,
        n_points=args.points,
    )
    design = extract_design_waves(contour, design_duration_hours=args.duration_hours)

    if args.contour_output:
        contour.to_csv(args.contour_output, index=False)
    if args.design_output:
        design.to_csv(args.design_output, index=False)

    print(f"Parsed {len(scatter)} non-zero scatter cells.")
    print(f"Reliability index beta = {contour['beta'].iloc[0]:.4f}")
    print(design.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
