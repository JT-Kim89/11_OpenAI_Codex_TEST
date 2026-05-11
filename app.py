from pathlib import Path
import math
import re
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from wave_iform import (
    compute_iform_contour,
    extract_design_waves,
    parse_wave_scatter,
    scatter_probability_matrix,
)


DB_PATH = Path("data/dashboard.db")

GEOMETRY_COLUMNS = ["L", "B", "D"]
CONDITION_COLUMN = "Loading_Condition"
DRAFT_COLUMN = "T"
STATE_COLUMNS = [CONDITION_COLUMN, DRAFT_COLUMN]
CASE_COLUMNS = GEOMETRY_COLUMNS + STATE_COLUMNS

DESIGN_COLUMNS = [
    "L",
    "B",
    "D",
    "Loading_Condition",
    "T",
    "Heave_MPM",
    "Roll_MPM",
    "Pitch_MPM",
    "Heave_Tn",
    "Roll_Tn",
    "Pitch_Tn",
    "Topside_Accx",
    "Topside_Accy",
    "Topside_Accz",
]

RAO_COLUMNS = [
    "case_name",
    "L",
    "B",
    "D",
    "Loading_Condition",
    "T",
    "rao_type",
    "dof",
    "frequency",
    "amplitude",
    "phase_deg",
]

RESULT_COLUMNS = [column for column in DESIGN_COLUMNS if column not in CASE_COLUMNS]
LOADING_CONDITIONS = ["Ballast", "FullLoad"]


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS design_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                L REAL NOT NULL,
                B REAL NOT NULL,
                D REAL NOT NULL,
                Loading_Condition TEXT,
                T REAL NOT NULL,
                Heave_MPM REAL,
                Roll_MPM REAL,
                Pitch_MPM REAL,
                Heave_Tn REAL,
                Roll_Tn REAL,
                Pitch_Tn REAL,
                Topside_Accx REAL,
                Topside_Accy REAL,
                Topside_Accz REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rao_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_name TEXT NOT NULL,
                L REAL,
                B REAL,
                D REAL,
                Loading_Condition TEXT,
                T REAL,
                rao_type TEXT NOT NULL,
                dof TEXT NOT NULL,
                frequency REAL NOT NULL,
                amplitude REAL NOT NULL,
                phase_deg REAL
            )
            """
        )
        migrate_design_table(conn)
        migrate_rao_table(conn)


def migrate_design_table(conn):
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(design_results)").fetchall()
    }
    if CONDITION_COLUMN not in columns:
        conn.execute(f"ALTER TABLE design_results ADD COLUMN {CONDITION_COLUMN} TEXT")
    conn.execute(
        f"""
        UPDATE design_results
        SET {CONDITION_COLUMN} = 'Unknown'
        WHERE {CONDITION_COLUMN} IS NULL OR TRIM({CONDITION_COLUMN}) = ''
        """
    )


def migrate_rao_table(conn):
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(rao_data)").fetchall()
    }
    for column in GEOMETRY_COLUMNS + [DRAFT_COLUMN]:
        if column not in columns:
            conn.execute(f"ALTER TABLE rao_data ADD COLUMN {column} REAL")
    if CONDITION_COLUMN not in columns:
        conn.execute(f"ALTER TABLE rao_data ADD COLUMN {CONDITION_COLUMN} TEXT")
    conn.execute(
        f"""
        UPDATE rao_data
        SET {CONDITION_COLUMN} = 'Unknown'
        WHERE {CONDITION_COLUMN} IS NULL OR TRIM({CONDITION_COLUMN}) = ''
        """
    )


def table_count(table_name):
    with get_connection() as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]


def load_table(table_name):
    with get_connection() as conn:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def load_design_results():
    return normalize_case_columns(load_table("design_results"))


def load_rao_data():
    return fill_rao_case_data(load_table("rao_data"))


def normalize_loading_condition(value):
    text = str(value).strip()
    lowered = text.lower().replace(" ", "").replace("_", "").replace("-", "")
    if lowered in ["ballast", "bal"]:
        return "Ballast"
    if lowered in ["fullload", "full", "loaded"]:
        return "FullLoad"
    return "Unknown"


def parse_case_data(case_name):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(case_name))
    if len(numbers) < 4:
        parsed = {}
    else:
        parsed = dict(zip(GEOMETRY_COLUMNS + [DRAFT_COLUMN], [float(value) for value in numbers[:4]]))

    lowered = str(case_name).lower()
    if "ballast" in lowered:
        parsed[CONDITION_COLUMN] = "Ballast"
    elif "fullload" in lowered or "full_load" in lowered or "full load" in lowered:
        parsed[CONDITION_COLUMN] = "FullLoad"
    return parsed or None


def normalize_case_columns(df):
    if df.empty:
        return df

    for column in CASE_COLUMNS:
        if column == CONDITION_COLUMN:
            continue
        if column not in df.columns:
            df[column] = np.nan
    if CONDITION_COLUMN not in df.columns:
        df[CONDITION_COLUMN] = "Unknown"

    df[CONDITION_COLUMN] = df[CONDITION_COLUMN].map(normalize_loading_condition)

    ordered = [column for column in DESIGN_COLUMNS if column in df.columns]
    rest = [column for column in df.columns if column not in ordered and column != "id"]
    if "id" in df.columns:
        return df[["id"] + ordered + rest]
    return df[ordered + rest]


def fill_rao_case_data(df):
    if df.empty:
        return df

    for column in CASE_COLUMNS:
        if column == CONDITION_COLUMN:
            continue
        if column not in df.columns:
            df[column] = np.nan
    if CONDITION_COLUMN not in df.columns:
        df[CONDITION_COLUMN] = "Unknown"

    df[CONDITION_COLUMN] = df[CONDITION_COLUMN].map(normalize_loading_condition)
    missing_mask = df[CASE_COLUMNS].isna().any(axis=1) | (df[CONDITION_COLUMN] == "Unknown")
    if not missing_mask.any():
        return reorder_rao_columns(df)

    for index, case_name in df.loc[missing_mask, "case_name"].items():
        parsed = parse_case_data(case_name)
        if not parsed:
            continue
        for column, value in parsed.items():
            if column == CONDITION_COLUMN and df.at[index, column] == "Unknown":
                df.at[index, column] = value
            elif column != CONDITION_COLUMN and pd.isna(df.at[index, column]):
                df.at[index, column] = value
    return reorder_rao_columns(df)


def reorder_rao_columns(df):
    ordered = [column for column in RAO_COLUMNS if column in df.columns]
    rest = [column for column in df.columns if column not in ordered and column != "id"]
    if "id" in df.columns:
        return df[["id"] + ordered + rest]
    return df[ordered + rest]


def clear_all_data():
    with get_connection() as conn:
        conn.execute("DELETE FROM design_results")
        conn.execute("DELETE FROM rao_data")


def seed_sample_data():
    if table_count("design_results") > 0 or table_count("rao_data") > 0:
        return False

    geometries = [
        (300, 60, 30),
        (310, 62, 31),
        (320, 65, 32),
        (330, 66, 32),
        (340, 68, 33),
        (350, 70, 34),
        (320, 70, 32),
        (340, 72, 33),
        (360, 74, 35),
        (380, 76, 36),
    ]
    loading_settings = {
        "Ballast": {"draft_ratio": 0.62, "motion_factor": 1.10, "acc_factor": 1.08},
        "FullLoad": {"draft_ratio": 0.75, "motion_factor": 0.92, "acc_factor": 0.90},
    }

    design_rows = []
    for length, beam, depth in geometries:
        base_heave = 6.8 - 0.018 * (length - 300) - 0.035 * (beam - 60)
        base_roll = 9.5 - 0.027 * (beam - 60) - 0.010 * (length - 300)
        base_pitch = 7.9 - 0.016 * (length - 300) - 0.020 * (beam - 60)
        for condition, settings in loading_settings.items():
            draft = round(depth * settings["draft_ratio"], 1)
            motion_factor = settings["motion_factor"]
            acc_factor = settings["acc_factor"]
            design_rows.append(
                [
                    length,
                    beam,
                    depth,
                    condition,
                    draft,
                    round(base_heave * motion_factor, 2),
                    round(base_roll * motion_factor, 2),
                    round(base_pitch * motion_factor, 2),
                    round(9.8 + 0.012 * length + 0.08 * draft, 2),
                    round(17.5 + 0.13 * beam + 0.05 * draft, 2),
                    round(12.8 + 0.011 * length + 0.05 * draft, 2),
                    round((0.150 - 0.00018 * (length - 300)) * acc_factor, 3),
                    round((0.178 - 0.00022 * (beam - 60)) * acc_factor, 3),
                    round((0.218 - 0.00025 * (length - 300)) * acc_factor, 3),
                ]
            )

    frequencies = [round(0.05 * index, 2) for index in range(1, 31)]
    cases = [
        ("Case-300-60-30-Ballast-T18.6", 300, 60, 30, "Ballast", 18.6),
        ("Case-300-60-30-FullLoad-T22.5", 300, 60, 30, "FullLoad", 22.5),
        ("Case-320-65-32-Ballast-T19.8", 320, 65, 32, "Ballast", 19.8),
        ("Case-320-65-32-FullLoad-T24.0", 320, 65, 32, "FullLoad", 24.0),
        ("Case-350-70-34-Ballast-T21.1", 350, 70, 34, "Ballast", 21.1),
        ("Case-350-70-34-FullLoad-T25.5", 350, 70, 34, "FullLoad", 25.5),
    ]
    dof_settings = {
        "Heave": (0.36, 0.095, 1.0),
        "Roll": (0.24, 0.075, 1.6),
        "Pitch": (0.29, 0.085, 1.35),
    }
    rao_rows = []

    for case_name, length, beam, depth, condition, draft in cases:
        size_factor = 320 / length
        stability_factor = 65 / beam
        condition_factor = 1.12 if condition == "Ballast" else 0.94
        for dof, (center, width, gain) in dof_settings.items():
            for freq in frequencies:
                peak = math.exp(-((freq - center) ** 2) / (2 * width**2))
                baseline = 0.12 + 0.04 * math.sin(freq * 8)
                amplitude = (baseline + gain * peak) * size_factor * stability_factor * condition_factor
                phase = -180 + 240 / (1 + math.exp(-8 * (freq - center)))
                rao_rows.append(
                    [
                        case_name,
                        length,
                        beam,
                        depth,
                        condition,
                        draft,
                        "Motion RAO",
                        dof,
                        freq,
                        round(amplitude, 4),
                        round(phase, 2),
                    ]
                )

        for freq in frequencies:
            peak = math.exp(-((freq - 0.18) ** 2) / (2 * 0.05**2))
            amplitude = (0.08 + 0.7 * peak) * (draft / 22) * (320 / length)
            phase = -40 + 120 * freq
            rao_rows.append(
                [
                    case_name,
                    length,
                    beam,
                    depth,
                    condition,
                    draft,
                    "WaveElev RAO",
                    "WaveElev",
                    freq,
                    round(amplitude, 4),
                    round(phase, 2),
                ]
            )

    with get_connection() as conn:
        pd.DataFrame(design_rows, columns=DESIGN_COLUMNS).to_sql(
            "design_results", conn, if_exists="append", index=False
        )
        pd.DataFrame(rao_rows, columns=RAO_COLUMNS).to_sql(
            "rao_data", conn, if_exists="append", index=False
        )
    return True


def read_uploaded_file(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


def validate_columns(df, required_columns):
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    return True, "OK"


def append_design_results(df):
    ok, message = validate_columns(df, DESIGN_COLUMNS)
    if not ok:
        return False, message

    cleaned = df[DESIGN_COLUMNS].copy()
    for column in GEOMETRY_COLUMNS + [DRAFT_COLUMN] + RESULT_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned[CONDITION_COLUMN] = cleaned[CONDITION_COLUMN].map(normalize_loading_condition)
    if cleaned[GEOMETRY_COLUMNS + [DRAFT_COLUMN] + RESULT_COLUMNS].isna().any().any():
        return False, "Some design cells are empty or not numeric."
    if (cleaned[CONDITION_COLUMN] == "Unknown").any():
        return False, "Loading_Condition must be Ballast or FullLoad."

    with get_connection() as conn:
        cleaned.to_sql("design_results", conn, if_exists="append", index=False)
    return True, f"Saved {len(cleaned)} design rows."


def append_rao_data(df):
    if CONDITION_COLUMN not in df.columns and "case_name" in df.columns:
        df[CONDITION_COLUMN] = df["case_name"].map(
            lambda value: (parse_case_data(value) or {}).get(CONDITION_COLUMN, "Unknown")
        )
    for column in GEOMETRY_COLUMNS + [DRAFT_COLUMN]:
        if column not in df.columns and "case_name" in df.columns:
            df[column] = df["case_name"].map(
                lambda value: (parse_case_data(value) or {}).get(column)
            )

    ok, message = validate_columns(df, RAO_COLUMNS)
    if not ok:
        return False, message

    cleaned = df[RAO_COLUMNS].copy()
    for column in GEOMETRY_COLUMNS + [DRAFT_COLUMN] + ["frequency", "amplitude", "phase_deg"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned[CONDITION_COLUMN] = cleaned[CONDITION_COLUMN].map(normalize_loading_condition)
    if cleaned[GEOMETRY_COLUMNS + [DRAFT_COLUMN] + ["frequency", "amplitude"]].isna().any().any():
        return False, "L, B, D, T, frequency, and amplitude must be numeric."
    if (cleaned[CONDITION_COLUMN] == "Unknown").any():
        return False, "Loading_Condition must be Ballast or FullLoad."

    cleaned["phase_deg"] = cleaned["phase_deg"].fillna(0.0)
    cleaned["case_name"] = cleaned["case_name"].astype(str)
    cleaned["rao_type"] = cleaned["rao_type"].astype(str)
    cleaned["dof"] = cleaned["dof"].astype(str)

    with get_connection() as conn:
        cleaned.to_sql("rao_data", conn, if_exists="append", index=False)
    return True, f"Saved {len(cleaned)} RAO rows."


def filter_design_data(df):
    if df.empty:
        return df

    with st.sidebar:
        st.subheader("Filter")
        l_min, l_max = float(df["L"].min()), float(df["L"].max())
        b_min, b_max = float(df["B"].min()), float(df["B"].max())
        d_min, d_max = float(df["D"].min()), float(df["D"].max())
        t_min, t_max = float(df["T"].min()), float(df["T"].max())
        conditions = sorted(df[CONDITION_COLUMN].dropna().unique())

        l_range = st.slider("L range", l_min, l_max, (l_min, l_max))
        b_range = st.slider("B range", b_min, b_max, (b_min, b_max))
        d_range = st.slider("D range", d_min, d_max, (d_min, d_max))
        selected_conditions = st.multiselect(
            "Loading condition",
            conditions,
            default=[condition for condition in LOADING_CONDITIONS if condition in conditions]
            or conditions,
        )
        t_range = st.slider("Draft T range", t_min, t_max, (t_min, t_max))

    return df[
        df["L"].between(l_range[0], l_range[1])
        & df["B"].between(b_range[0], b_range[1])
        & df["D"].between(d_range[0], d_range[1])
        & df[CONDITION_COLUMN].isin(selected_conditions)
        & df["T"].between(t_range[0], t_range[1])
    ]


def add_linear_fit(fig, df, x_column, y_column):
    clean = df[[x_column, y_column]].dropna()
    if len(clean) < 2 or clean[x_column].nunique() < 2:
        return fig

    slope, intercept = np.polyfit(clean[x_column], clean[y_column], 1)
    x_values = np.linspace(clean[x_column].min(), clean[x_column].max(), 50)
    y_values = slope * x_values + intercept
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="linear fit",
            line={"color": "#c2410c", "width": 2},
        )
    )
    return fig


def sorted_unique_values(df, column):
    return sorted(df[column].dropna().unique())


def format_number(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:g}"
    return str(value)


def make_case_label(df):
    return (
        "L"
        + df["L"].map(format_number)
        + " B"
        + df["B"].map(format_number)
        + " D"
        + df["D"].map(format_number)
        + " / "
        + df[CONDITION_COLUMN].astype(str)
        + " / T"
        + df[DRAFT_COLUMN].map(format_number)
    )


def build_preview_design_data():
    rows = [
        [300, 60, 30, "Ballast", 18.6, 7.48, 10.45, 8.69, 14.89, 21.13, 17.03, 0.162, 0.192, 0.235],
        [300, 60, 30, "FullLoad", 22.5, 6.26, 8.74, 7.27, 15.20, 21.43, 17.22, 0.135, 0.160, 0.196],
        [320, 65, 32, "Ballast", 19.8, 6.88, 9.94, 8.15, 15.22, 21.94, 17.31, 0.158, 0.191, 0.230],
        [320, 65, 32, "FullLoad", 24.0, 5.75, 8.31, 6.82, 15.56, 22.15, 17.52, 0.132, 0.159, 0.192],
        [350, 70, 34, "Ballast", 21.1, 6.20, 9.12, 7.44, 15.69, 23.06, 17.71, 0.152, 0.190, 0.224],
        [350, 70, 34, "FullLoad", 25.5, 5.18, 7.62, 6.22, 16.04, 23.28, 17.93, 0.126, 0.158, 0.187],
    ]
    return pd.DataFrame(rows, columns=DESIGN_COLUMNS)


def add_optional_engineering_fields(df):
    review = normalize_case_columns(df.copy())
    index_values = np.arange(len(review))
    review["Case_Label"] = make_case_label(review)
    review["L/B"] = review["L"] / review["B"]
    review["B/D"] = review["B"] / review["D"]
    review["T/D"] = review[DRAFT_COLUMN] / review["D"]
    review["T/B"] = review[DRAFT_COLUMN] / review["B"]

    gm_default = (0.9 + 0.018 * review["B"] + 0.035 * (review["D"] - review[DRAFT_COLUMN])).round(3)
    defaults = {
        "sea_state": [f"SS{5 + (index % 3)}" for index in index_values],
        "Hs": [round(4.5 + 0.35 * (index % 5), 2) for index in index_values],
        "Tp": [round(9.5 + 0.7 * (index % 4), 2) for index in index_values],
        "spectrum_type": ["JONSWAP" if index % 2 == 0 else "PM" for index in index_values],
        "heading": [(index * 45) % 180 for index in index_values],
        "direction": [(index * 45) % 180 for index in index_values],
        "return_period": ["1-year" if index % 2 == 0 else "100-year" for index in index_values],
        "displacement": (review["L"] * review["B"] * review[DRAFT_COLUMN] * 0.72).round(0),
        "GM": gm_default,
        "KG": (0.56 * review["D"]).round(3),
        "roll_damping": (4.5 + 0.12 * review["B"] / review["D"] + 0.55 * gm_default).round(3),
        "topside_x": (0.35 * review["L"]).round(2),
        "topside_y": (0.30 * review["B"]).round(2),
        "topside_z": (review["D"] + 22.0).round(2),
    }
    for column, values in defaults.items():
        if column not in review.columns:
            review[column] = values

    motion_columns = ["Heave_MPM", "Roll_MPM", "Pitch_MPM"]
    acceleration_columns = ["Topside_Accx", "Topside_Accy", "Topside_Accz"]
    review["Motion_Max"] = review[motion_columns].max(axis=1)
    review["Motion_Max_Component"] = review[motion_columns].idxmax(axis=1).str.replace("_MPM", "", regex=False)
    review["Topside_Acc_Max"] = review[acceleration_columns].max(axis=1)
    review["Topside_Acc_Max_Component"] = (
        review[acceleration_columns].idxmax(axis=1).str.replace("Topside_", "", regex=False)
    )
    return review.sort_values(GEOMETRY_COLUMNS + [CONDITION_COLUMN, DRAFT_COLUMN])


def add_rao_peak_fields(review, rao_df, use_preview):
    review = review.copy()
    peak_columns = ["RAO_Peak_Amplitude", "RAO_Peak_Frequency", "RAO_Peak_DOF", "RAO_Peak_Type"]
    for column in peak_columns:
        review[column] = np.nan

    if not rao_df.empty:
        rao = fill_rao_case_data(rao_df.copy())
        required = CASE_COLUMNS + ["rao_type", "dof", "frequency", "amplitude"]
        rao = rao.dropna(subset=required)
        if not rao.empty:
            idx = rao.groupby(CASE_COLUMNS + ["rao_type", "dof"])["amplitude"].idxmax()
            peaks = rao.loc[idx, required]
            case_idx = peaks.groupby(CASE_COLUMNS)["amplitude"].idxmax()
            case_peaks = peaks.loc[case_idx].rename(
                columns={
                    "amplitude": "RAO_Peak_Amplitude",
                    "frequency": "RAO_Peak_Frequency",
                    "dof": "RAO_Peak_DOF",
                    "rao_type": "RAO_Peak_Type",
                }
            )
            review = review.drop(columns=peak_columns).merge(case_peaks, on=CASE_COLUMNS, how="left")

    if use_preview and review["RAO_Peak_Amplitude"].isna().all():
        scale = review["Motion_Max"] / max(review["Motion_Max"].max(), 1)
        review["RAO_Peak_Amplitude"] = (0.55 + 0.75 * scale).round(3)
        review["RAO_Peak_Frequency"] = (1 / review["Roll_Tn"]).round(3)
        review["RAO_Peak_DOF"] = review["Motion_Max_Component"]
        review["RAO_Peak_Type"] = "Preview"
    return review


def build_engineering_review_data(filtered_design_df):
    if filtered_design_df.empty:
        use_preview = True
    else:
        known_conditions = set(filtered_design_df[CONDITION_COLUMN].map(normalize_loading_condition))
        use_preview = not bool(known_conditions.intersection(LOADING_CONDITIONS))
    design_df = build_preview_design_data() if use_preview else filtered_design_df.copy()
    review = add_optional_engineering_fields(design_df)
    review = add_rao_peak_fields(review, load_rao_data(), use_preview)
    return review, use_preview


def status_from_margin(margin):
    if pd.isna(margin):
        return "No data"
    if margin < 0:
        return "Exceed"
    if margin < 0.1:
        return "Warning"
    return "OK"


def build_limit_check_table(review, motion_limits, acceleration_limits):
    rows = []
    for _, row in review.iterrows():
        motion_values = {
            "Heave": row["Heave_MPM"],
            "Roll": row["Roll_MPM"],
            "Pitch": row["Pitch_MPM"],
        }
        acc_values = {
            "Accx": row["Topside_Accx"],
            "Accy": row["Topside_Accy"],
            "Accz": row["Topside_Accz"],
        }
        motion_ratios = {
            name: value / motion_limits[name] for name, value in motion_values.items() if motion_limits[name] > 0
        }
        acc_ratios = {
            name: value / acceleration_limits[name] for name, value in acc_values.items() if acceleration_limits[name] > 0
        }
        motion_component = max(motion_ratios, key=motion_ratios.get)
        acc_component = max(acc_ratios, key=acc_ratios.get)
        motion_margin = 1 - motion_ratios[motion_component]
        acc_margin = 1 - acc_ratios[acc_component]
        rows.append(
            {
                "Case": row["Case_Label"],
                "Motion_component": motion_component,
                "Motion_value": round(motion_values[motion_component], 3),
                "Motion_limit": motion_limits[motion_component],
                "Motion_margin": round(motion_margin, 3),
                "Motion_status": status_from_margin(motion_margin),
                "Acc_component": acc_component,
                "Acc_value": round(acc_values[acc_component], 3),
                "Acc_limit": acceleration_limits[acc_component],
                "Acc_margin": round(acc_margin, 3),
                "Acc_status": status_from_margin(acc_margin),
            }
        )
    return pd.DataFrame(rows)


def wave_spectrum(frequency, hs, tp, spectrum_type):
    f = np.asarray(frequency, dtype=float)
    f = np.where(f <= 0, np.nan, f)
    fp = 1 / max(tp, 0.1)
    spectrum = (5 / 16) * hs**2 * fp**4 * f**-5 * np.exp((-5 / 4) * (fp / f) ** 4)
    if str(spectrum_type).upper() == "JONSWAP":
        gamma = 3.3
        sigma = np.where(f <= fp, 0.07, 0.09)
        peak_shape = gamma ** np.exp(-((f / fp - 1) ** 2) / (2 * sigma**2))
        spectrum = spectrum * peak_shape
    return np.nan_to_num(spectrum, nan=0.0, posinf=0.0, neginf=0.0)


def make_preview_rao_curve(case_row, dof):
    frequency = np.linspace(0.03, 0.8, 140)
    centers = {"Heave": 0.12, "Roll": 0.08, "Pitch": 0.10}
    gains = {"Heave": 0.85, "Roll": 1.20, "Pitch": 0.95}
    center = centers.get(dof, 0.12)
    gain = gains.get(dof, 0.8)
    condition_factor = 1.1 if case_row[CONDITION_COLUMN] == "Ballast" else 0.92
    geometry_factor = 320 / max(case_row["L"], 1) * 65 / max(case_row["B"], 1)
    amplitude = (0.08 + gain * np.exp(-((frequency - center) ** 2) / (2 * 0.035**2)))
    amplitude = amplitude * condition_factor * geometry_factor
    return pd.DataFrame({"frequency": frequency, "amplitude": amplitude, "dof": dof, "rao_type": "Preview"})


def get_matching_rao_curve(rao_df, case_row, rao_type, dof):
    if rao_df.empty:
        return pd.DataFrame()
    rao = fill_rao_case_data(rao_df.copy())
    match = rao[
        (rao["L"] == case_row["L"])
        & (rao["B"] == case_row["B"])
        & (rao["D"] == case_row["D"])
        & (rao[CONDITION_COLUMN] == case_row[CONDITION_COLUMN])
        & (rao[DRAFT_COLUMN] == case_row[DRAFT_COLUMN])
        & (rao["rao_type"] == rao_type)
        & (rao["dof"] == dof)
    ].copy()
    return match.sort_values("frequency")


def show_engineering_review_tab(filtered_design_df):
    review, use_preview = build_engineering_review_data(filtered_design_df)
    if use_preview:
        st.warning(
            "This tab is showing an in-memory preview layout because the current design data is empty "
            "or does not yet include Ballast/FullLoad loading conditions."
        )

    st.subheader("Engineering Review Dashboard")
    summary_tab, limit_tab, spectrum_tab, response_tab, hydro_tab = st.tabs(
        ["Summary", "Limit Check", "Wave Spectrum", "Response Spectrum", "Hydrostatic & Topside"]
    )

    with summary_tab:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cases", len(review))
        c2.metric("Loading Conditions", review[CONDITION_COLUMN].nunique())
        c3.metric("Max Motion", f"{review['Motion_Max'].max():.3f}")
        c4.metric("Max Topside Acc", f"{review['Topside_Acc_Max'].max():.3f}")

        left, right = st.columns(2)
        with left:
            fig = px.bar(
                review,
                x="Case_Label",
                y="Motion_Max",
                color=CONDITION_COLUMN,
                hover_data=CASE_COLUMNS + ["Motion_Max_Component"],
                title="Worst motion by case",
                template="plotly_white",
            )
            fig.update_layout(xaxis_title="", xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.scatter(
                review,
                x="RAO_Peak_Frequency",
                y="RAO_Peak_Amplitude",
                color=CONDITION_COLUMN,
                symbol="RAO_Peak_DOF",
                size="Motion_Max",
                hover_data=CASE_COLUMNS + ["RAO_Peak_Type"],
                title="RAO peak summary",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

        summary_columns = [
            "Case_Label",
            "Hs",
            "Tp",
            "spectrum_type",
            "heading",
            "return_period",
            "displacement",
            "GM",
            "roll_damping",
            "Motion_Max",
            "Topside_Acc_Max",
            "RAO_Peak_Amplitude",
            "RAO_Peak_Frequency",
            "RAO_Peak_DOF",
        ]
        st.dataframe(review[summary_columns], use_container_width=True, hide_index=True)

    with limit_tab:
        st.markdown("#### Criteria")
        m1, m2, m3, a1, a2, a3 = st.columns(6)
        motion_limits = {
            "Heave": m1.number_input("Heave MPM limit", value=7.0, min_value=0.1, step=0.1),
            "Roll": m2.number_input("Roll MPM limit", value=9.0, min_value=0.1, step=0.1),
            "Pitch": m3.number_input("Pitch MPM limit", value=8.0, min_value=0.1, step=0.1),
        }
        acceleration_limits = {
            "Accx": a1.number_input("Accx limit", value=0.150, min_value=0.001, step=0.005, format="%.3f"),
            "Accy": a2.number_input("Accy limit", value=0.170, min_value=0.001, step=0.005, format="%.3f"),
            "Accz": a3.number_input("Accz limit", value=0.210, min_value=0.001, step=0.005, format="%.3f"),
        }
        limit_table = build_limit_check_table(review, motion_limits, acceleration_limits)
        c1, c2, c3 = st.columns(3)
        c1.metric("Motion Exceed", int((limit_table["Motion_status"] == "Exceed").sum()))
        c2.metric("Acceleration Exceed", int((limit_table["Acc_status"] == "Exceed").sum()))
        c3.metric("Warnings", int(((limit_table["Motion_status"] == "Warning") | (limit_table["Acc_status"] == "Warning")).sum()))

        utilization = limit_table[["Case", "Motion_margin", "Acc_margin"]].melt(
            id_vars="Case", var_name="Check", value_name="Margin"
        )
        fig = px.bar(
            utilization,
            x="Case",
            y="Margin",
            color="Check",
            barmode="group",
            title="Limit margin by case",
            template="plotly_white",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#c2410c")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(limit_table, use_container_width=True, hide_index=True)

    with spectrum_tab:
        env_columns = [
            "Case_Label",
            "sea_state",
            "Hs",
            "Tp",
            "spectrum_type",
            "heading",
            "direction",
            "return_period",
        ]
        st.dataframe(review[env_columns], use_container_width=True, hide_index=True)
        selected_label = st.selectbox("Spectrum case", review["Case_Label"], key="spectrum_case")
        case_row = review.loc[review["Case_Label"] == selected_label].iloc[0]
        frequency = np.linspace(0.03, 0.8, 180)
        spectrum = wave_spectrum(frequency, case_row["Hs"], case_row["Tp"], case_row["spectrum_type"])
        fig = px.line(
            pd.DataFrame({"frequency": frequency, "S_eta": spectrum}),
            x="frequency",
            y="S_eta",
            title=f"Wave spectrum: Hs={case_row['Hs']}, Tp={case_row['Tp']}, {case_row['spectrum_type']}",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    with response_tab:
        selected_label = st.selectbox("Response case", review["Case_Label"], key="response_case")
        case_row = review.loc[review["Case_Label"] == selected_label].iloc[0]
        rao_df = load_rao_data()
        actual_case_rao = get_matching_rao_curve(rao_df, case_row, "Motion RAO", "Heave")
        rao_types = sorted(rao_df["rao_type"].dropna().unique()) if not rao_df.empty else ["Motion RAO"]
        rao_type = st.selectbox("RAO type", rao_types, key="response_rao_type")
        dofs = sorted(rao_df["dof"].dropna().unique()) if not rao_df.empty else ["Heave", "Roll", "Pitch"]
        dof = st.selectbox("DOF", dofs, key="response_dof")
        curve = get_matching_rao_curve(rao_df, case_row, rao_type, dof)
        if curve.empty:
            curve = make_preview_rao_curve(case_row, dof)
            st.info("No matching RAO curve was found for this case, so a preview RAO curve is shown.")

        spectrum = wave_spectrum(
            curve["frequency"].to_numpy(),
            case_row["Hs"],
            case_row["Tp"],
            case_row["spectrum_type"],
        )
        response = curve["amplitude"].to_numpy() ** 2 * spectrum
        response_df = curve[["frequency", "amplitude"]].copy()
        response_df["S_eta"] = spectrum
        response_df["S_response"] = response
        m0 = np.trapz(response, response_df["frequency"])
        rms = np.sqrt(max(m0, 0))
        c1, c2 = st.columns(2)
        c1.metric("m0", f"{m0:.4f}")
        c2.metric("RMS response", f"{rms:.4f}")
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.line(response_df, x="frequency", y="amplitude", title="RAO curve", template="plotly_white"),
                use_container_width=True,
            )
        with right:
            st.plotly_chart(
                px.line(
                    response_df,
                    x="frequency",
                    y=["S_eta", "S_response"],
                    title="Wave and response spectrum",
                    template="plotly_white",
                ),
                use_container_width=True,
            )
        st.dataframe(response_df, use_container_width=True, hide_index=True)

    with hydro_tab:
        hydro_columns = [
            "Case_Label",
            "displacement",
            "GM",
            "KG",
            "roll_damping",
            "topside_x",
            "topside_y",
            "topside_z",
            "Topside_Acc_Max",
        ]
        left, right = st.columns(2)
        with left:
            fig = px.scatter(
                review,
                x="GM",
                y="Roll_MPM",
                color=CONDITION_COLUMN,
                size="displacement",
                hover_data=CASE_COLUMNS + ["roll_damping"],
                title="GM vs Roll MPM",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.scatter(
                review,
                x="topside_z",
                y="Topside_Acc_Max",
                color=CONDITION_COLUMN,
                symbol="Topside_Acc_Max_Component",
                hover_data=CASE_COLUMNS + ["topside_x", "topside_y"],
                title="Topside height vs acceleration",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(review[hydro_columns], use_container_width=True, hide_index=True)


def show_data_input_tab():
    st.subheader("SQLite Data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Design rows", table_count("design_results"))
    c2.metric("RAO rows", table_count("rao_data"))
    c3.metric("DB file", str(DB_PATH))

    st.divider()
    left, right = st.columns(2)

    with left:
        st.markdown("#### Design result upload")
        design_file = st.file_uploader(
            "CSV/XLSX columns: " + ", ".join(DESIGN_COLUMNS),
            type=["csv", "xlsx"],
            key="design_upload",
        )
        if design_file and st.button("Save design data"):
            ok, message = append_design_results(read_uploaded_file(design_file))
            st.success(message) if ok else st.error(message)
            if ok:
                st.rerun()

        st.dataframe(pd.DataFrame(columns=DESIGN_COLUMNS), use_container_width=True)

    with right:
        st.markdown("#### RAO upload")
        rao_file = st.file_uploader(
            "CSV/XLSX columns: " + ", ".join(RAO_COLUMNS),
            type=["csv", "xlsx"],
            key="rao_upload",
        )
        if rao_file and st.button("Save RAO data"):
            ok, message = append_rao_data(read_uploaded_file(rao_file))
            st.success(message) if ok else st.error(message)
            if ok:
                st.rerun()

        st.dataframe(pd.DataFrame(columns=RAO_COLUMNS), use_container_width=True)


def show_design_tab(filtered_df):
    st.subheader("Design Result Visualization")
    if filtered_df.empty:
        st.info("No design data is available. Add sample data or upload your CSV/XLSX file.")
        return
    filtered_df = filtered_df.sort_values(GEOMETRY_COLUMNS + [CONDITION_COLUMN, DRAFT_COLUMN])

    selected_metric = st.selectbox("Result metric", RESULT_COLUMNS, index=0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(filtered_df))
    c2.metric("Average", f"{filtered_df[selected_metric].mean():.3f}")
    c3.metric("Minimum", f"{filtered_df[selected_metric].min():.3f}")
    c4.metric("Maximum", f"{filtered_df[selected_metric].max():.3f}")

    st.markdown("#### Trends by Geometry")
    chart_columns = st.columns(3)
    for index, x_column in enumerate(GEOMETRY_COLUMNS):
        hover_columns = [column for column in CASE_COLUMNS if column != x_column]
        fig = px.scatter(
            filtered_df,
            x=x_column,
            y=selected_metric,
            color=CONDITION_COLUMN,
            symbol=CONDITION_COLUMN,
            size=DRAFT_COLUMN,
            hover_data=hover_columns,
            title=f"{x_column} vs {selected_metric}",
            template="plotly_white",
        )
        fig = add_linear_fit(fig, filtered_df, x_column, selected_metric)
        fig.update_layout(height=430)
        with chart_columns[index]:
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Loading Condition Comparison")
    left, right = st.columns(2)
    with left:
        fig = px.box(
            filtered_df,
            x=CONDITION_COLUMN,
            y=selected_metric,
            color=CONDITION_COLUMN,
            points="all",
            hover_data=CASE_COLUMNS,
            title=f"{selected_metric} by loading condition",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(
            filtered_df,
            x=DRAFT_COLUMN,
            y=selected_metric,
            color=CONDITION_COLUMN,
            symbol=CONDITION_COLUMN,
            hover_data=GEOMETRY_COLUMNS,
            title=f"Draft T vs {selected_metric}",
            template="plotly_white",
        )
        fig = add_linear_fit(fig, filtered_df, DRAFT_COLUMN, selected_metric)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Geometry scatter matrix"):
        matrix_df = filtered_df[GEOMETRY_COLUMNS + [CONDITION_COLUMN, selected_metric]].copy()
        fig = px.scatter_matrix(
            matrix_df,
            dimensions=GEOMETRY_COLUMNS,
            color=selected_metric,
            hover_data=[CONDITION_COLUMN],
            title=f"L/B/D geometry colored by {selected_metric}",
            template="plotly_white",
        )
        fig.update_traces(diagonal_visible=False)
        fig.update_layout(height=760)
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(filtered_df, use_container_width=True, hide_index=True)


def show_correlation_tab(filtered_df):
    st.subheader("Correlation Analysis")
    if filtered_df.empty:
        st.info("No design data is available for correlation analysis.")
        return

    numeric_columns = [
        column for column in filtered_df.select_dtypes(include="number").columns.tolist() if column != "id"
    ]
    left, right = st.columns([2, 1])
    selected_columns = left.multiselect("Columns", numeric_columns, default=numeric_columns)
    method = right.radio("Method", ["pearson", "spearman"], horizontal=True)
    target_metric = st.selectbox("Result metric for L/B/D correlation", RESULT_COLUMNS, index=0)

    if len(selected_columns) < 2:
        st.warning("Select at least two numeric columns.")
        return

    if target_metric in filtered_df.columns:
        dimension_corr = (
            filtered_df[GEOMETRY_COLUMNS + [target_metric]]
            .corr(method=method)
            .loc[GEOMETRY_COLUMNS, target_metric]
            .reset_index()
        )
        dimension_corr.columns = ["dimension", "correlation"]
        fig = px.bar(
            dimension_corr,
            x="dimension",
            y="correlation",
            color="correlation",
            color_continuous_scale="RdBu",
            range_color=[-1, 1],
            title=f"{method.title()} correlation: L/B/D geometry vs {target_metric}",
            template="plotly_white",
        )
        fig.update_layout(yaxis_range=[-1, 1])
        st.plotly_chart(fig, use_container_width=True)

        grouped_rows = []
        for condition, group in filtered_df.groupby(CONDITION_COLUMN):
            if len(group) < 2:
                continue
            corr_by_condition = group[GEOMETRY_COLUMNS + [target_metric]].corr(method=method)
            for column in GEOMETRY_COLUMNS:
                grouped_rows.append(
                    {
                        CONDITION_COLUMN: condition,
                        "dimension": column,
                        "correlation": corr_by_condition.loc[column, target_metric],
                    }
                )
        if grouped_rows:
            grouped_corr = pd.DataFrame(grouped_rows)
            fig = px.bar(
                grouped_corr,
                x="dimension",
                y="correlation",
                color=CONDITION_COLUMN,
                barmode="group",
                title=f"{method.title()} correlation by loading condition",
                template="plotly_white",
            )
            fig.update_layout(yaxis_range=[-1, 1])
            st.plotly_chart(fig, use_container_width=True)

    corr = filtered_df[selected_columns].corr(method=method)

    heatmap = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}<br>corr=%{z:.3f}<extra></extra>",
        )
    )
    heatmap.update_layout(height=650, margin=dict(l=40, r=40, t=40, b=40), template="plotly_white")
    st.plotly_chart(heatmap, use_container_width=True)

    pairs = []
    for index, left in enumerate(selected_columns):
        for right in selected_columns[index + 1 :]:
            value = corr.loc[left, right]
            pairs.append(
                {
                    "x": left,
                    "y": right,
                    "correlation": round(value, 4),
                    "abs_correlation": round(abs(value), 4),
                }
            )
    top_pairs = pd.DataFrame(pairs).sort_values("abs_correlation", ascending=False)
    st.markdown("#### Strongest relationships")
    st.dataframe(top_pairs.head(10), use_container_width=True, hide_index=True)

    if not top_pairs.empty:
        best = top_pairs.iloc[0]
        scatter = px.scatter(
            filtered_df,
            x=best["x"],
            y=best["y"],
            title=f"Strongest pair: {best['x']} vs {best['y']}",
            template="plotly_white",
        )
        scatter = add_linear_fit(scatter, filtered_df, best["x"], best["y"])
        st.plotly_chart(scatter, use_container_width=True)


def show_rao_tab():
    st.subheader("RAO Curves")
    rao_df = load_rao_data()
    if rao_df.empty:
        st.info("No RAO data is available. Add sample data or upload your CSV/XLSX file.")
        return

    dimension_filtered = rao_df.copy()
    with st.expander("Geometry and loading filters", expanded=True):
        dimension_columns = st.columns(3)
        for index, column in enumerate(GEOMETRY_COLUMNS):
            values = rao_df[column].dropna()
            if values.empty:
                dimension_columns[index].caption(f"{column}: no dimension data")
                continue

            min_value = float(values.min())
            max_value = float(values.max())
            if min_value == max_value:
                dimension_columns[index].metric(column, f"{min_value:g}")
                continue

            selected_range = dimension_columns[index].slider(
                f"{column} range",
                min_value,
                max_value,
                (min_value, max_value),
                key=f"rao_{column}_range",
            )
            dimension_filtered = dimension_filtered[
                dimension_filtered[column].between(selected_range[0], selected_range[1])
            ]

        condition_options = sorted(dimension_filtered[CONDITION_COLUMN].dropna().unique())
        selected_conditions = st.multiselect(
            "Loading condition",
            condition_options,
            default=[condition for condition in LOADING_CONDITIONS if condition in condition_options]
            or condition_options,
            key="rao_loading_condition",
        )
        if selected_conditions:
            dimension_filtered = dimension_filtered[
                dimension_filtered[CONDITION_COLUMN].isin(selected_conditions)
            ]

        t_values = dimension_filtered[DRAFT_COLUMN].dropna()
        if not t_values.empty:
            t_min, t_max = float(t_values.min()), float(t_values.max())
            if t_min != t_max:
                t_range = st.slider(
                    "Draft T range",
                    t_min,
                    t_max,
                    (t_min, t_max),
                    key="rao_t_range",
                )
                dimension_filtered = dimension_filtered[
                    dimension_filtered[DRAFT_COLUMN].between(t_range[0], t_range[1])
                ]

    if dimension_filtered.empty:
        st.warning("No RAO rows match the selected geometry and loading filters.")
        return

    left, right = st.columns([1, 2])
    rao_types = sorted(dimension_filtered["rao_type"].unique())

    selected_type = left.selectbox("RAO type", rao_types)
    available_dofs = sorted(
        dimension_filtered.loc[dimension_filtered["rao_type"] == selected_type, "dof"].unique()
    )
    selected_dofs = right.multiselect("DOF", available_dofs, default=available_dofs[:3])

    base_filtered = dimension_filtered[
        (dimension_filtered["rao_type"] == selected_type)
        & dimension_filtered["dof"].isin(selected_dofs)
    ].copy()
    if base_filtered.empty:
        st.warning("No RAO rows match the selected RAO type and DOF.")
        return

    st.markdown("#### Case Selection")
    selection_mode = st.radio(
        "Selection method",
        ["Geometry sweep", "Manual case selection"],
        horizontal=True,
        help="Use Geometry sweep for cases such as fixing B and D while comparing all L values.",
    )

    if selection_mode == "Geometry sweep":
        sweep_column = st.selectbox(
            "Vary geometry",
            GEOMETRY_COLUMNS,
            index=0,
            help="Example: choose L, then fix B and D to compare RAO changes by L.",
        )
        case_filter = base_filtered.copy()
        fixed_columns = [column for column in GEOMETRY_COLUMNS if column != sweep_column]
        fixed_widgets = st.columns(len(fixed_columns))
        for index, column in enumerate(fixed_columns):
            options = sorted_unique_values(base_filtered, column)
            default = options[:1]
            fixed_key = f"rao_fix_{column}"
            st.session_state[fixed_key] = [
                value for value in st.session_state.get(fixed_key, default) if value in options
            ]
            selected_values = fixed_widgets[index].multiselect(
                f"Fix {column}",
                options,
                default=default,
                format_func=format_number,
                key=fixed_key,
            )
            if selected_values:
                case_filter = case_filter[case_filter[column].isin(selected_values)]

        sweep_options = sorted_unique_values(case_filter, sweep_column)
        sweep_key = f"rao_sweep_{sweep_column}"
        st.session_state[sweep_key] = [
            value for value in st.session_state.get(sweep_key, sweep_options) if value in sweep_options
        ]
        selected_sweep_values = st.multiselect(
            f"{sweep_column} values",
            sweep_options,
            default=sweep_options,
            format_func=format_number,
            key=sweep_key,
        )
        if selected_sweep_values:
            case_filter = case_filter[case_filter[sweep_column].isin(selected_sweep_values)]
        else:
            case_filter = case_filter.iloc[0:0]

        selected_cases = sorted(case_filter["case_name"].unique())
        st.caption(
            f"{len(selected_cases)} cases selected. "
            f"Current sweep: {sweep_column}, fixed: {', '.join(fixed_columns)}."
        )
    else:
        case_names = sorted(base_filtered["case_name"].unique())
        manual_key = "rao_manual_cases"
        default_cases = case_names[: min(5, len(case_names))]
        st.session_state[manual_key] = [
            case for case in st.session_state.get(manual_key, default_cases) if case in case_names
        ]
        button_left, button_right, _spacer = st.columns([1, 1, 3])
        if button_left.button("Select all visible cases"):
            st.session_state[manual_key] = case_names
        if button_right.button("Clear cases"):
            st.session_state[manual_key] = []
        selected_cases = st.multiselect(
            "Case",
            case_names,
            key=manual_key,
            help="Visible cases already reflect geometry, loading condition, RAO type, and DOF filters.",
        )

    filtered = base_filtered[
        base_filtered["case_name"].isin(selected_cases)
    ].copy()

    if filtered.empty:
        st.warning("No RAO rows match the selected filters.")
        return

    case_summary = (
        filtered[["case_name"] + CASE_COLUMNS]
        .drop_duplicates()
        .sort_values(GEOMETRY_COLUMNS + [CONDITION_COLUMN, DRAFT_COLUMN])
    )
    st.markdown("#### Selected Cases")
    st.dataframe(case_summary, use_container_width=True, hide_index=True)

    st.markdown("#### Peak RAO by Geometry")
    peak_index = filtered.groupby(["case_name", "dof"])["amplitude"].idxmax()
    peak_summary = (
        filtered.loc[peak_index, ["case_name"] + CASE_COLUMNS + ["dof", "frequency", "amplitude"]]
        .rename(columns={"frequency": "peak_frequency", "amplitude": "peak_amplitude"})
        .sort_values(GEOMETRY_COLUMNS + [CONDITION_COLUMN, "dof"])
    )
    peak_columns = st.columns(3)
    for index, x_column in enumerate(GEOMETRY_COLUMNS):
        fig = px.scatter(
            peak_summary,
            x=x_column,
            y="peak_amplitude",
            color=CONDITION_COLUMN,
            facet_col="dof",
            symbol="case_name",
            hover_data=["case_name", "peak_frequency"] + CASE_COLUMNS,
            title=f"{x_column} vs peak RAO amplitude",
            template="plotly_white",
        )
        fig.update_layout(height=390)
        with peak_columns[index]:
            st.plotly_chart(fig, use_container_width=True)

    filtered["series"] = (
        filtered["case_name"] + " / " + filtered[CONDITION_COLUMN] + " / " + filtered["dof"]
    )
    fig = px.line(
        filtered,
        x="frequency",
        y="amplitude",
        color="series",
        markers=True,
        hover_data=CASE_COLUMNS,
        title="Frequency vs RAO amplitude",
        template="plotly_white",
    )
    fig.update_layout(xaxis_title="Frequency", yaxis_title="Amplitude")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Phase plot"):
        phase_fig = px.line(
            filtered,
            x="frequency",
            y="phase_deg",
            color="series",
            markers=True,
            hover_data=CASE_COLUMNS,
            title="Frequency vs phase",
            template="plotly_white",
        )
        phase_fig.update_layout(xaxis_title="Frequency", yaxis_title="Phase [deg]")
        st.plotly_chart(phase_fig, use_container_width=True)

    st.dataframe(filtered.drop(columns=["series"]), use_container_width=True, hide_index=True)


def show_wave_iform_tab():
    st.subheader("Wave Scatter IFORM")

    controls, output = st.columns([1, 2])
    with controls:
        scatter_file = st.file_uploader(
            "Wave scatter CSV/XLSX",
            type=["csv", "xlsx"],
            key="wave_scatter_upload",
        )
        return_period = st.number_input(
            "Return period [year]",
            min_value=0.1,
            value=100.0,
            step=10.0,
        )
        duration_hours = st.number_input(
            "Sea-state duration [hour]",
            min_value=0.1,
            value=3.0,
            step=0.5,
        )
        n_points = st.slider("Contour points", 16, 721, 181, 5)

    try:
        if scatter_file is not None:
            raw_scatter = read_uploaded_file(scatter_file)
        else:
            sample_path = Path("data/wave_scatter_sample.csv")
            raw_scatter = pd.read_csv(sample_path)
            controls.caption(f"Using sample: {sample_path}")

        scatter = parse_wave_scatter(raw_scatter)
        contour = compute_iform_contour(
            scatter,
            return_period_years=return_period,
            duration_hours=duration_hours,
            n_points=n_points,
        )
        design_waves = extract_design_waves(contour, design_duration_hours=duration_hours)
    except Exception as exc:
        st.error(str(exc))
        return

    beta = float(contour["beta"].iloc[0])
    target_probability = float(contour["target_exceedance_probability"].iloc[0])
    c1, c2, c3, c4 = output.columns(4)
    c1.metric("Scatter cells", len(scatter))
    c2.metric("Beta", f"{beta:.3f}")
    c3.metric("Max contour Hs", f"{contour['Hs'].max():.2f} m")
    c4.metric("Target p", f"{target_probability:.2e}")

    matrix = scatter_probability_matrix(scatter)
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=[float(value) for value in matrix.columns],
            y=[float(value) for value in matrix.index],
            z=matrix.values,
            colorscale="Blues",
            colorbar={"title": "Probability"},
            hovertemplate="Tp=%{x:.2f}s<br>Hs=%{y:.2f}m<br>p=%{z:.4%}<extra></extra>",
            name="scatter",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=contour["Tp"],
            y=contour["Hs"],
            mode="lines",
            name="IFORM contour",
            line={"color": "#c2410c", "width": 3},
            hovertemplate="Tp=%{x:.2f}s<br>Hs=%{y:.2f}m<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=design_waves["Tp"],
            y=design_waves["Hs"],
            mode="markers+text",
            text=design_waves["criterion"],
            textposition="top center",
            name="Design wave",
            marker={"color": "#0f766e", "size": 10, "line": {"color": "white", "width": 1}},
            hovertemplate=(
                "%{text}<br>Tp=%{x:.2f}s<br>Hs=%{y:.2f}m"
                "<br>Hdesign=%{customdata[0]:.2f}m<extra></extra>"
            ),
            customdata=design_waves[["H_design"]],
        )
    )
    fig.update_layout(
        title="Wave scatter and IFORM contour",
        xaxis_title="Tp [s]",
        yaxis_title="Hs [m]",
        template="plotly_white",
        height=620,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Design Waves")
    st.dataframe(
        design_waves.round(
            {
                "Hs": 3,
                "Tp": 3,
                "H_design": 3,
                "T_design": 3,
                "Hmax_MPM": 3,
                "Tz_estimated": 3,
                "N_waves": 1,
                "steepness_Hs": 4,
                "steepness_Hdesign": 4,
                "L0": 2,
                "theta_deg": 1,
                "beta": 3,
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Parsed scatter and contour data"):
        st.dataframe(scatter, use_container_width=True, hide_index=True)
        st.dataframe(contour, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download contour CSV",
        contour.to_csv(index=False).encode("utf-8"),
        file_name="iform_contour.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download design waves CSV",
        design_waves.to_csv(index=False).encode("utf-8"),
        file_name="design_waves.csv",
        mime="text/csv",
    )


def show_sql_tab():
    st.subheader("Database Preview")
    table_name = st.selectbox("Table", ["design_results", "rao_data"])
    df = load_table(table_name)
    st.dataframe(df, use_container_width=True, hide_index=True)


def main():
    st.set_page_config(page_title="Ship Motion Dashboard", layout="wide")
    init_db()

    st.title("Ship Motion Dashboard")
    st.caption(
        "SQLite database for L/B/D geometry, Ballast/FullLoad loading condition, RAO, MPM, "
        "natural period, and topside acceleration."
    )

    with st.sidebar:
        st.header("Database")
        if st.button("Add sample data"):
            added = seed_sample_data()
            if added:
                st.success("Sample data added.")
                st.rerun()
            else:
                st.info("Data already exists. Clear data first if you want to reload samples.")

        confirm_clear = st.checkbox("Enable clear button")
        if st.button("Clear all data", disabled=not confirm_clear):
            clear_all_data()
            st.success("All rows deleted.")
            st.rerun()

    design_df = load_design_results()
    filtered_design_df = filter_design_data(design_df)

    tab_input, tab_review, tab_design, tab_corr, tab_rao, tab_wave, tab_sql = st.tabs(
        [
            "Data Input",
            "Engineering Review",
            "Design Results",
            "Correlation",
            "RAO",
            "Wave IFORM",
            "SQLite",
        ]
    )

    with tab_input:
        show_data_input_tab()
    with tab_review:
        show_engineering_review_tab(filtered_design_df)
    with tab_design:
        show_design_tab(filtered_design_df)
    with tab_corr:
        show_correlation_tab(filtered_design_df)
    with tab_rao:
        show_rao_tab()
    with tab_wave:
        show_wave_iform_tab()
    with tab_sql:
        show_sql_tab()


if __name__ == "__main__":
    main()
