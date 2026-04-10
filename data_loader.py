"""
data_loader.py — Loads FastF1 session data, driver positions,
tyre compounds, track status (SC), and lap counts.
"""

import fastf1
import numpy as np
import pandas as pd

import config


def enable_cache():
    import os
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(config.CACHE_DIR)


def load_session(gp: str | int, session_type: str = "R") -> fastf1.core.Session:
    enable_cache()
    session = fastf1.get_session(config.YEAR, gp, session_type)
    session.load(telemetry=True, weather=False, messages=False, laps=True)
    return session


def get_driver_meta(session: fastf1.core.Session) -> dict[str, dict]:
    meta = {}
    for _, row in session.results.iterrows():
        drv_num = str(row["DriverNumber"])
        team    = row["TeamName"]
        meta[drv_num] = {
            "abbr":     row["Abbreviation"],
            "team":     team,
            "color":    config.TEAM_COLORS.get(team, config.DEFAULT_COLOR),
            "position": int(row["Position"]) if not pd.isna(row.get("Position", float("nan"))) else 99,
        }
    return meta


def _load_pos_data(session: fastf1.core.Session) -> dict[str, pd.DataFrame]:
    raw = {}
    for drv_num, df in session.pos_data.items():
        on_track = df[df["Status"] == "OnTrack"].copy()
        if on_track.empty:
            continue
        on_track = on_track[["SessionTime", "X", "Y"]].dropna()
        on_track["t"] = on_track["SessionTime"].dt.total_seconds()
        on_track = on_track.sort_values("t").reset_index(drop=True)
        raw[str(drv_num)] = on_track
    return raw


def build_synchronized_positions(
    session: fastf1.core.Session,
    frame_step: float = config.FRAME_STEP_S,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw = _load_pos_data(session)
    if not raw:
        raise ValueError("No position data found for this session.")

    t_min = min(df["t"].iloc[0]  for df in raw.values())
    t_max = max(df["t"].iloc[-1] for df in raw.values())
    time_axis = np.arange(t_min, t_max, frame_step)

    positions: dict[str, np.ndarray] = {}
    for drv_num, df in raw.items():
        t = df["t"].values
        x = df["X"].values
        y = df["Y"].values
        xi = np.interp(time_axis, t, x, left=np.nan, right=np.nan)
        yi = np.interp(time_axis, t, y, left=np.nan, right=np.nan)
        positions[drv_num] = np.column_stack([xi, yi])

    return time_axis, positions


def build_lap_info(
    session: fastf1.core.Session,
    time_axis: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Returns per-driver arrays (length = len(time_axis)):
        lap_number[drv]  : int array — current lap at each frame
        tyre[drv]        : str array — tyre compound at each frame
        retired[drv]     : bool array — is driver retired at each frame
    """
    laps = session.laps
    n = len(time_axis)

    lap_number: dict[str, np.ndarray] = {}
    tyre:       dict[str, np.ndarray] = {}
    retired:    dict[str, np.ndarray] = {}

    for drv_num in laps["DriverNumber"].unique():
        drv_str  = str(drv_num)
        drv_laps = laps[laps["DriverNumber"] == drv_num].copy()
        drv_laps = drv_laps.sort_values("LapNumber").reset_index(drop=True)

        lap_arr   = np.ones(n, dtype=int)
        tyre_arr  = np.full(n, "UNKNOWN", dtype=object)
        ret_arr   = np.zeros(n, dtype=bool)

        for _, row in drv_laps.iterrows():
            try:
                lap_start = (row["LapStartDate"] - session.session_start_date).total_seconds()
                lap_end   = lap_start + (row["LapTime"].total_seconds() if pd.notna(row.get("LapTime")) else 0)
            except Exception:
                continue

            mask = (time_axis >= lap_start) & (time_axis < lap_end + 1)
            compound = str(row.get("Compound", "UNKNOWN")).upper()
            if compound == "NAN" or not compound:
                compound = "UNKNOWN"
            lap_arr[mask]  = int(row["LapNumber"])
            tyre_arr[mask] = compound

        # Mark as retired after last known position
        drv_pos_data = session.pos_data.get(drv_num)
        if drv_pos_data is not None:
            last_t = drv_pos_data["SessionTime"].dt.total_seconds().max()
            ret_arr[time_axis > last_t + 10] = True

        lap_number[drv_str] = lap_arr
        tyre[drv_str]       = tyre_arr
        retired[drv_str]    = ret_arr

    return lap_number, tyre, retired


def build_track_status(
    session: fastf1.core.Session,
    time_axis: np.ndarray,
) -> np.ndarray:
    """
    Returns an array of track status codes (str) for each frame.
    Status '4' = Safety Car, '5' = VSC, '1' = clear.
    """
    try:
        ts = session.track_status
        ts = ts.copy()
        ts["t"] = ts["Time"].dt.total_seconds()
        ts = ts.sort_values("t").reset_index(drop=True)
    except Exception:
        return np.full(len(time_axis), "1", dtype=object)

    status_arr = np.full(len(time_axis), "1", dtype=object)
    for i in range(len(ts)):
        t_start = ts.iloc[i]["t"]
        t_end   = ts.iloc[i + 1]["t"] if i + 1 < len(ts) else time_axis[-1]
        mask = (time_axis >= t_start) & (time_axis < t_end)
        status_arr[mask] = str(ts.iloc[i]["Status"])

    return status_arr


def build_positions_ranking(
    session: fastf1.core.Session,
    time_axis: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Returns dict[drv] -> int array of race position at each frame.
    """
    laps = session.laps
    n = len(time_axis)
    drivers = [str(d) for d in laps["DriverNumber"].unique()]
    pos_dict = {d: np.full(n, 20, dtype=int) for d in drivers}

    # Use lap-by-lap position
    for drv_num in laps["DriverNumber"].unique():
        drv_str  = str(drv_num)
        drv_laps = laps[laps["DriverNumber"] == drv_num].copy()
        drv_laps = drv_laps.sort_values("LapNumber").reset_index(drop=True)
        for _, row in drv_laps.iterrows():
            try:
                lap_start = (row["LapStartDate"] - session.session_start_date).total_seconds()
                lap_end   = lap_start + (row["LapTime"].total_seconds() if pd.notna(row.get("LapTime")) else 60)
            except Exception:
                continue
            pos = row.get("Position")
            if pd.notna(pos):
                mask = (time_axis >= lap_start) & (time_axis < lap_end + 1)
                pos_dict[drv_str][mask] = int(pos)

    return pos_dict


def get_telemetry(session: fastf1.core.Session, drv_num: str, time_axis: np.ndarray):
    """
    Returns speed, gear, drs arrays aligned to time_axis for a driver.
    """
    try:
        drv_laps = session.laps[session.laps["DriverNumber"] == drv_num]
        tel_list = []
        for _, lap in drv_laps.iterrows():
            try:
                t = lap.get_telemetry()
                t["t"] = t["SessionTime"].dt.total_seconds()
                tel_list.append(t[["t", "Speed", "nGear", "DRS"]])
            except Exception:
                pass
        if not tel_list:
            raise ValueError
        tel = pd.concat(tel_list).sort_values("t").drop_duplicates("t")
        t_arr     = tel["t"].values
        speed_arr = np.interp(time_axis, t_arr, tel["Speed"].values, left=np.nan, right=np.nan)
        gear_arr  = np.interp(time_axis, t_arr, tel["nGear"].values, left=np.nan, right=np.nan)
        drs_arr   = np.interp(time_axis, t_arr, tel["DRS"].values,   left=np.nan, right=np.nan)
        return speed_arr, gear_arr, drs_arr
    except Exception:
        nan = np.full(len(time_axis), np.nan)
        return nan, nan, nan
