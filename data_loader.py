"""
data_loader.py — Loads FastF1 session data and synchronizes
all drivers' X/Y positions onto a common time axis.
"""

import fastf1
import numpy as np
import pandas as pd

import config


def enable_cache():
    """Enable FastF1 cache to avoid redundant downloads."""
    import os
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(config.CACHE_DIR)


def load_session(gp: str | int, session_type: str = "R") -> fastf1.core.Session:
    """
    Load a FastF1 session.

    Args:
        gp:           Grand Prix name (e.g. 'Bahrain') or round number.
        session_type: 'R' = Race, 'Q' = Qualifying, 'S' = Sprint, etc.

    Returns:
        Loaded FastF1 Session object.
    """
    enable_cache()
    session = fastf1.get_session(config.YEAR, gp, session_type)
    # Load position data + laps
    session.load(telemetry=False, weather=False, messages=False, laps=True)
    return session


def get_driver_meta(session: fastf1.core.Session) -> dict[str, dict]:
    """
    Build a metadata dict keyed by driver number (str).

    Returns:
        {
          '1': {'abbr': 'VER', 'team': 'Red Bull Racing', 'color': '#3671C6'},
          ...
        }
    """
    meta = {}
    for _, row in session.results.iterrows():
        drv_num = str(row["DriverNumber"])
        team    = row["TeamName"]
        meta[drv_num] = {
            "abbr":  row["Abbreviation"],
            "team":  team,
            "color": config.TEAM_COLORS.get(team, config.DEFAULT_COLOR),
        }
    return meta


def _load_pos_data(session: fastf1.core.Session) -> dict[str, pd.DataFrame]:
    """
    Pull raw position data per driver from session.pos_data.
    Filters to only 'OnTrack' status rows.

    Returns:
        { driver_number_str: DataFrame(SessionTime, X, Y) }
    """
    raw = {}
    for drv_num, df in session.pos_data.items():
        on_track = df[df["Status"] == "OnTrack"].copy()
        if on_track.empty:
            continue
        on_track = on_track[["SessionTime", "X", "Y"]].dropna()
        # Convert SessionTime to float seconds
        on_track["t"] = on_track["SessionTime"].dt.total_seconds()
        on_track = on_track.sort_values("t").reset_index(drop=True)
        raw[str(drv_num)] = on_track
    return raw


def build_synchronized_positions(
    session: fastf1.core.Session,
    frame_step: float = config.FRAME_STEP_S,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Interpolate every driver's (X, Y) onto a shared time grid.

    Args:
        session:    Loaded FastF1 session.
        frame_step: Time resolution in seconds (e.g. 0.5 → 2 frames/sec of race time).

    Returns:
        time_axis  : 1-D array of shape (N,)  — seconds from session start
        positions  : { driver_num: ndarray of shape (N, 2) }  — (X, Y) per frame
    """
    raw = _load_pos_data(session)
    if not raw:
        raise ValueError("No position data found for this session.")

    # Common time grid spanning all drivers' data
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


def get_lap_times(session: fastf1.core.Session) -> dict[str, list[float]]:
    """
    Return cumulative lap start times (in session seconds) per driver,
    useful for overlaying lap markers on the animation.

    Returns:
        { driver_num: [t_lap1_start, t_lap2_start, ...] }
    """
    lap_times: dict[str, list[float]] = {}
    for drv_num in session.laps["DriverNumber"].unique():
        drv_laps = session.laps[session.laps["DriverNumber"] == drv_num]
        starts = (
            drv_laps["LapStartDate"] - session.session_start_date
        ).dt.total_seconds().dropna().tolist()
        lap_times[str(drv_num)] = sorted(starts)
    return lap_times
