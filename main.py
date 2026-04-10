"""
main.py — Entry point for the F1 Race Replay System.

Interactive (GUI selector):
    python main.py

Direct launch:
    python main.py --year 2024 --gp Bahrain
    python main.py --year 2023 --gp 1

List rounds:
    python main.py --year 2024 --list
"""

import argparse
import sys

import fastf1

import config
import data_loader
from animator import RaceAnimator


# ── Helpers ────────────────────────────────────────────────────────────────────

def list_season(year: int):
    config.YEAR = year
    data_loader.enable_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    print(f"\n  {'Round':>5}  {'Name':<35} {'Date'}")
    print("  " + "-" * 58)
    for _, row in schedule.iterrows():
        print(
            f"  {int(row['RoundNumber']):>5}  {row['EventName']:<35} "
            f"{str(row['EventDate'])[:10]}"
        )
    print()


def replay_single(gp: str | int, save_path: str | None = None):
    print(f"\n[main] Loading {config.YEAR} — {gp} — Race …")
    try:
        session = data_loader.load_session(gp, "R")
    except Exception as e:
        print(f"[main] ERROR: Could not load session — {e}")
        sys.exit(1)

    anim = RaceAnimator(session)
    if save_path:
        anim.save(save_path)
    else:
        anim.show()


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="F1 Race Replay System")
    parser.add_argument("--year", type=int, default=None, help="Season year (e.g. 2024)")
    parser.add_argument("--gp",   metavar="GP", default=None,
                        help="Grand Prix name or round number (e.g. 'Bahrain' or '1')")
    parser.add_argument("--list", action="store_true", help="List all rounds for --year")
    parser.add_argument("--save", metavar="PATH", default=None, help="Save to file")
    parser.add_argument("--step", type=float, default=config.FRAME_STEP_S)
    parser.add_argument("--fps",  type=int,   default=config.FPS)
    return parser.parse_args()


def main():
    args = parse_args()
    config.FRAME_STEP_S = args.step
    config.FPS          = args.fps

    # ── List mode ──────────────────────────────────────────────────────────────
    if args.list:
        year = args.year or 2024
        list_season(year)
        return

    # ── Direct CLI launch ──────────────────────────────────────────────────────
    if args.year and args.gp:
        config.YEAR = args.year
        try:
            gp = int(args.gp)
        except (ValueError, TypeError):
            gp = args.gp
        replay_single(gp, save_path=args.save)
        return

    # ── Interactive GUI selector ───────────────────────────────────────────────
    print("[main] Launching race selector …")
    from race_selector import pick_race
    result = pick_race()

    if result is None:
        print("[main] No race selected. Exiting.")
        return

    year, rnd = result
    config.YEAR = year
    replay_single(rnd, save_path=args.save)


if __name__ == "__main__":
    main()
