"""
main.py — Entry point for the F1 2026 replay system.

Single race:
    python main.py --gp Bahrain
    python main.py --gp 1 --save bahrain.mp4

Full season batch export:
    python main.py --all --save-dir ./replays/

List available rounds:
    python main.py --list
"""

import argparse
import os
import sys

import fastf1

import config
import data_loader
from animator import RaceAnimator


# ── Helpers ───────────────────────────────────────────────────────────────────

def list_season():
    """Print all races in the configured season."""
    data_loader.enable_cache()
    schedule = fastf1.get_event_schedule(config.YEAR, include_testing=False)
    print(f"\n{'Round':>5}  {'Name':<35} {'Date'}")
    print("-" * 60)
    for _, row in schedule.iterrows():
        print(
            f"{int(row['RoundNumber']):>5}  {row['EventName']:<35} "
            f"{str(row['EventDate'])[:10]}"
        )
    print()


def replay_single(gp: str | int, save_path: str | None = None):
    """Load and replay a single race."""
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


def replay_full_season(save_dir: str):
    """
    Batch-export replay for every race in the 2026 season.
    Skips races with no data yet.
    """
    data_loader.enable_cache()
    os.makedirs(save_dir, exist_ok=True)
    schedule = fastf1.get_event_schedule(config.YEAR, include_testing=False)

    for _, row in schedule.iterrows():
        rnd  = int(row["RoundNumber"])
        name = row["EventName"].replace(" ", "_")
        out  = os.path.join(save_dir, f"R{rnd:02d}_{name}.mp4")

        if os.path.exists(out):
            print(f"[main] Skipping round {rnd} — file exists: {out}")
            continue

        print(f"\n[main] ── Round {rnd}: {row['EventName']} ──")
        try:
            session = data_loader.load_session(rnd, "R")
            anim    = RaceAnimator(session)
            anim.save(out)
        except Exception as e:
            print(f"[main] WARNING: Skipped round {rnd} — {e}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description=f"F1 {config.YEAR} Race Replay System"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--gp",
        metavar="GP",
        help="Grand Prix name or round number (e.g. 'Bahrain' or '1')",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Batch-export the entire season",
    )
    group.add_argument(
        "--list",
        action="store_true",
        help="List all rounds in the season",
    )

    parser.add_argument(
        "--save",
        metavar="PATH",
        default=None,
        help="Save animation to file (e.g. bahrain.mp4 or bahrain.gif)",
    )
    parser.add_argument(
        "--save-dir",
        metavar="DIR",
        default="./replays",
        help="Output directory for --all (default: ./replays)",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=config.FRAME_STEP_S,
        help=f"Frame time step in seconds (default: {config.FRAME_STEP_S})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=config.FPS,
        help=f"Playback FPS (default: {config.FPS})",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Override config from CLI
    config.FRAME_STEP_S = args.step
    config.FPS          = args.fps

    if args.list:
        list_season()

    elif args.all:
        replay_full_season(args.save_dir)

    else:
        # Try to parse gp as int (round number) if possible
        try:
            gp = int(args.gp)
        except (ValueError, TypeError):
            gp = args.gp
        replay_single(gp, save_path=args.save)


if __name__ == "__main__":
    main()
