"""
Persistent leaderboard stored as JSON.
"""
import json, os, time
from dataclasses import dataclass, field
from typing import Dict, List

LEADERBOARD_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "leaderboard.json")


@dataclass
class LeaderboardEntry:
    player_name: str
    best_streak: int
    total_points: int
    rounds_played: int
    avg_brier: float
    timestamp: float = field(default_factory=time.time)


def load_leaderboard() -> List[Dict]:
    try:
        with open(LEADERBOARD_PATH, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_entry(entry: LeaderboardEntry):
    board = load_leaderboard()
    board.append({
        "player_name": entry.player_name,
        "best_streak": entry.best_streak,
        "total_points": entry.total_points,
        "rounds_played": entry.rounds_played,
        "avg_brier": round(entry.avg_brier, 3),
        "timestamp": entry.timestamp,
    })
    board.sort(key=lambda x: (-x["best_streak"], -x["total_points"]))
    board = board[:50]
    os.makedirs(os.path.dirname(LEADERBOARD_PATH), exist_ok=True)
    with open(LEADERBOARD_PATH, "w") as f:
        json.dump(board, f, indent=2)


def clear_leaderboard():
    if os.path.exists(LEADERBOARD_PATH):
        os.remove(LEADERBOARD_PATH)
