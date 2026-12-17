import os
import secrets
import string
import time
from typing import Optional

import pandas as pd

CSV_PATH = os.path.join("data", "games.csv")

def load_games_df() -> pd.DataFrame:
    return pd.read_csv(CSV_PATH)


def generate_game_id(length: int = 8) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def append_game_to_csv(
    white_id: str,
    white_rating: int,
    black_id: str,
    black_rating: int,
    moves: str,
    winner: str,
    victory_status: str,
    increment_code: str = "10+0",
    opening_name: str = "Custom Game",
    opening_eco: str = "A00",
    rated: bool = True,
) -> dict:
    moves_list = moves.strip().split()
    turns = len(moves_list)
    now_ms = float(int(time.time() * 1000))
    row = {
        "id": generate_game_id(),
        "rated": rated,
        "created_at": now_ms - turns * 5000,
        "last_move_at": now_ms,
        "turns": turns,
        "victory_status": victory_status,  # mate, resign, draw, outoftime
        "winner": winner,                  # white, black, draw
        "increment_code": increment_code,
        "white_id": white_id,
        "white_rating": white_rating,
        "black_id": black_id,
        "black_rating": black_rating,
        "moves": " ".join(moves_list),
        "opening_eco": opening_eco,
        "opening_name": opening_name,
        "opening_ply": min(turns, 4),
    }
    pd.DataFrame([row]).to_csv(CSV_PATH, mode="a", header=False, index=False)
    return row


def get_game_by_id(df: pd.DataFrame, game_id: str) -> Optional[dict]:
    match = df[df["id"].astype(str) == str(game_id)]
    if match.empty:
        return None
    row = match.iloc[0].to_dict()
    row["turns"] = int(row["turns"])
    row["white_rating"] = int(row["white_rating"])
    row["black_rating"] = int(row["black_rating"])
    row["opening_ply"] = int(row["opening_ply"])
    row["anomaly_score"] = round(float(row.get("anomaly_score", 0.0)), 3)
    return row