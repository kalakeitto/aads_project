from collections import Counter, defaultdict
import random
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ---------- 1. Собственный MinHash + LSH для поиска похожих партий ----------

def moves_to_shingles(moves: List[str], k: int = 3) -> Set[str]:
    """Превращает список ходов в множество признаков (позиции дебюта + k-граммы)."""
    shingles = set()
    # Первые ходы партии с индексом позиции (чтобы e4 e5 не путалось с d4 e5)
    for i, m in enumerate(moves[:24]):
        shingles.add(f"p{i}:{m}")
    # k-граммы последовательных ходов
    if len(moves) >= k:
        for i in range(len(moves) - k + 1):
            shingles.add(" ".join(moves[i : i + k]))
    return shingles or {"empty"}


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a | b) else 0.0


class ChessLSHRecommender:
    def __init__(self, num_perm: int = 64, band_width: int = 4, prime: int = 1_000_003, seed: int = 42):
        self.num_perm = num_perm
        self.band_width = band_width
        self.prime = prime
        self.seed = seed
        self.coeffs = self._generate_coefficients(num_perm, prime, seed)
        self.token_to_id: Dict[str, int] = {}
        self.next_id = 1

        self.signatures: Dict[str, Tuple[int, ...]] = {}
        self.index: Dict[Tuple[int, Tuple[int, ...]], Set[str]] = defaultdict(set)
        self.game_shingles: Dict[str, Set[str]] = {}
        self.game_moves: Dict[str, List[str]] = {}
        self.game_meta: Dict[str, dict] = {}

    @staticmethod
    def _generate_coefficients(num_perm: int, prime: int, seed: int) -> List[Tuple[int, int]]:
        rng = random.Random(seed)
        coeffs, seen = [], set()
        while len(coeffs) < num_perm:
            pair = (rng.randrange(1, prime), rng.randrange(0, prime))
            if pair not in seen:
                seen.add(pair)
                coeffs.append(pair)
        return coeffs

    def _encode_tokens(self, tokens: Set[str]) -> List[int]:
        ids = []
        for t in tokens:
            tid = self.token_to_id.get(t)
            if tid is None:
                tid = self.next_id
                self.token_to_id[t] = tid
                self.next_id += 1
            ids.append(tid)
        return ids

    def _signature(self, ids: List[int]) -> Tuple[int, ...]:
        return tuple(
            min((a * val + b) % self.prime for val in ids)
            for a, b in self.coeffs
        )

    def _bands_of(self, sig: Tuple[int, ...]) -> List[Tuple[int, ...]]:
        return [sig[i : i + self.band_width] for i in range(0, len(sig), self.band_width)]

    def add_game(self, row: dict) -> None:
        gid = str(row["id"])
        moves = str(row["moves"]).split()
        if not moves:
            return
        shingles = moves_to_shingles(moves)
        ids = self._encode_tokens(shingles)
        sig = self._signature(ids)

        self.game_shingles[gid] = shingles
        self.game_moves[gid] = moves
        self.game_meta[gid] = {
            "id": gid,
            "winner": row.get("winner", "draw"),
            "victory_status": row.get("victory_status", ""),
            "turns": int(row.get("turns", len(moves))),
            "opening_name": row.get("opening_name", "Unknown"),
            "white_rating": int(row.get("white_rating", 1500)),
            "black_rating": int(row.get("black_rating", 1500)),
        }
        self.signatures[gid] = sig
        for band_idx, part in enumerate(self._bands_of(sig)):
            self.index[(band_idx, part)].add(gid)


# ---------- 2. Bootstrap для неопределённости среднего числа ходов ----------

def bootstrap_ci(values: np.ndarray, repeats: int = 1000, statistic=np.mean, seed: int = 42) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else 0.0
        return {"observed": round(val, 2), "ci_low": round(val, 2), "ci_high": round(val, 2), "n": int(len(arr))}

    rng = np.random.default_rng(seed)
    n = len(arr)
    results = np.empty(repeats, dtype=float)
    for i in range(repeats):
        sample = rng.choice(arr, size=n, replace=True)
        results[i] = statistic(sample)

    low, high = np.percentile(results, [2.5, 97.5])
    return {
        "observed": round(float(statistic(arr)), 2),
        "ci_low": round(float(low), 2),
        "ci_high": round(float(high), 2),
        "n": int(n),
    }


def compute_player_turns_bootstrap(df: pd.DataFrame) -> dict:
    white_g = df[["white_id", "turns"]].rename(columns={"white_id": "player_id"})
    black_g = df[["black_id", "turns"]].rename(columns={"black_id": "player_id"})
    player_turns = (
        pd.concat([white_g, black_g], ignore_index=True)
        .dropna(subset=["player_id", "turns"])
        .groupby("player_id")["turns"]
        .mean()
        .to_numpy(dtype=float)
    )
    return {
        "mean": bootstrap_ci(player_turns, repeats=1000, statistic=np.mean, seed=42),
        "median": bootstrap_ci(player_turns, repeats=1000, statistic=np.median, seed=42),
    }


# ---------- 3. Isolation Forest для поиска необычных партий ----------

FEATURES = ["turns", "game_duration_min", "mean_rating", "rating_gap", "opening_ply"]


class ChessAnomalyDetector:
    def __init__(self, n_estimators: int = 100, max_samples: int = 256, random_state: int = 42):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=1,
        )
        self.is_fitted = False

    @staticmethod
    def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        for col in ["turns", "created_at", "last_move_at", "white_rating", "black_rating", "opening_ply"]:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        work["game_duration_min"] = ((work["last_move_at"] - work["created_at"]) / 60_000).clip(lower=0)
        work["mean_rating"] = work[["white_rating", "black_rating"]].mean(axis=1)
        work["rating_gap"] = (work["white_rating"] - work["black_rating"]).abs()
        return work

    def fit_and_score(self, df: pd.DataFrame) -> pd.DataFrame:
        work = self.prepare_features(df)
        valid_mask = work[FEATURES].notna().all(axis=1)
        X = work.loc[valid_mask, FEATURES].astype(float)
        if len(X) < 2:
            work["anomaly_score"] = 0.0
            work["is_anomaly"] = False
            return work

        self.model.fit(X)
        self.is_fitted = True
        work["anomaly_score"] = 0.0
        work["is_anomaly"] = False
        work.loc[valid_mask, "anomaly_score"] = -self.model.score_samples(X)
        work.loc[valid_mask, "is_anomaly"] = self.model.predict(X) == -1
        return work