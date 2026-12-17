from collections import Counter, defaultdict
import random
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# =====================================================================
# 0. Собственный HashMap
# =====================================================================

class ChessHashMap:

    def __init__(self, initial_capacity: int = 64, load_factor_threshold: float = 0.75):
        self.capacity = max(8, initial_capacity)
        self.load_factor_threshold = load_factor_threshold
        self.size = 0
        self.buckets: List[List[Tuple[Any, Any]]] = [[] for _ in range(self.capacity)]

    def _hash(self, key: Any) -> int:
        return hash(key) % self.capacity

    def _rehash(self) -> None:
        old_buckets = self.buckets
        self.capacity *= 2
        self.size = 0
        self.buckets = [[] for _ in range(self.capacity)]
        for bucket in old_buckets:
            for k, v in bucket:
                self.put(k, v)

    def put(self, key: Any, value: Any) -> None:
        idx = self._hash(key)
        bucket = self.buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1
        if (self.size / self.capacity) > self.load_factor_threshold:
            self._rehash()

    def get(self, key: Any, default: Any = None) -> Any:
        idx = self._hash(key)
        for k, v in self.buckets[idx]:
            if k == key:
                return v
        return default

    def append_to_list(self, key: Any, item: Any) -> None:
        current = self.get(key, None)
        if current is None:
            self.put(key, [item])
        else:
            current.append(item)


# =====================================================================
# 1. Binary Search
# =====================================================================

def lower_bound(arr: List[float], target: float) -> int:
    """Первый индекс i, где arr[i] >= target. Сложность: O(log N)."""
    left, right = 0, len(arr)
    while left < right:
        mid = (left + right) // 2
        if arr[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left


def upper_bound(arr: List[float], target: float) -> int:
    """Первый индекс i, где arr[i] > target. Сложность: O(log N)."""
    left, right = 0, len(arr)
    while left < right:
        mid = (left + right) // 2
        if arr[mid] <= target:
            left = mid + 1
        else:
            right = mid
    return left


def find_games_in_turns_range(
    sorted_turns: List[int],
    sorted_game_ids: List[str],
    min_turns: int,
    max_turns: int,
    limit: int = 20,
) -> List[str]:
    """Находит ID партий с числом ходов в [min_turns, max_turns] за O(log N)."""
    if not sorted_turns or min_turns > max_turns:
        return []
    lo = lower_bound([float(x) for x in sorted_turns], float(min_turns))
    hi = upper_bound([float(x) for x in sorted_turns], float(max_turns))
    return sorted_game_ids[lo:hi][:limit]


# =====================================================================
# 2. Segment Tree
# =====================================================================

class ChessSegmentTree:
    """Дерево отрезков по индексу длины партии (0..max_turns)."""

    def __init__(self, max_turns: int = 250):
        self.max_turns = max(10, max_turns)
        self.n = self.max_turns + 1
        self.tree: List[Dict[str, float]] = [self._empty_node() for _ in range(4 * self.n)]

    @staticmethod
    def _empty_node() -> Dict[str, float]:
        return {"count": 0.0, "rating_sum": 0.0, "white_wins": 0.0, "black_wins": 0.0}

    @staticmethod
    def _merge(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
        return {
            "count": a["count"] + b["count"],
            "rating_sum": a["rating_sum"] + b["rating_sum"],
            "white_wins": a["white_wins"] + b["white_wins"],
            "black_wins": a["black_wins"] + b["black_wins"],
        }

    def add_game(self, turns: int, mean_rating: float, winner: str) -> None:
        idx = max(0, min(self.max_turns, int(turns)))
        delta = {
            "count": 1.0,
            "rating_sum": float(mean_rating),
            "white_wins": 1.0 if winner == "white" else 0.0,
            "black_wins": 1.0 if winner == "black" else 0.0,
        }
        self._update(1, 0, self.n - 1, idx, delta)

    def _update(self, node: int, start: int, end: int, idx: int, delta: Dict[str, float]) -> None:
        self.tree[node] = self._merge(self.tree[node], delta)
        if start == end:
            return
        mid = (start + end) // 2
        if idx <= mid:
            self._update(2 * node, start, mid, idx, delta)
        else:
            self._update(2 * node + 1, mid + 1, end, idx, delta)

    def query_range(self, left_turns: int, right_turns: int) -> Dict[str, Any]:
        l = max(0, min(self.max_turns, int(left_turns)))
        r = max(0, min(self.max_turns, int(right_turns)))
        if l > r:
            l, r = r, l
        res = self._query(1, 0, self.n - 1, l, r)
        cnt = int(res["count"])
        avg_rating = round(res["rating_sum"] / cnt, 1) if cnt > 0 else 0.0
        white_wr = round((res["white_wins"] / cnt) * 100, 1) if cnt > 0 else 0.0
        black_wr = round((res["black_wins"] / cnt) * 100, 1) if cnt > 0 else 0.0
        return {
            "turns_from": l,
            "turns_to": r,
            "games_count": cnt,
            "avg_rating": avg_rating,
            "white_win_rate": white_wr,
            "black_win_rate": black_wr,
        }

    def _query(self, node: int, start: int, end: int, l: int, r: int) -> Dict[str, float]:
        if r < start or end < l:
            return self._empty_node()
        if l <= start and end <= r:
            return self.tree[node]
        mid = (start + end) // 2
        return self._merge(
            self._query(2 * node, start, mid, l, r),
            self._query(2 * node + 1, mid + 1, end, l, r),
        )


# =====================================================================
# 3. MinHash + LSH
# =====================================================================

def moves_to_shingles(moves: List[str], k: int = 3) -> Set[str]:
    shingles = set()
    for i, m in enumerate(moves[:24]):
        shingles.add(f"p{i}:{m}")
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

    def fit_dataframe(self, df: pd.DataFrame, max_games: int = 5000) -> None:
        subset = df.drop_duplicates(subset="id", keep="first").head(max_games)
        for _, row in subset.iterrows():
            self.add_game(row.to_dict())

    def find_similar_and_recommend(self, current_moves: List[str], top_k: int = 8) -> dict:
        ply = len(current_moves)
        if ply == 0:
            first_moves = Counter(m[0] for m in self.game_moves.values() if m)
            recs = [
                {"move": mv, "count": cnt, "win_rate": 50.0}
                for mv, cnt in first_moves.most_common(5)
            ]
            return {"similar_games": [], "recommendations": recs}

        q_shingles = moves_to_shingles(current_moves)
        q_ids = self._encode_tokens(q_shingles)
        q_sig = self._signature(q_ids)

        candidates = set()
        for band_idx, part in enumerate(self._bands_of(q_sig)):
            candidates.update(self.index.get((band_idx, part), set()))

        scored = [(jaccard(q_shingles, self.game_shingles[gid]), gid) for gid in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)

        if len(scored) < 3:
            seen_gids = {gid for _, gid in scored}
            for gid, gm in self.game_moves.items():
                if gid in seen_gids:
                    continue
                if len(gm) > ply and gm[:ply] == current_moves:
                    scored.append((1.0, gid))
                    if len(scored) >= 30:
                        break
            scored.sort(key=lambda x: x[0], reverse=True)

        move_stats: Dict[str, dict] = defaultdict(lambda: {"count": 0, "wins": 0, "draws": 0})
        turn_color = "white" if ply % 2 == 0 else "black"

        for _, gid in scored[:40]:
            gm = self.game_moves[gid]
            if len(gm) <= ply:
                continue
            next_mv = gm[ply]
            winner = self.game_meta[gid]["winner"]
            move_stats[next_mv]["count"] += 1
            if winner == turn_color:
                move_stats[next_mv]["wins"] += 1
            elif winner == "draw":
                move_stats[next_mv]["draws"] += 1

        recommendations = []
        for mv, st in move_stats.items():
            wr = (st["wins"] + 0.5 * st["draws"]) / st["count"]
            recommendations.append({
                "move": mv,
                "count": st["count"],
                "win_rate": round(wr * 100, 1),
            })
        recommendations.sort(key=lambda x: (x["count"], x["win_rate"]), reverse=True)

        similar_games = []
        for sim, gid in scored[:top_k]:
            meta = dict(self.game_meta[gid])
            meta["similarity"] = round(sim * 100, 1)
            similar_games.append(meta)

        return {
            "similar_games": similar_games,
            "recommendations": recommendations[:6],
        }


# =====================================================================
# 4. Bootstrap + Isolation Forest
# =====================================================================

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
        work["anomaly_score"] = 0.0
        work["is_anomaly"] = False
        work.loc[valid_mask, "anomaly_score"] = -self.model.score_samples(X)
        work.loc[valid_mask, "is_anomaly"] = self.model.predict(X) == -1
        return work
