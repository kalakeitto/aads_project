from contextlib import asynccontextmanager
import random
from typing import List, Optional

from fastapi import Depends, FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.algorithms import (
    ChessAnomalyDetector,
    ChessHashMap,
    ChessLSHRecommender,
    ChessSegmentTree,
    compute_player_turns_bootstrap,
    find_games_in_turns_range,
)
from app.auth import (
    create_access_token,
    create_user,
    get_current_user,
    get_current_user_optional,
    get_user,
    init_db,
    verify_password,
)
from app.chess_service import append_game_to_csv, get_game_by_id, load_games_df

STATE = {
    "df": None,
    "lsh": None,
    "detector": None,
    "bootstrap": None,
    "opening_map": None,
    "seg_tree": None,
    "sorted_turns": [],
    "sorted_game_ids": [],
}


def rebuild_sorted_turns_index(df) -> None:
    sub = df[["id", "turns"]].dropna(subset=["turns"]).copy()
    sub["turns_int"] = sub["turns"].astype(int)
    sub = sub.sort_values("turns_int", kind="mergesort")
    STATE["sorted_turns"] = sub["turns_int"].tolist()
    STATE["sorted_game_ids"] = sub["id"].astype(str).tolist()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    df = load_games_df()

    detector = ChessAnomalyDetector()
    scored_df = detector.fit_and_score(df)

    lsh = ChessLSHRecommender(num_perm=64, band_width=4)
    lsh.fit_dataframe(scored_df, max_games=5000)

    opening_map = ChessHashMap(initial_capacity=256)
    seg_tree = ChessSegmentTree(max_turns=250)

    for _, row in scored_df.iterrows():
        gid = str(row["id"])
        opening = str(row.get("opening_name", "Unknown"))
        opening_map.append_to_list(opening, gid)
        seg_tree.add_game(
            turns=int(row.get("turns", 0)),
            mean_rating=float(row.get("mean_rating", 1500.0)),
            winner=str(row.get("winner", "draw")),
        )

    STATE["df"] = scored_df
    STATE["lsh"] = lsh
    STATE["detector"] = detector
    STATE["bootstrap"] = compute_player_turns_bootstrap(scored_df)
    STATE["opening_map"] = opening_map
    STATE["seg_tree"] = seg_tree
    rebuild_sorted_turns_index(scored_df)
    yield


app = FastAPI(title="Chess Algorithms Platform", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")


class RecommendRequest(BaseModel):
    moves: List[str]


class BotMoveRequest(BaseModel):
    moves: List[str]
    legal_moves: List[str]


class SaveGameRequest(BaseModel):
    moves: List[str]
    winner: str
    victory_status: str
    opponent_id: str = "LSH-Bot"
    opponent_rating: int = 1500
    increment_code: str = "10+0"
    opening_name: str = "Custom Game"


@app.get("/", response_class=HTMLResponse)
def index(user: Optional[dict] = Depends(get_current_user_optional)):
    return RedirectResponse("/play" if user else "/login")


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@app.post("/login")
def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    user = get_user(username)
    if not user or not verify_password(password, user["hashed_password"]):
        return templates.TemplateResponse(
            "login.html", {"request": request, "error": "Неверный логин или пароль"}, status_code=400
        )
    token = create_access_token(username)
    redirect = RedirectResponse("/play", status_code=303)
    redirect.set_cookie("access_token", token, httponly=True, max_age=86400)
    return redirect


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request):
    return templates.TemplateResponse("register.html", {"request": request, "error": None})


@app.post("/register")
def register_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    if get_user(username):
        return templates.TemplateResponse(
            "register.html", {"request": request, "error": "Пользователь уже существует"}, status_code=400
        )
    create_user(username, password)
    token = create_access_token(username)
    redirect = RedirectResponse("/play", status_code=303)
    redirect.set_cookie("access_token", token, httponly=True, max_age=86400)
    return redirect


@app.get("/logout")
def logout():
    redirect = RedirectResponse("/login", status_code=303)
    redirect.delete_cookie("access_token")
    return redirect


@app.get("/play", response_class=HTMLResponse)
def play_page(request: Request, user: Optional[dict] = Depends(get_current_user_optional)):
    if not user:
        return RedirectResponse("/login")
    return templates.TemplateResponse("play.html", {"request": request, "user": user})


@app.get("/dataset", response_class=HTMLResponse)
def dataset_page(
    request: Request,
    sort: str = "default",
    min_turns: int = Query(10, ge=0),
    max_turns: int = Query(50, ge=0),
    opening: str = Query(""),
    user: Optional[dict] = Depends(get_current_user_optional),
):
    if not user:
        return RedirectResponse("/login")
    df = STATE["df"]

    range_stats = STATE["seg_tree"].query_range(min_turns, max_turns)
    matched_ids = find_games_in_turns_range(
        STATE["sorted_turns"], STATE["sorted_game_ids"], min_turns, max_turns, limit=30
    )
    opening_game_ids = STATE["opening_map"].get(opening.strip(), []) if opening.strip() else []

    if sort == "anomaly":
        view = df.sort_values("anomaly_score", ascending=False).head(50)
    else:
        view = df.tail(50).iloc[::-1]

    games = view[
        ["id", "white_id", "white_rating", "black_id", "black_rating", "turns", "winner", "victory_status", "opening_name", "anomaly_score", "is_anomaly"]
    ].to_dict(orient="records")

    return templates.TemplateResponse(
        "dataset.html",
        {
            "request": request,
            "user": user,
            "games": games,
            "total_games": len(df),
            "bootstrap": STATE["bootstrap"],
            "range_stats": range_stats,
            "matched_ids": matched_ids[:10],
            "opening": opening,
            "opening_game_ids": opening_game_ids[:10],
            "sort": sort,
        },
    )


@app.get("/games/{game_id}", response_class=HTMLResponse)
def viewer_page(request: Request, game_id: str, user: Optional[dict] = Depends(get_current_user_optional)):
    if not user:
        return RedirectResponse("/login")
    game = get_game_by_id(STATE["df"], game_id)
    if not game:
        raise HTTPException(status_code=404, detail="Партия не найдена")
    return templates.TemplateResponse("viewer.html", {"request": request, "user": user, "game": game})


@app.post("/api/recommend")
def api_recommend(payload: RecommendRequest, user: dict = Depends(get_current_user)):
    return JSONResponse(STATE["lsh"].find_similar_and_recommend(payload.moves))


@app.post("/api/bot-move")
def api_bot_move(payload: BotMoveRequest, user: dict = Depends(get_current_user)):
    if not payload.legal_moves:
        return {"move": None, "reason": "no_legal_moves"}

    legal_set = set(payload.legal_moves)
    rec_data = STATE["lsh"].find_similar_and_recommend(payload.moves)

    for rec in rec_data.get("recommendations", []):
        mv = rec["move"]
        if mv in legal_set:
            return {
                "move": mv,
                "reason": f"LSH ({rec['count']} партий, {rec['win_rate']}% побед)",
            }

    preferred = [m for m in payload.legal_moves if m in {"e4", "d4", "e5", "d5", "Nf3", "Nc3", "Nf6", "Nc6"}]
    chosen = random.choice(preferred) if preferred else random.choice(payload.legal_moves)
    return {"move": chosen, "reason": "fallback_heuristic"}


@app.post("/api/games/save")
def api_save_game(payload: SaveGameRequest, user: dict = Depends(get_current_user)):
    if not payload.moves:
        raise HTTPException(status_code=400, detail="Список ходов пуст")
    row = append_game_to_csv(
        white_id=user["username"],
        white_rating=user["rating"],
        black_id=payload.opponent_id,
        black_rating=payload.opponent_rating,
        moves=" ".join(payload.moves),
        winner=payload.winner,
        victory_status=payload.victory_status,
        increment_code=payload.increment_code,
        opening_name=payload.opening_name,
    )
    mean_rating = (row["white_rating"] + row["black_rating"]) / 2
    row["game_duration_min"] = 0.0
    row["mean_rating"] = mean_rating
    row["rating_gap"] = abs(row["white_rating"] - row["black_rating"])
    row["anomaly_score"] = 0.0
    row["is_anomaly"] = False

    STATE["df"].loc[len(STATE["df"])] = row
    STATE["lsh"].add_game(row)
    STATE["opening_map"].append_to_list(row["opening_name"], row["id"])
    STATE["seg_tree"].add_game(turns=row["turns"], mean_rating=mean_rating, winner=row["winner"])
    rebuild_sorted_turns_index(STATE["df"])

    return {"status": "saved", "id": row["id"], "turns": row["turns"]}
