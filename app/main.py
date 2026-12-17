from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    pass

app = FastAPI(title="Chess", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="app/templates")
