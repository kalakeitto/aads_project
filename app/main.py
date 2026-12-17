from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.algorithms import (
    ChessAnomalyDetector,
    ChessLSHRecommender,
    compute_player_turns_bootstrap,
)

from app.chess_service import append_game_to_csv, get_game_by_id, load_games_df

STATE = {
    "df": None,
    "lsh": None,
    "detector": None,
    "bootstrap": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pass