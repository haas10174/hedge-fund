"""FastAPI applicatie — start via: uvicorn api.app:app --port 8000 --reload"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.fund import router

app = FastAPI(
    title="AlphaEngine Fund API",
    description="REST API voor het AlphaEngine hedge fund systeem",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8050", "http://127.0.0.1:8050"],  # Dash dashboard
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)
