"""Combine every endpoint group into one router for main.py."""
from fastapi import APIRouter

from app.api.routes import chat, health, search

router = APIRouter()
router.include_router(health.router)
router.include_router(chat.router)
router.include_router(search.router)