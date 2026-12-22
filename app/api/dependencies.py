from __future__ import annotations

from fastapi import Request

from app.core.config import Settings
from app.services.screening import ScreeningService


def get_service(request: Request) -> ScreeningService:
    return request.app.state.service


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings
