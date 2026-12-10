"""HTTP layer: routes, schemas and error handling."""
from app.api.errors import register_error_handlers
from app.api.routes import router

__all__ = ["router", "register_error_handlers"]