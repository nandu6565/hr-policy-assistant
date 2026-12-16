"""Adaptive routing: route each question to the path that fits its type (canned reply or RAG)."""
from app.routing.factory import get_router                      # app-wide router (lazy RAG)
from app.routing.responses import CANNED_REPLIES                # fixed replies per label
from app.routing.router import PolicyHandler, route_question    # decision function and handler type
from app.routing.schemas import RoutedAnswer                    # result type

__all__ = ["get_router", "CANNED_REPLIES", "PolicyHandler", "route_question", "RoutedAnswer"]