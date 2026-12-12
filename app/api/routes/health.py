"""Liveness endpoint."""
from fastapi import APIRouter

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict[str, str]:
    """Cheap check for load balancers / Docker / Kubernetes (never calls the LLM)."""
    return {"status": "ok"}