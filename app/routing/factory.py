"""App-wide router: policy questions go to the cached RAG pipeline, loaded only when first needed."""
from collections.abc import Callable   # type of the router function this module returns

from app.rag.factory import get_rag_pipeline          # cached RAG pipeline (loads models on first call)
from app.routing.router import route_question         # the routing decision function
from app.routing.schemas import RoutedAnswer          # result type


def get_router() -> Callable[[str], RoutedAnswer]:
    """Return a function that routes one question. Safe to call at startup: nothing heavy loads yet."""

    def route(question: str) -> RoutedAnswer:
        # The pipeline is fetched INSIDE the call, so greetings and refusals never load the models.
        # ASSUMPTION: RagPipeline exposes answer(question). If it's named differently, change this line only.
        return route_question(question, lambda q: get_rag_pipeline().answer(q))

    return route

"""
def get_router():

    def policy_handler(q: str) -> RagAnswer:
        return get_rag_pipeline().answer(q)

    def route(question: str) -> RoutedAnswer:
        return route_question(question, policy_handler)

    return route"""