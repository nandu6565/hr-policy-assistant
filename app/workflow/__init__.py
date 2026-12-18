"""Workflow: the question path expressed as a LangGraph graph."""
from app.workflow.factory import get_workflow, run_workflow   # cached graph and the one-call runner
from app.workflow.graph import build_graph                     # builds a graph with injected dependencies
from app.workflow.state import WorkflowState                   # the shared state shape

__all__ = ["WorkflowState", "build_graph", "get_workflow", "run_workflow"]