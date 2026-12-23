"""Bounded tool loop: let the model request policy lookups, number their evidence, and force an answer at the limit."""
import logging  # one line per tool round, with counts only
from collections.abc import Callable, Sequence  # type hints for the injected helpers and schema list

from langchain_core.language_models.chat_models import BaseChatModel  # the model the loop calls
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage  # model turns and tool results
from langchain_core.runnables import Runnable  # what bind_tools returns
from opentelemetry import trace  # one span per tool call

from app.retrieval.schemas import RetrievedChunk  # evidence type
from app.tools.policy_lookup import ToolOutcome  # what a tool returns

logger = logging.getLogger(__name__)  # logger named "app.rag.tool_loop"
_tracer = trace.get_tracer(__name__)  # tracer named after this module

ToolDispatch = Callable[[str, dict[str, str]], ToolOutcome]  # (tool name, arguments) -> outcome
Invoke = Callable[[Runnable, list[BaseMessage]], BaseMessage]  # one model call, with retry applied by the caller


def _numbered(number: int, chunk: RetrievedChunk) -> str:
    """Render one passage with the number the model will cite it by, the same format as the excerpts."""
    return f"[{number}] ({chunk.citation})\n{chunk.text}"


def run_tool_loop(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schemas: Sequence[dict[str, object]],
    dispatch: ToolDispatch,
    invoke: Invoke,
    first_number: int,  # number for the first tool passage: one after the retrieved excerpts
    max_rounds: int = 2,  # tool rounds allowed before the model must answer
) -> tuple[BaseMessage, list[RetrievedChunk]]:
    """Run the model with tools, then return its final reply and the evidence the tools added."""
    bound = llm.bind_tools(list(schemas))  # attach the tool definitions to every request in this loop
    convo = list(messages)  # copy, so the caller's list is never changed
    evidence: list[RetrievedChunk] = []  # passages fetched so far, in numbering order

    for round_no in range(1, max_rounds + 1):
        reply = invoke(bound, convo)  # the model answers, or asks for tools
        if not isinstance(reply, AIMessage) or not reply.tool_calls:
            return reply, evidence  # a plain answer ends the loop

        convo.append(reply)  # the request must come before the results that answer it
        for call in reply.tool_calls:
            with _tracer.start_as_current_span("rag.tool_call") as span:
                span.set_attribute("rag.tool_name", call["name"])  # name only: arguments are model-written
                outcome = dispatch(call["name"], call["args"])
                if outcome.passages:
                    lines = []
                    for chunk in outcome.passages:
                        number = first_number + len(evidence)  # numbers continue from the last one used
                        evidence.append(chunk)
                        lines.append(_numbered(number, chunk))
                    content = "\n\n".join(lines)  # the passage with its number, so the model can cite it
                else:
                    content = outcome.text  # listings and errors are plain text
                span.set_attribute("rag.tool_passages", len(outcome.passages))
            convo.append(ToolMessage(content=content, tool_call_id=call["id"]))  # answer this specific call

        logger.info("RAG | tool round=%d calls=%d evidence=%d", round_no, len(reply.tool_calls), len(evidence))

    # Limit reached: call the model without tools, so it must answer from the evidence it has.
    final = invoke(llm, convo)
    return final, evidence