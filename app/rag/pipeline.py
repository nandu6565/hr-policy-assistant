"""The RAG pipeline: guard input -> retrieve -> fit context -> LLM (with optional policy tools, retried, with fallback) -> validated answer -> guard output."""
import logging  # one structured log line per question
import time  # perf_counter(): retrieval vs generation latency

from langchain_core.language_models.chat_models import BaseChatModel  # interface of any LangChain chat model
from langchain_core.messages import BaseMessage  # type of a model reply
from langchain_core.runnables import Runnable  # what a bound model is
from opentelemetry import trace  # tracing API

from app.guardrails.input_checks import check_question  # validate the question before any work
from app.guardrails.messages import INPUT_REJECTED_MESSAGE, OUTPUT_REJECTED_MESSAGE  # refusal texts
from app.guardrails.output_checks import check_answer  # validate the generated answer
from app.rag.citations import parse_answer  # validate citations -> RagAnswer
from app.rag.context import select_within_budget  # fit the best chunks into the budget
from app.rag.prompts import NOT_FOUND_MESSAGE, build_messages  # refusal text + prompt builder
from app.rag.schemas import RagAnswer  # return type of answer()
from app.rag.tool_loop import run_tool_loop  # bounded loop for policy lookups
from app.resilience.fallback import extractive_fallback  # best retrieved text when the LLM is unavailable
from app.resilience.retry import call_with_retry  # retries transient provider failures
from app.resilience.transient import TRANSIENT_LLM_ERRORS  # which provider errors count as transient
from app.retrieval import Retriever  # Protocol: any object with .retrieve()
from app.retrieval.schemas import RetrievedChunk  # chunk type, used for tool evidence
from app.tools.policy_lookup import PolicyLookup  # section lookups the model may call
from app.tools.specs import dispatch as dispatch_tool  # routes a tool name to its lookup
from app.tools.specs import policy_tool_schemas  # tool definitions sent to the model

logger = logging.getLogger(__name__)  # logger named "app.rag.pipeline"
_tracer = trace.get_tracer(__name__)  # tracer named after this module

DEFAULT_LLM_ATTEMPTS = 3  # total tries for one model call when the provider fails transiently
DEFAULT_TOOL_ROUNDS = 2  # tool rounds allowed per question before the model must answer


class RagPipeline:
    """Answers questions from policy documents with citations."""

    def __init__(
        self,
        retriever: Retriever,
        llm: BaseChatModel,
        max_context_chars: int = 4000,
        llm_attempts: int = DEFAULT_LLM_ATTEMPTS,  # tests pass 1 to skip retry waits
        policy: PolicyLookup | None = None,  # None turns the policy tools off
        max_tool_rounds: int = DEFAULT_TOOL_ROUNDS,
    ) -> None:
        # Dependencies are INJECTED: the pipeline doesn't know it's ChromaDB or Groq.
        self.retriever = retriever
        self.llm = llm
        self.max_context_chars = max_context_chars
        self.llm_attempts = llm_attempts
        self.policy = policy
        self.max_tool_rounds = max_tool_rounds

    def _invoke(self, model: Runnable, messages: list[BaseMessage]) -> BaseMessage:
        """One model call, retried on transient provider errors."""
        return call_with_retry(
            lambda: model.invoke(messages),  # the call being retried
            retry_on=TRANSIENT_LLM_ERRORS,
            attempts=self.llm_attempts,
        )

    def answer(self, question: str, sources: list[str] | None = None) -> RagAnswer:
        """Run the full pipeline for one question, recorded as one span with a child span per stage."""
        with _tracer.start_as_current_span("rag.answer") as root:
            root.set_attribute("rag.question_chars", len(question))  # size only, never the question text
            root.set_attribute("rag.sources_filtered", bool(sources))  # whether a file filter was used

            # 0) Input guardrail. Refused requests cost no retrieval and no LLM call.
            verdict = check_question(question)
            if not verdict.allowed:
                root.set_attribute("rag.input_blocked", verdict.reason)  # reason code only
                logger.info("RAG | input blocked reason=%s", verdict.reason)
                return RagAnswer(answer=INPUT_REJECTED_MESSAGE, grounded=False, retrieved=0)

            # 1) Retrieve. A child span, so retrieval time shows up on its own.
            t0 = time.perf_counter()
            with _tracer.start_as_current_span("rag.retrieve") as span:
                chunks = self.retriever.retrieve(question, sources=sources)  # already thresholded and sorted
                span.set_attribute("rag.retrieved", len(chunks))  # how many chunks cleared the threshold
            retrieval_ms = (time.perf_counter() - t0) * 1000

            # 2) Nothing relevant: refuse without calling the LLM.
            if not chunks:
                root.set_attribute("rag.grounded", False)
                root.set_attribute("rag.refused_without_llm", True)
                logger.info("RAG | no relevant chunks -> refusal | retrieval_ms=%.0f", retrieval_ms)
                return RagAnswer(answer=NOT_FOUND_MESSAGE, grounded=False, retrieved=0)

            # 3) Fit the best chunks into the prompt budget, then build the prompt once.
            context = select_within_budget(chunks, self.max_context_chars)
            messages = build_messages(question, context)

            # 4) Ask the LLM. With policy tools, the model may fetch sections first (bounded rounds).
            t1 = time.perf_counter()
            model_name = getattr(self.llm, "model_name", None)  # the chat model's name, if exposed
            span_name = f"chat {model_name}" if model_name else "chat"  # GenAI convention: operation, then model
            response = None  # set only when the provider actually answers
            evidence: list[RetrievedChunk] = []  # passages fetched by tools, numbered after the excerpts
            with _tracer.start_as_current_span(span_name) as span:
                span.set_attribute("gen_ai.operation.name", "chat")  # standard operation name
                span.set_attribute("gen_ai.system", "groq")  # provider; experimental key in the spec
                if model_name:
                    span.set_attribute("gen_ai.request.model", str(model_name))  # the model that was asked
                policy = self.policy  # local copy, so the type checker narrows it below
                try:
                    if policy is None:
                        response = self._invoke(self.llm, messages)  # no tools: a single call
                    else:
                        response, evidence = run_tool_loop(
                            self.llm,
                            messages,
                            policy_tool_schemas(),  # the two section tools
                            dispatch=lambda name, args: dispatch_tool(policy, name, args),
                            invoke=self._invoke,
                            first_number=len(context) + 1,  # tool passages continue the numbering
                            max_rounds=self.max_tool_rounds,
                        )
                except TRANSIENT_LLM_ERRORS as exc:
                    # Still failing after every attempt: the degraded path below takes over.
                    span.set_attribute("rag.llm_degraded", True)
                    span.set_attribute("rag.llm_error", type(exc).__name__)  # class name only
                    logger.warning(
                        "RAG | LLM unavailable after %d attempts, using fallback | error=%s",
                        self.llm_attempts,
                        type(exc).__name__,
                    )
                if response is not None:
                    usage = getattr(response, "usage_metadata", None) or {}  # token counts, when provided
                    if "input_tokens" in usage:
                        span.set_attribute("gen_ai.usage.input_tokens", int(usage["input_tokens"]))
                    if "output_tokens" in usage:
                        span.set_attribute("gen_ai.usage.output_tokens", int(usage["output_tokens"]))
                span.set_attribute("rag.prompt_excerpts", len(context))  # excerpts in the first prompt
                span.set_attribute("rag.tool_evidence", len(evidence))  # passages the tools added
            generation_ms = (time.perf_counter() - t1) * 1000

            # 4b) Degraded path: no model answer, so return the best retrieved passage, labelled as not generated.
            if response is None:
                root.set_attribute("rag.degraded", True)
                root.set_attribute("rag.grounded", False)
                return RagAnswer(
                    answer=extractive_fallback(chunks),
                    grounded=False,
                    retrieved=len(chunks),
                    degraded=True,  # the only path that sets the flag
                )

            # 5) Validate citations against every passage the model was shown: excerpts first, then tool passages.
            all_chunks = context + evidence
            result = parse_answer(str(response.content).strip(), all_chunks)

            # 6) Output guardrail: block empty, leaked or uncited grounded answers.
            output_verdict = check_answer(result.answer, grounded=result.grounded)
            root.set_attribute("rag.grounded", result.grounded)
            root.set_attribute("rag.citations", len(result.citations))
            root.set_attribute("rag.retrieval_ms", round(retrieval_ms))
            root.set_attribute("rag.generation_ms", round(generation_ms))
            if not output_verdict.allowed:
                root.set_attribute("rag.output_blocked", output_verdict.reason)  # reason code only
                logger.warning("RAG | output blocked reason=%s", output_verdict.reason)
                return RagAnswer(answer=OUTPUT_REJECTED_MESSAGE, grounded=False, retrieved=len(chunks))

            logger.info(
                "RAG | retrieved=%d in_prompt=%d tool_evidence=%d grounded=%s citations=%s "
                "retrieval_ms=%.0f generation_ms=%.0f",
                len(chunks),
                len(context),
                len(evidence),
                result.grounded,
                [c.number for c in result.citations],
                retrieval_ms,
                generation_ms,
            )
        return result