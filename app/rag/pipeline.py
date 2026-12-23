"""The RAG pipeline: guard input -> retrieve -> fit context -> prompt -> LLM (retried, with fallback) -> validated answer -> guard output."""
import logging  # one structured log line per question (counts, grounding, timings)
import time  # perf_counter(): high-resolution timer for retrieval vs generation latency

from langchain_core.language_models.chat_models import BaseChatModel  # interface of any LangChain chat model
from opentelemetry import trace  # tracing API: tracers and spans

from app.guardrails.input_checks import check_question  # step 22: validate the question before any work
from app.guardrails.messages import INPUT_REJECTED_MESSAGE, OUTPUT_REJECTED_MESSAGE  # texts shown for refused requests
from app.guardrails.output_checks import check_answer  # step 22: validate the generated answer
from app.rag.citations import parse_answer  # step 5: validate citations -> RagAnswer
from app.rag.context import select_within_budget  # step 3: fit the best chunks into the budget
from app.rag.prompts import NOT_FOUND_MESSAGE, build_messages  # refusal text + prompt builder
from app.rag.schemas import RagAnswer  # return type of answer()
from app.resilience.fallback import extractive_fallback  # step 22: best retrieved text when the LLM is unavailable
from app.resilience.retry import call_with_retry  # step 22: retries transient provider failures
from app.resilience.transient import TRANSIENT_LLM_ERRORS  # which provider errors count as transient
from app.retrieval import Retriever  # Protocol: any object with .retrieve()

logger = logging.getLogger(__name__)  # logger named "app.rag.pipeline"
_tracer = trace.get_tracer(__name__)  # tracer named after this module, so spans show where they came from

DEFAULT_LLM_ATTEMPTS = 3  # total tries for one question when the provider fails transiently


class RagPipeline:
    """Answers questions from policy documents with citations."""

    def __init__(
        self,
        retriever: Retriever,
        llm: BaseChatModel,
        max_context_chars: int = 4000,
        llm_attempts: int = DEFAULT_LLM_ATTEMPTS,  # tests pass 1 to skip retry waits
    ) -> None:
        # Dependencies are INJECTED: the pipeline doesn't know it's ChromaDB or Groq.
        self.retriever = retriever
        self.llm = llm
        self.max_context_chars = max_context_chars
        self.llm_attempts = llm_attempts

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

            # 4) Ask the LLM. Transient failures are retried; if they all fail, response stays None.
            t1 = time.perf_counter()
            model_name = getattr(self.llm, "model_name", None)  # the chat model's name, if the class exposes one
            span_name = f"chat {model_name}" if model_name else "chat"  # GenAI convention: operation first, then model
            response = None  # set only when the provider actually answers
            with _tracer.start_as_current_span(span_name) as span:
                span.set_attribute("gen_ai.operation.name", "chat")  # standard operation name
                span.set_attribute("gen_ai.system", "groq")  # provider; this key is experimental in the spec
                if model_name:
                    span.set_attribute("gen_ai.request.model", str(model_name))  # the model that was asked
                try:
                    response = call_with_retry(
                        lambda: self.llm.invoke(messages),  # the call being retried
                        retry_on=TRANSIENT_LLM_ERRORS,  # only transient provider errors are retried
                        attempts=self.llm_attempts,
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
                span.set_attribute("rag.prompt_excerpts", len(context))  # excerpts sent to the model
            generation_ms = (time.perf_counter() - t1) * 1000

            # 4b) Degraded path: no model answer, so return the best retrieved passage, labelled as not generated.
            if response is None:
                root.set_attribute("rag.degraded", True)
                root.set_attribute("rag.grounded", False)
                return RagAnswer(answer=extractive_fallback(chunks), grounded=False, retrieved=len(chunks))

            # 5) Validate citations and build the answer.
            result = parse_answer(str(response.content).strip(), context)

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
                "RAG | retrieved=%d in_prompt=%d grounded=%s citations=%s "
                "retrieval_ms=%.0f generation_ms=%.0f",
                len(chunks),
                len(context),
                result.grounded,
                [c.number for c in result.citations],
                retrieval_ms,
                generation_ms,
            )
        return result