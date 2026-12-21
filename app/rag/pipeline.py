"""The RAG pipeline: retrieve -> fit context -> prompt -> LLM -> validated answer."""
import logging   # one structured log line per question (counts, grounding, timings)
import time      # perf_counter(): high-resolution timer for retrieval vs generation latency

from langchain_core.language_models.chat_models import BaseChatModel   # interface of any LangChain
                                                                       # chat model (Groq, OpenAI, fake)

from app.rag.citations import parse_answer                      # step 5: validate citations -> RagAnswer
from app.rag.context import select_within_budget                # step 3: fit best chunks into the budget
from app.rag.prompts import NOT_FOUND_MESSAGE, build_messages   # refusal text + prompt builder (step 4)
from app.rag.schemas import RagAnswer                           # return type of answer()
from app.retrieval import Retriever                             # Protocol: any object with .retrieve()
from opentelemetry import trace  # the tracing API: tracers and spans

logger = logging.getLogger(__name__)   # logger named "app.rag.pipeline"
_tracer = trace.get_tracer(__name__)  # named after this module, so spans show where they came from


class RagPipeline:
    """Answers questions from policy documents with citations."""

    def __init__(self, retriever: Retriever, llm: BaseChatModel, max_context_chars: int = 4000) -> None:
        # Dependencies are INJECTED: the pipeline doesn't know it's ChromaDB or Groq.
        # Tests pass fakes; Step 10's hybrid retriever plugs in via the factory.
        self.retriever = retriever
        self.llm = llm
        self.max_context_chars = max_context_chars

    def answer(self, question: str, sources: list[str] | None = None) -> RagAnswer:
        """Run the full pipeline for one question, recorded as one span with a child span per stage."""
        # The root span for this question. It holds the request-level attributes, never the question text,
        # which may be personal. The same rule applies to the logs.
        with _tracer.start_as_current_span("rag.answer") as root:
            root.set_attribute("rag.question_chars", len(question))  # size only
            root.set_attribute("rag.sources_filtered", bool(sources))  # whether a file filter was used

            # 1) Retrieve. A child span, so retrieval time shows up on its own.
            t0 = time.perf_counter()
            with _tracer.start_as_current_span("rag.retrieve") as span:
                chunks = self.retriever.retrieve(question, sources=sources)  # already thresholded and sorted
                span.set_attribute("rag.retrieved", len(chunks))  # how many chunks cleared the threshold
            retrieval_ms = (time.perf_counter() - t0) * 1000

            # 2) Nothing relevant -> refuse without calling the LLM. No llm span is created on this path.
            if not chunks:
                root.set_attribute("rag.grounded", False)
                root.set_attribute("rag.refused_without_llm", True)
                logger.info("RAG | no relevant chunks -> refusal | retrieval_ms=%.0f", retrieval_ms)
                return RagAnswer(answer=NOT_FOUND_MESSAGE, grounded=False, retrieved=0)

            # 3) Fit the best chunks into the prompt budget.
            context = select_within_budget(chunks, self.max_context_chars)

            # 4) Ask the LLM. Named by the GenAI convention ("chat <model>") and given its standard attributes.
            #    Groq errors are not caught here. start_as_current_span records them and re-raises them.
            t1 = time.perf_counter()
            model_name = getattr(self.llm, "model_name", None)  # the chat model's name, if the class exposes one
            span_name = f"chat {model_name}" if model_name else "chat"  # operation first, then the model
            with _tracer.start_as_current_span(span_name) as span:
                span.set_attribute("gen_ai.operation.name", "chat")  # standard operation name
                span.set_attribute("gen_ai.system", "groq")  # provider; this key is experimental and renamed in newer spec versions
                if model_name:
                    span.set_attribute("gen_ai.request.model", str(model_name))  # the model that was asked
                response = self.llm.invoke(build_messages(question, context))
                usage = getattr(response, "usage_metadata", None) or {}  # token counts, when the provider returns them
                if "input_tokens" in usage:
                    span.set_attribute("gen_ai.usage.input_tokens", int(usage["input_tokens"]))
                if "output_tokens" in usage:
                    span.set_attribute("gen_ai.usage.output_tokens", int(usage["output_tokens"]))
                span.set_attribute("rag.prompt_excerpts", len(context))  # excerpts sent to the model
            generation_ms = (time.perf_counter() - t1) * 1000

            # 5) Validate citations and build the final answer.
            result = parse_answer(str(response.content).strip(), context)
            root.set_attribute("rag.grounded", result.grounded)
            root.set_attribute("rag.citations", len(result.citations))
            root.set_attribute("rag.retrieval_ms", round(retrieval_ms))
            root.set_attribute("rag.generation_ms", round(generation_ms))

            logger.info(
                "RAG | retrieved=%d in_prompt=%d grounded=%s citations=%s "
                "retrieval_ms=%.0f generation_ms=%.0f",
                len(chunks), len(context), result.grounded,
                [c.number for c in result.citations], retrieval_ms, generation_ms,
            )
        return result