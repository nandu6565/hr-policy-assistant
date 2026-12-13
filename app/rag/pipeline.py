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

logger = logging.getLogger(__name__)   # logger named "app.rag.pipeline"


class RagPipeline:
    """Answers questions from policy documents with citations."""

    def __init__(self, retriever: Retriever, llm: BaseChatModel, max_context_chars: int = 4000) -> None:
        # Dependencies are INJECTED: the pipeline doesn't know it's ChromaDB or Groq.
        # Tests pass fakes; Step 10's hybrid retriever plugs in via the factory.
        self.retriever = retriever
        self.llm = llm
        self.max_context_chars = max_context_chars

    def answer(self, question: str, sources: list[str] | None = None) -> RagAnswer:
        """Run the full pipeline for one question."""
        # 1) Retrieve relevant chunks (already thresholded and sorted best-first).
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(question, sources=sources)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # 2) Nothing relevant -> refuse WITHOUT calling the LLM.
        #    Fast (ms), free (no Groq call), and the model gets no chance to hallucinate.
        if not chunks:
            logger.info("RAG | no relevant chunks -> refusal | retrieval_ms=%.0f", retrieval_ms)
            return RagAnswer(answer=NOT_FOUND_MESSAGE, grounded=False, retrieved=0)

        # 3) Fit the best chunks into the prompt budget.
        context = select_within_budget(chunks, self.max_context_chars)

        # 4) Ask the LLM, grounded on the numbered excerpts.
        #    Groq errors (rate limit, timeout...) are NOT caught here: they propagate to the
        #    global handler in app/api/errors.py, which maps them to 429/503/504.
        t1 = time.perf_counter()
        response = self.llm.invoke(build_messages(question, context))
        generation_ms = (time.perf_counter() - t1) * 1000

        # 5) Validate citations and build the final answer.
        result = parse_answer(str(response.content).strip(), context)

        # One structured line per question: tells you if retrieval or the LLM is slow,
        # and whether answers are grounded. (The question text is NOT logged: it may be personal.)
        logger.info(
            "RAG | retrieved=%d in_prompt=%d grounded=%s citations=%s "
            "retrieval_ms=%.0f generation_ms=%.0f",
            len(chunks), len(context), result.grounded,
            [c.number for c in result.citations], retrieval_ms, generation_ms,
        )
        return result