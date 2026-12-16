"""Real Groq calls for query expansion. Opt in: RUN_LIVE_TESTS=1 (uses API quota)."""
import os       # read the RUN_LIVE_TESTS opt-in flag

import pytest   # skipif marker

from app.llm.client import get_llm                          # the real Groq chat model (ASSUMPTION: no arguments)
from app.retrieval.expand import HydeExpander, ParaphraseExpander   # the classes under test

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1",
                                reason="set RUN_LIVE_TESTS=1 to call the real Groq API")

QUESTION = "I'm unwell, how many paid days off?"


def test_multi_query_returns_real_rewrites():
    rewrites = ParaphraseExpander(get_llm(), 3).expand(QUESTION)   # built directly: no Optional to narrow
    assert 1 <= len(rewrites) <= 3
    assert all(r.strip() for r in rewrites)


def test_hyde_returns_one_policy_style_passage():
    passage = HydeExpander(get_llm()).expand(QUESTION)
    assert len(passage) == 1 and len(passage[0]) > 20