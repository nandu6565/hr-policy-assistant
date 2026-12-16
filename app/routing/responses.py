"""Fixed replies for question types that never reach retrieval or the LLM."""
from app.classification import QueryType   # the keys of the reply table

# One reply per non-policy label. Replies are fixed text, so they are safe, predictable and free.
CANNED_REPLIES: dict[QueryType, str] = {
    QueryType.GREETING: (
        "Hello! Ask me anything about the HR policies, such as leave, "
        "work from home or travel reimbursement."
    ),
    QueryType.META: (
        "I answer questions about the company HR policies and cite the section each answer "
        "comes from. I can't answer questions outside those policies."
    ),
    QueryType.CLARIFY: (
        "Could you give me a bit more detail? For example, which policy you mean "
        "and what you want to know about it."
    ),
    QueryType.ESCALATE: (
        "This sounds like a personal workplace concern, so I can't answer it as a policy question. "
        "Please contact your HR team directly so they can help."
    ),
}