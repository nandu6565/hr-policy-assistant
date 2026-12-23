"""Which LLM provider errors are worth retrying."""
import groq  # the provider SDK whose exception classes we match on

# Tuple of exception classes; the retry helper and the pipeline both read this one list.
TRANSIENT_LLM_ERRORS: tuple[type[BaseException], ...] = (
    groq.RateLimitError,  # 429: the provider asks us to slow down, so a later try can succeed
    groq.APITimeoutError,  # the request timed out; a retry may get a faster response
    groq.APIConnectionError,  # network failure to the provider; usually temporary
    groq.InternalServerError,  # provider 5xx; usually temporary
)