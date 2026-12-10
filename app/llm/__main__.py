"""Smoke test: python -m app.llm"""
import groq

from app.core import get_settings, setup_logging
from app.llm import ask_llm


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        print(ask_llm("In one sentence, what does an HR leave policy cover?"))
    except groq.AuthenticationError:
        print("Groq rejected the API key - check GROQ_API_KEY in .env")
    except groq.NotFoundError:
        print(f"Model '{settings.groq_model}' not available - check GROQ_MODEL in .env")
    except groq.RateLimitError:
        print("Rate limited by Groq - wait a minute and retry")
    except groq.APIConnectionError:
        print("Could not reach Groq - check your internet/proxy")


if __name__ == "__main__":
    main()