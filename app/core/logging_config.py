"""Logging setup, called once at application startup."""
import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging. basicConfig is a no-op if logging is already set up."""
    logging.basicConfig(level=level, format=LOG_FORMAT)