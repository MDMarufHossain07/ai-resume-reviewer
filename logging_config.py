"""
Logging configuration for the AI Resume Reviewer backend.
Call configure_logging() once, at application startup (in api.py).
"""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    """
    Sets up logging to both the console (so you still see activity in the
    terminal running uvicorn) and a rotating log file, so history isn't lost
    when the terminal scrolls or the process restarts.

    Levels used elsewhere in this project:
    - DEBUG:   verbose diagnostics (raw LLM responses) -- only shown if you
               lower `level` to logging.DEBUG
    - WARNING: a recoverable issue occurred (e.g. malformed JSON, retrying)
    - ERROR:   a fallback was triggered (e.g. rewrite verification failed
               twice, showing the original bullet unchanged) -- worth
               noticing, since it means the LLM didn't produce a usable
               result on its own
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("resume_reviewer.log", encoding="utf-8"),
        ],
    )

    # basicConfig() configures the ROOT logger, which third-party libraries
    # inherit from by default. Without this, every httpx request made behind
    # the scenes by sentence-transformers/chromadb (checking Hugging Face
    # for model file updates) gets logged at INFO level too, burying our own
    # actual application warnings/errors in unrelated network noise.
    # httpx2/httpcore2 are what the ollama client (behind LangChain's
    # ChatOllama) uses -- without them here, every LLM call logs an INFO line.
    NOISY_LOGGERS = [
        "httpx", "httpcore", "httpx2", "httpcore2", "urllib3",
        "sentence_transformers", "chromadb",
    ]
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # huggingface_hub's "unauthenticated requests" rate-limit reminder is
    # harmless noise for a local-only project with no API token -- bumped
    # to ERROR (rather than WARNING like the others above) to suppress it
    # entirely, since it provides no actionable value here.
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
