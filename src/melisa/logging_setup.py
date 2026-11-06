"""Console logging configuration for the melisa package.

Only the ``melisa`` logger hierarchy is configured — NOT the root logger —
so third-party libraries (litellm and gradio are very noisy at INFO) keep
their own default verbosity.
"""

import logging
import sys

# One console format for every melisa log line: time | level | module | msg.
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: str) -> None:
    """Attach a console handler to the ``melisa`` logger hierarchy.

    Args:
        level: Level name from configuration (e.g. "INFO", "DEBUG").
            An unknown name falls back to INFO instead of failing, so a
            typo in .env never prevents the app from starting.

    Calling it twice (e.g. app restarts inside one process) does not
    duplicate handlers: the previous ones are removed first.
    """
    # Resolve the level name; getLevelName returns an int for valid names
    # and a string for unknown ones, which is what the guard checks.
    resolved = logging.getLevelName(str(level).upper())

    if not isinstance(resolved, int):
        resolved = logging.INFO

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))

    package_logger = logging.getLogger("melisa")

    # Loop: drop handlers from previous configure_logging() calls so log
    # lines are never emitted twice.
    for existing in list(package_logger.handlers):
        package_logger.removeHandler(existing)

    package_logger.addHandler(handler)
    package_logger.setLevel(resolved)

    # Do not bubble melisa records up to the root logger: other libraries
    # may configure it and we would get duplicated lines.
    package_logger.propagate = False

    package_logger.info("Logging configured at level %s", logging.getLevelName(resolved))
