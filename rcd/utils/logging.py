"""Simple logging utilities with timestamps."""

import sys
from datetime import datetime


class Logger:
    """Simple logger with timestamps."""

    def __init__(self, name: str = "rcd", verbose: bool = True):
        self.name = name
        self.verbose = verbose

    def _format(self, level: str, msg: str) -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"[{timestamp}] [{self.name}] [{level}] {msg}"

    def info(self, msg: str) -> None:
        """Log info message."""
        if self.verbose:
            print(self._format("INFO", msg))

    def warn(self, msg: str) -> None:
        """Log warning message."""
        print(self._format("WARN", msg), file=sys.stderr)

    def error(self, msg: str) -> None:
        """Log error message."""
        print(self._format("ERROR", msg), file=sys.stderr)

    def debug(self, msg: str) -> None:
        """Log debug message."""
        if self.verbose:
            print(self._format("DEBUG", msg))


# Global logger instance
logger = Logger()


def set_verbose(verbose: bool) -> None:
    """Set global logger verbosity."""
    logger.verbose = verbose
