"""Terminal ANSI utilities and safe non-blocking keystroke reading."""

import select
import sys
import termios
import tty
from typing import Optional


class Terminal:
    """Safe terminal utilities with ANSI styling and keyboard polling."""
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    RESET = "\033[0m"
    CLEAR_LINE = "\033[2K\r"

    @classmethod
    def get_key_timeout(cls, timeout_s: float = 0.1) -> Optional[str]:
        """Polls stdin for a single keystroke with timeout, restoring state reliably."""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            rlist, _, _ = select.select([sys.stdin], [], [], timeout_s)
            if rlist:
                return sys.stdin.read(1)
            return None
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    @classmethod
    def get_key(cls) -> str:
        """Blocks until a single keystroke is received."""
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
