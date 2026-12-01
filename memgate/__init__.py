"""rakhsh-memgate: sub-millisecond CPU memory admission gate for AI agents."""
from .gate import KINDS, TIERS, MemGate

__version__ = "0.1.0"
__all__ = ["MemGate", "TIERS", "KINDS", "__version__"]
