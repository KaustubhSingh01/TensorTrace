"""TensorTrace: live, low-overhead observability for local LLM inference.

The Python package talks to the C ABI in ``libtensortrace_hook.so`` (never to the
shared-memory wire format directly), so the C++ core stays the single source of truth.
"""

__version__ = "2.0.0"

__all__ = ["__version__"]
