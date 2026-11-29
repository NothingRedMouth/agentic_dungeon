"""Player-facing backend layer: sessions, prompt profiles and plugins.

This package sits on top of the ML core (``src``): it owns the conversation
state and everything wrapped around the GM agent, while model serving, RAG and
the tool loop stay in ``src``.
"""

__version__ = "0.1.0"
