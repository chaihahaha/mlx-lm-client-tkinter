"""Tkinter / CLI chat client for mlx-lm (and OpenAI-compatible) servers.

The package is split so that the terminal interfaces work without tkinter or
Pillow installed:

* :mod:`mlx_client.config`       config/params loading and legacy migration
* :mod:`mlx_client.conversation` cache-safe, append-only conversation state
* :mod:`mlx_client.images`       image attachments (data URLs, thumbnails)
* :mod:`mlx_client.client`       OpenAI-compatible SSE HTTP client
* :mod:`mlx_client.chat`         streaming generation orchestration
* :mod:`mlx_client.cli`          terminal REPL and ``--prompt`` one-shot mode
* :mod:`mlx_client.gui`          Tkinter GUI (imported lazily)
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
