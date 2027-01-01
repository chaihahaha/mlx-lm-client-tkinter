#!/usr/bin/env python3
"""Entry point for the MLX chat client.

The implementation lives in the :mod:`mlx_client` package:

* ``python mlx_lm_client.py``                 start the Tkinter GUI
* ``python mlx_lm_client.py --cli``           interactive terminal REPL
* ``python mlx_lm_client.py --prompt "..."``  one-shot answer (with ``--image``)

See README.md for server setup (including mlx-lm PR #2141 for Qwen4 vision)
and details on cache-safe history handling.
"""

import sys

from mlx_client.main import main

if __name__ == "__main__":
    sys.exit(main())
