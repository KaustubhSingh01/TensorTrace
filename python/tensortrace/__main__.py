"""``python -m tensortrace``: the ``tensortrace-py`` command line (see :mod:`tensortrace.cli`)."""

import sys

from .cli import main

sys.exit(main())
