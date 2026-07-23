"""
Shared pytest fixtures and path setup.

The backend modules use absolute imports (``from config.settings import ...``)
that assume the ``backend/`` directory is on ``sys.path``. Tests may be invoked
from the repo root or from ``backend/``, so we add the backend directory here.
"""

import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
