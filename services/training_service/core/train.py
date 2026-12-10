from __future__ import annotations

"""
Training entrypoint kept in the training service.

Implementation lives in `services/training_service/train_engine.py` to avoid code duplication.
"""

from ..train_engine import main


if __name__ == "__main__":
    main()

