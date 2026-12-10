"""
Lesion Quantification Module for Serpiginous Choroiditis (SC) and IDRiD Dataset

This module provides comprehensive quantification tools for analyzing lesion areas,
spatial relationships, and physical measurements using optic disc as anatomical reference.

Author: Medical AI Segmentation System
Date: October 2025
"""

import os
"""Compatibility wrapper for quantification module.

Primary quantification implementation now lives in:
services/quantification_service/engine.py

This module re-exports all public symbols to avoid breaking existing imports.
"""

from services.quantification_service.engine import *  # noqa: F401,F403


def main():
    from services.quantification_service.engine import main as engine_main

    engine_main()


if __name__ == "__main__":
    main()