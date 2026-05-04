"""Pytest configuration: register the 'slow' marker for tests that download models."""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: marks tests that download pretrained weights (~300–400 MB each). "
        "Run with: pytest -m slow",
    )
