"""Collect pytest tests defined in experiment notebooks."""

from importlib import import_module
from pathlib import Path

import pytest


class _NotebookTest(pytest.Module):
    def _getobj(self):
        repo = Path(__file__).resolve().parents[1]
        name = ".".join(self.path.relative_to(repo).with_suffix("").parts)
        return import_module(name)


def pytest_collect_file(file_path, parent):
    if file_path.match("test_*.ipynb"):
        return _NotebookTest.from_parent(parent, path=file_path)
