"""Offline research only. Production modules must not import this package."""

import json
import linecache
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
import sys


def notebook_source(path):
    """Read the Python module cells, excluding notebook setup and run cells."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    sections = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] in {"code", "raw"} and "module" in cell["metadata"].get("tags", ())
    ]
    return "".join(section if section.endswith("\n") else section + "\n"
                   for section in sections if section)


class _NotebookLoader(SourceFileLoader):
    def get_source(self, fullname):
        return notebook_source(self.path)

    def get_code(self, fullname):
        source = self.get_source(fullname)
        # Keep tracebacks and inspect on the Python source instead of the notebook JSON.
        linecache.cache[self.path] = (len(source), None, source.splitlines(keepends=True), self.path)
        return self.source_to_code(source, self.path)


class _NotebookFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("experiments."):
            return None
        notebook = Path(__file__).resolve().parent.joinpath(*fullname.split(".")[1:])
        for source in (notebook / "__init__.ipynb", notebook.with_suffix(".ipynb")):
            if source.is_file():
                loader = _NotebookLoader(fullname, str(source))
                return spec_from_file_location(fullname, source, loader=loader)
        return None


sys.meta_path.insert(sys.meta_path.index(PathFinder), _NotebookFinder())
