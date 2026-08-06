"""Make the project's flat, cross-folder imports resolve.

The source modules live in category subfolders of ``src/`` (``core/``,
``benchmarks/``, ``training/`` ...), but they still import each other by bare
module name, e.g. ``from task_registry import get_task_spec`` or
``from program_eda import run_program_eda``.

Importing this module once (from any entry point) puts ``src/`` and every
``src/<category>/`` directory on ``sys.path`` so those imports work no matter
which subfolder the importing module lives in. Library modules never need to
import it themselves -- whichever script is run first sets up the path.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent

_dirs = [_SRC] + [
    p for p in _SRC.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))
]
for _d in _dirs:
    _s = str(_d)
    if _s not in sys.path:
        sys.path.insert(0, _s)
