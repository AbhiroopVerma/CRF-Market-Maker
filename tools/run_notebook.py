"""Turn a percent-format script (notebooks/src/*.py) into an EXECUTED .ipynb.

Why this exists: the notebook source lives as a plain .py file (easy to diff and
review in git), cells separated by `# %%` / `# %% [markdown]` lines, the same
format Jupytext and VS Code use. This script runs every code cell in one shared
namespace, captures printed output, the last expression, `display(...)` calls and
matplotlib figures, and writes a normal .ipynb with the outputs embedded so it
renders on GitHub.

You can also just open the .ipynb in Jupyter and "Run All": it's a normal notebook.

Extra: a markdown line `<<source module:qualname>>` is replaced by that
function's real source code, so the code shown in the notes can never drift from
the code that actually ran.

Usage:  python tools/run_notebook.py notebooks/src/01_E1_kuhn_cfr.py
"""

from __future__ import annotations

import ast
import base64
import contextlib
import importlib
import inspect
import io
import json
import os
import re
import sys
import textwrap
import time
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


# --------------------------------------------------------------------- parsing
def parse_percent(text: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, list[str]]] = []
    kind, buf = None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))

    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
        src = "\n".join(lines).strip("\n")
        if src.strip():
            out.append((kind, src))
    return out


def expand_sources(md: str) -> str:
    def repl(m):
        mod, qual = m.group(1).split(":")
        obj = importlib.import_module(mod)
        for part in qual.split("."):
            obj = getattr(obj, part)
        code = textwrap.dedent(inspect.getsource(obj))
        return f"```python\n# {mod.replace('.', '/')}.py :: {qual}\n{code.rstrip()}\n```"

    return re.sub(r"<<source ([\w\.]+:[\w\.]+)>>", repl, md)


# ------------------------------------------------------------------- execution
class Capture:
    def __init__(self):
        self.outputs: list[dict] = []

    def display(self, *objs):
        for obj in objs:
            self.outputs.append({"output_type": "display_data", "metadata": {}, "data": mime_bundle(obj)})


def mime_bundle(obj) -> dict:
    data = {"text/plain": repr(obj)}
    if hasattr(obj, "_repr_html_"):
        html = obj._repr_html_()
        if html:
            data["text/html"] = html
    if hasattr(obj, "_repr_markdown_"):
        data["text/markdown"] = obj._repr_markdown_()
    return data


def install_fake_ipython(cap: Capture) -> None:
    """Minimal IPython.display so `from IPython.display import display, Markdown` works."""

    class Markdown:
        def __init__(self, s):
            self.s = s

        def _repr_markdown_(self):
            return self.s

        def __repr__(self):
            return self.s

    class HTML:
        def __init__(self, s):
            self.s = s

        def _repr_html_(self):
            return self.s

        def __repr__(self):
            return "<HTML>"

    ipy = types.ModuleType("IPython")
    disp = types.ModuleType("IPython.display")
    disp.display = cap.display
    disp.Markdown = Markdown
    disp.HTML = HTML
    ipy.display = disp
    ipy.get_ipython = lambda: None  # matplotlib probes these two
    ipy.version_info = (9, 0, 0)
    sys.modules["IPython"] = ipy
    sys.modules["IPython.display"] = disp


def run_cell(src: str, ns: dict, cap: Capture) -> list[dict]:
    cap.outputs = []
    tree = ast.parse(src)
    last_expr = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = ast.Expression(tree.body.pop().value)
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        exec(compile(tree, "<cell>", "exec"), ns)
        result = eval(compile(last_expr, "<cell>", "eval"), ns) if last_expr else None
    outs = []
    if stdout.getvalue():
        outs.append({"output_type": "stream", "name": "stdout", "text": stdout.getvalue()})
    outs.extend(cap.outputs)
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
        outs.append(
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": "<Figure>"},
            }
        )
        plt.close(fig)
    if result is not None:
        outs.append({"output_type": "execute_result", "metadata": {}, "data": mime_bundle(result)})
    return outs


def lines(s: str) -> list[str]:
    parts = s.splitlines(keepends=True)
    return parts


def build(src_path: Path, out_path: Path) -> None:
    cells = parse_percent(src_path.read_text())
    cap = Capture()
    plt.switch_backend("Agg")
    install_fake_ipython(cap)
    os.chdir(out_path.parent)  # Jupyter runs with cwd = the notebook's folder
    ns: dict = {"__name__": "__main__"}
    nb_cells, count = [], 0
    t0 = time.time()
    for kind, src in cells:
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines(expand_sources(src))})
            continue
        count += 1
        t = time.time()
        outs = run_cell(src, ns, cap)
        for o in outs:
            if o.get("output_type") == "execute_result":
                o["execution_count"] = count
            if o.get("output_type") == "stream":
                o["text"] = lines(o["text"])
        nb_cells.append(
            {"cell_type": "code", "execution_count": count, "metadata": {}, "outputs": outs, "source": lines(src)}
        )
        print(f"  cell {count:2d} ok ({time.time() - t:5.1f}s)", file=sys.stderr)
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": sys.version.split()[0]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out_path} in {time.time() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    src = Path(sys.argv[1]).resolve()
    out = REPO / "notebooks" / (src.stem + ".ipynb")
    build(src, out)
