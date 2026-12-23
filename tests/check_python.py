"""Runs every Python block in the lessons and compares what it prints with the page.

    python3 tests/check_python.py                       check all of them
    python3 tests/check_python.py convolution titanic   check only these lessons and projects
    python3 tests/check_python.py --update [names]      rewrite the output blocks from real runs, and rebuild notebooks/

README.md lists the packages. Programs that use PyTorch run with the interpreter named in the
environment variable TORCH_PYTHON, if there is one. Every lesson runs in an empty folder of its own.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAIR = re.compile(r"```python([^\n]*)\n(.*?)\n```\n\n```output\n(.*?)```", re.S)
update = "--update" in sys.argv
only = {name for name in sys.argv[1:] if not name.startswith("--")}
failures = count = 0


def run_python(code, folder, *flags):
    """Runs one program in a folder, where the files of the lesson's earlier programs still are."""
    torch = re.search(r"^\s*(?:import|from) (?:torch|torchvision|transformers|tokenizers|peft|torchao|faiss|sentence_transformers|mcp|diffusers)\b", code, re.M)
    python = os.environ.get("TORCH_PYTHON", sys.executable) if torch else sys.executable
    env = {**os.environ, "MPLBACKEND": "agg", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"}  # more threads would add up in another order and change the last digits
    return subprocess.run([python, *flags, "-c", code.replace(DATA, (ROOT / "assets/data").as_uri() + "/").replace(PHOTOS, (ROOT / "assets/photos").as_uri() + "/")], capture_output=True, text=True, timeout=600, env=env, cwd=folder)


def clock(text):
    """How long something took differs from run to run, so it is not compared."""
    return re.sub(r"[\d.]+(?= seconds)", "?", text)


def pages(folder, pattern):
    return [path for path in sorted(pattern(folder)) if not only or path.stem in only]


def notebook(title, blocks):
    cell = lambda kind, text: {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **({"execution_count": None, "outputs": []} if kind == "code" else {})}
    cells = [cell("markdown", f"# {title}\n\nCode from the MINDCRAFT lesson. Predict what each cell prints before you run it.")]
    for name, code in blocks:
        cells += [cell("markdown", f"## {name}"), cell("code", code)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


DATA = "https://raw.githubusercontent.com/harshithreddy179-ops/ml/main/assets/data/"  # lessons read this, tests read the local copy
PHOTOS = DATA.replace("/data/", "/photos/")

PROJECT = re.compile(r"```(starter|tests)[^\n]*\n(.*?)\n```", re.S)
for path in pages(ROOT / "content" / "projects", lambda f: f.glob("*.md")):  # the solution must pass the tests, and the starter must not
    text = path.read_text()
    parts = dict(PROJECT.findall(text))
    answer = PAIR.search(text) or re.search(r"```python([^\n]*)\n(.*?)\n```", text, re.S)
    count += 1
    for code, wanted in [(answer.group(2), True), (parts["starter"], False)]:
        with tempfile.TemporaryDirectory() as folder:
            result = run_python(code + "\n" + parts["tests"], folder)
        if (result.returncode == 0) != wanted:
            failures += 1
            print(f"FAIL {path.name}: the {'solution fails' if wanted else 'starter already passes'}\n{result.stderr[-800:]}")
    if update:
        title = path.stem.replace("-", " ").capitalize()
        book = notebook(f"Project: {title}", [("Your code", parts["starter"]), ("Tests: do not change these", parts["tests"])])
        book["cells"][0]["source"] = [f"# Project: {title}\n", "\n", f"The full description, with hints, is at https://mindcraft-ml.vercel.app/#/projects/{path.stem}"]
        (ROOT / "notebooks" / f"project-{path.stem}.ipynb").write_text(json.dumps(book, indent=1) + "\n")

for path in pages(ROOT / "content", lambda f: f.rglob("*.md")):
    text = path.read_text()
    if update:  # a new Python block gets an empty output block, filled in below
        text = re.sub(r"(```python[^\n]*\n(?:(?!```).)*\n```\n)(?!\n```output)", r"\1\n```output\n```\n", text, flags=re.S)
    blocks = []
    folder = tempfile.TemporaryDirectory()

    def run(match):
        global failures, count
        title, code, expected = match.groups()
        count += 1
        blocks.append((title.strip(), code))
        result = run_python(code, folder.name, "-W", "error::DeprecationWarning:__main__")
        if result.returncode:
            failures += 1
            print(f"FAIL {path.name}:{title}\n{result.stderr}")
            return match.group(0)
        if update:
            return f"```python{title}\n{code}\n```\n\n```output\n{result.stdout.rstrip()}\n```"
        if clock(result.stdout.rstrip()) != clock(expected.rstrip()):
            failures += 1
            print(f"FAIL {path.name}:{title}\n--- page\n{expected}\n--- actual\n{result.stdout}")
        return match.group(0)

    new = PAIR.sub(run, text)
    folder.cleanup()
    if text.count("```python") != len(blocks):
        failures += 1
        print(f"FAIL {path.name}: a Python block has no output block after it")
    if update:
        path.write_text(new)
    if update and blocks and path.parent.name != "projects":
        (ROOT / "notebooks").mkdir(exist_ok=True)
        (ROOT / "notebooks" / f"{path.stem}.ipynb").write_text(json.dumps(notebook(path.stem.replace("-", " ").capitalize(), blocks), indent=1) + "\n")

print(f"{count - failures} of {count} Python blocks {'updated' if update else 'match the page'}")
sys.exit(bool(failures))
