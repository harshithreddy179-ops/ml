"""Runs every Python block in the lessons and compares what it prints with the page.

    python3 tests/check_python.py            check
    python3 tests/check_python.py --update   rewrite the output blocks from real runs, and rebuild notebooks/

Needs numpy, scipy and scikit-learn.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAIR = re.compile(r"```python([^\n]*)\n(.*?)\n```\n\n```output\n(.*?)```", re.S)
update = "--update" in sys.argv
failures = count = 0


def notebook(title, blocks):
    cell = lambda kind, text: {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **({"execution_count": None, "outputs": []} if kind == "code" else {})}
    cells = [cell("markdown", f"# {title}\n\nCode from the MINDCRAFT lesson. Predict what each cell prints before you run it.")]
    for name, code in blocks:
        cells += [cell("markdown", f"## {name}"), cell("code", code)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


for path in sorted((ROOT / "content").rglob("*.md")):
    text = path.read_text()
    blocks = []

    def run(match):
        global failures, count
        title, code, expected = match.groups()
        count += 1
        blocks.append((title.strip(), code))
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        if result.returncode:
            failures += 1
            print(f"FAIL {path.name}:{title}\n{result.stderr}")
            return match.group(0)
        if update:
            return f"```python{title}\n{code}\n```\n\n```output\n{result.stdout.rstrip()}\n```"
        if result.stdout.rstrip() != expected.rstrip():
            failures += 1
            print(f"FAIL {path.name}:{title}\n--- page\n{expected}\n--- actual\n{result.stdout}")
        return match.group(0)

    new = PAIR.sub(run, text)
    if text.count("```python") != len(blocks):
        failures += 1
        print(f"FAIL {path.name}: a Python block has no output block after it")
    if update and new != text:
        path.write_text(new)
    if update and blocks:
        (ROOT / "notebooks").mkdir(exist_ok=True)
        (ROOT / "notebooks" / f"{path.stem}.ipynb").write_text(json.dumps(notebook(path.stem.replace("-", " ").capitalize(), blocks), indent=1) + "\n")

print(f"{count - failures} of {count} Python blocks {'updated' if update else 'match the page'}")
sys.exit(bool(failures))
