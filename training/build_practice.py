"""Runs every practice problem and writes what the site and the notebooks need.

    python3 training/build_practice.py           check that nothing has changed
    python3 training/build_practice.py --update  write assets/data/practice.json and notebooks/practice-*.ipynb

Needs NumPy, pandas, Matplotlib, scikit-learn and PyTorch.

No output is typed by hand: predictions come from running the code. Every accepted answer is run, every
listed slip is shown to be wrong, and every order of the lines is tried so that all correct ones count.
"""
import contextlib
import io
import itertools
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import warnings

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from practice import data_tools, machine_learning, python_basics, python_more  # noqa: E402

os.environ["MPLBACKEND"] = "Agg"
warnings.simplefilter("ignore")
LIMIT = 20_000


def run(code):
    """What the code prints, or None if it fails or never ends."""
    steps = 0

    def watch(frame, event, arg):
        nonlocal steps
        if frame.f_code.co_filename != "<problem>":
            return None
        steps += 1
        if steps > LIMIT:
            raise TimeoutError
        return watch

    out = io.StringIO()
    try:
        program = compile(code, "<problem>", "exec")
        with contextlib.redirect_stdout(out):
            sys.settrace(watch)
            try:
                exec(program, {"__name__": "__main__"})
            finally:
                sys.settrace(None)
    except BaseException:
        return None
    return out.getvalue().rstrip()


def build(topic, p):
    where = f"{topic.id}/{p['id']}"
    out = {k: p[k] for k in ("kind", "id", "level", "prompt", "code", "explain") if k in p}
    if p["kind"] == "predict":
        out["answer"] = run(p["code"])
        assert out["answer"], f"{where} prints nothing or fails"
    elif p["kind"] == "fill":
        assert p["code"].count("___") == 1, where
        out["answers"], out["slips"] = p["answers"], p["slips"]
        out["prints"] = run(p["code"].replace("___", p["answers"][0]))
        assert out["prints"], f"{where} fails"
        for a in p["answers"]:
            assert run(p["code"].replace("___", a)) == out["prints"], f"{where}: {a} is not equivalent"
        for a in p["slips"]:
            assert run(p["code"].replace("___", a)) != out["prints"], f"{where}: {a} is in fact right"
    elif p["kind"] == "order":
        lines = p["lines"]
        out["prints"] = run("\n".join(lines))
        assert out["prints"], f"{where} fails"
        head = 1 if lines[0].startswith(("import", "from")) else 0   # an import belongs on top; do not move it
        good = [[*range(head), *o] for o in itertools.permutations(range(head, len(lines)))
                if run("\n".join(lines[i] for i in [*range(head), *o])) == out["prints"]]
        out["lines"], out["orders"] = lines, good
    elif p["kind"] == "bug":
        lines = p["code"].split("\n")
        broken = run(p["code"])
        fixed = "\n".join([*lines[:p["line"] - 1], p["fixed"], *lines[p["line"]:]])
        out["prints"] = run(fixed)
        assert out["prints"], f"{where}: the fix fails"
        assert broken != out["prints"], f"{where}: nothing is wrong"
        out["line"], out["fixed"] = p["line"], p["fixed"]
    return out


def cell(kind, text, n):
    return {"cell_type": kind, "id": f"cell-{n}", "metadata": {}, "source": text.splitlines(keepends=True), **({"execution_count": None, "outputs": []} if kind == "code" else {})}


def notebook(topic):
    cells = [("markdown", f"# Practice: {topic.title}\n\nWrite each function, then run the cell. If nothing is printed except “All tests passed”, it works.\n\nPart of [MINDCRAFT](https://mindcraft-ml.vercel.app/#/practice/{topic.id}).")]
    for i, w in enumerate(topic.writing, 1):
        cells += [("markdown", f"## {i}. {w['prompt']}"), ("code", f"{w['starter']}\n\n\n# Tests: do not change these\n{w['tests']}\nprint(\"All tests passed\")")]
    return {"cells": [cell(kind, text, n) for n, (kind, text) in enumerate(cells)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main():
    topics = python_basics.TOPICS + python_more.TOPICS + data_tools.TOPICS + machine_learning.TOPICS
    files, home = {}, os.getcwd()
    result = []
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)
        for t in topics:
            assert len({p["id"] for p in t.problems + t.writing}) == len(t.problems) + len(t.writing), t.id
            for w in t.writing:
                ok = lambda body: subprocess.run([sys.executable, "-W", "ignore", "-c", f"{body}\n{w['tests']}"], capture_output=True, text=True)
                good = ok(w["solution"])
                assert good.returncode == 0, f"{t.id}/{w['id']}: {good.stderr}"
                assert ok(w["starter"]).returncode != 0, f"{t.id}/{w['id']}: the starter already passes"
            problems = [build(t, p) for p in t.problems]
            for name in os.listdir("."):
                os.remove(name)
            result.append({"id": t.id, "title": t.title, "lesson": t.lesson, "problems": problems, "writing": [{k: w[k] for k in ("id", "prompt", "starter", "tests", "solution")} for w in t.writing]})
            files[f"notebooks/practice-{t.id}.ipynb"] = json.dumps(notebook(t), indent=1, ensure_ascii=False) + "\n"
        os.chdir(home)
    files["assets/data/practice.json"] = json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
    files["js/data/practice-topics.js"] = "// Written by training/build_practice.py. Kept small so that search need not load every problem.\nexport const PRACTICE = " + json.dumps([[t["id"], t["title"], f"Short problems on {t['title']}, checked against real Python."] for t in result], ensure_ascii=False, indent=2) + ";\n"
    stale = [name for name, text in files.items() if not (ROOT / name).exists() or (ROOT / name).read_text() != text]
    if "--update" in sys.argv:
        for name in stale:
            (ROOT / name).write_text(files[name])
    print(f"{sum(len(t['problems']) for t in result)} problems and {sum(len(t['writing']) for t in result)} writing tasks in {len(result)} topics, all verified.", f"{len(stale)} files {'written' if '--update' in sys.argv else 'out of date'}")
    sys.exit(bool(stale) and "--update" not in sys.argv)


main()
