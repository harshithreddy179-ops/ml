"""The five kinds of practice problem. Nothing here states an output: build.py runs the code and records it."""
from dataclasses import dataclass


@dataclass
class Topic:
    id: str
    title: str
    lesson: str
    problems: list
    writing: list


def predict(id, level, prompt, code, explain):
    return dict(kind="predict", id=id, level=level, prompt=prompt, code=code, explain=explain)


def fill(id, level, prompt, code, answers, explain, slips=None):
    """`code` has one ___. Every answer must give the same output as the first; every slip must not."""
    return dict(kind="fill", id=id, level=level, prompt=prompt, code=code, answers=answers, explain=explain, slips=slips or {})


def order(id, level, prompt, lines, explain):
    """Lines in a correct order. build.py tries every other order and records all that also work."""
    return dict(kind="order", id=id, level=level, prompt=prompt, lines=lines, explain=explain)


def bug(id, level, prompt, code, line, fixed, explain, loops=False):
    """`line` counts from 1. Replacing it with `fixed` must change what happens."""
    return dict(kind="bug", id=id, level=level, prompt=prompt, code=code, line=line, fixed=fixed, explain=explain, loops=loops)


def write(id, prompt, starter, tests, solution):
    """Done in a notebook. The solution must pass the tests and the starter must fail them."""
    return dict(kind="write", id=id, prompt=prompt, starter=starter, tests=tests, solution=solution)
