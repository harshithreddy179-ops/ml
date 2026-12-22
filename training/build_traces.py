"""Records small programs running in real Python, one line at a time, for the step-through lab.

    python3 training/build_traces.py [--update]

For every step it stores the next line, each function's names, the lists, dictionaries and objects those
names point to, and what has been printed. The site replays this. It never runs Python itself.
"""
import io
import json
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "data" / "traces.json"

PROGRAMS = {
    "names": ("Names are tags", """
a = 5
b = a
a = a + 3
word = "ml"
word = word * 2
print(a, b, word)
"""),
    "loop": ("A loop with a decision", """
marks = [55, 80, 72]
passed = 0
for m in marks:
    if m >= 60:
        passed += 1
print(passed, "passed")
"""),
    "alias": ("Two names, one list", """
a = [1, 2]
b = a
c = a[:]
b.append(3)
c.append(9)
print(a, b, c)
"""),
    "largest": ("Find the largest", """
marks = [55, 90, 72]
best = marks[0]
for m in marks:
    if m > best:
        best = m
print(best)
"""),
    "calls": ("A function calls another", """
def mean(values):
    total = sum(values)
    return total / len(values)

def spread(values):
    m = mean(values)
    gaps = [abs(v - m) for v in values]
    return mean(gaps)

result = spread([2, 4, 9])
print(result)
"""),
    "recursion": ("A function calls itself", """
def factorial(n):
    if n <= 1:
        return 1
    smaller = factorial(n - 1)
    return n * smaller

answer = factorial(4)
print(answer)
"""),
    "counting": ("Count words with a dictionary", """
text = "to be or not to be"
counts = {}
for word in text.split():
    counts[word] = counts.get(word, 0) + 1
print(counts)
"""),
    "errors": ("What an exception does", """
def parse(text):
    try:
        value = int(text)
    except ValueError:
        value = None
    return value

results = []
for item in ["12", "x", "7"]:
    results.append(parse(item))
print(results)
"""),
    "objects": ("Objects keep their own data", """
class Scaler:
    def __init__(self, factor):
        self.factor = factor
    def apply(self, x):
        return x * self.factor

double = Scaler(2)
triple = Scaler(3)
y = double.apply(5)
y = triple.apply(y)
print(y)
"""),
}


def record(code):
    steps, out, seen = [], io.StringIO(), {}
    program = compile(code, "<trace>", "exec")

    def snap(frame, returned=None):
        heap, frames = {}, []

        def point(value):
            if isinstance(value, (list, dict, set)) or type(value).__module__ == "__main__" and not isinstance(value, type):
                ref = seen.setdefault(id(value), len(seen) + 1)
                keep.append(value)
                if str(ref) not in heap:
                    heap[str(ref)] = None
                    if isinstance(value, dict):
                        heap[str(ref)] = ["dict", [[repr(k), point(v)] for k, v in value.items()]]
                    elif isinstance(value, (list, set)):
                        heap[str(ref)] = [type(value).__name__, [[i, point(v)] for i, v in enumerate(value)]]
                    else:
                        heap[str(ref)] = [type(value).__name__, [[k, point(v)] for k, v in vars(value).items()]]
                return ref
            return repr(value)

        f = frame
        while f and f.f_code.co_filename == "<trace>":
            names = [[k, point(v)] for k, v in f.f_locals.items() if not k.startswith("__") and not callable(v)]
            if f.f_code.co_name not in ("<listcomp>", "Scaler"):
                frames.insert(0, ["" if f.f_code.co_name == "<module>" else f.f_code.co_name, names])
            f = f.f_back
        return {"line": frame.f_lineno, "frames": frames, "heap": heap, "out": out.getvalue(), **({"returned": returned} if returned is not None else {})}

    keep = []

    def watch(frame, event, arg):
        if frame.f_code.co_filename != "<trace>" or frame.f_code.co_name == "Scaler":
            return None
        if event == "line":
            steps.append(snap(frame))
        elif event == "return" and frame.f_code.co_name != "<module>":
            steps.append(snap(frame, repr(arg)))
        return watch

    space = {"__name__": "__main__"}
    old, sys.stdout = sys.stdout, out
    sys.settrace(watch)
    try:
        exec(program, space)
    finally:
        sys.settrace(None)
        sys.stdout = old
    # one last picture, after the final line has run
    class Done:
        pass
    end = Done()
    end.f_code, end.f_locals, end.f_back, end.f_lineno = program, {k: v for k, v in space.items() if k != "__builtins__"}, None, 0
    steps.append(snap(end))
    # drop repeats that would look like nothing happened
    return [s for i, s in enumerate(steps) if i == 0 or s != steps[i - 1]]


result = {name: {"title": title, "code": code.strip("\n"), "steps": record(code.strip("\n"))} for name, (title, code) in PROGRAMS.items()}
text = json.dumps(result, separators=(",", ":")) + "\n"
same = OUT.exists() and OUT.read_text() == text
if "--update" in sys.argv:
    OUT.write_text(text)
print({k: len(v["steps"]) for k, v in result.items()}, len(text), "bytes", "" if same or "--update" in sys.argv else "OUT OF DATE")
sys.exit(not same and "--update" not in sys.argv)
