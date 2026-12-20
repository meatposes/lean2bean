#!/usr/bin/env python3
"""leancheck: the lead agent's validation of a Lean proof file (SKILL.md, "Delegated Lean authoring").

Checks, per file:
  1. it compiles with NO warnings and no errors (unused binders, sorry, deprecation all fail);
  2. every theorem's `#print axioms` passes the policy: propext, Classical.choice, Quot.sound,
     plus `<thm>._native.bv_decide.ax_*` only in B-gate files (default glob: Bits*.lean);
  3. with --brief, every headline statement in the brief (a theorem whose body is `sorry`)
     appears unchanged (whitespace-normalised) in the file;
  4. every `hA<NNN>` a theorem's docstring names is a binder in its signature.
  5. at least one theorem in the file has parameters (a file of transcribed literals restates a diff).
Advisory (printed, not failing): theorems with no binders closed by decide/rfl (transcribed
literals: a smoke test at best, never a headline), and files with no theorem named *mutant*.

Usage (run where `lake` is on PATH, e.g. after exporting ELAN_HOME/bin):
  leancheck.py [--lean-dir DIR] [--bv-glob GLOB] FILE[:BRIEF] ...
Exit status 0 only if every file passes 1-5.
"""
import argparse, fnmatch, os, re, subprocess, sys, tempfile

STD = {"propext", "Classical.choice", "Quot.sound"}
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable)\s+)*theorem\s+([^\s:({\[]+)", re.M)


def find_lean_dir(path):
    d = os.path.dirname(os.path.abspath(path))
    while d != "/":
        if os.path.exists(os.path.join(d, "lakefile.lean")) or os.path.exists(os.path.join(d, "lakefile.toml")):
            return d
        d = os.path.dirname(d)
    sys.exit(f"leancheck: no lakefile above {path}; pass --lean-dir")


def strip_comments_keep_lines(src):
    """Blank out comments (keeping docstrings) so regexes do not match commented code."""
    out, i, n = [], 0, len(src)
    while i < n:
        if src.startswith("/--", i):
            j = src.find("-/", i + 3); j = n if j < 0 else j + 2
            out.append(src[i:j]); i = j
        elif src.startswith("/-", i):
            j = src.find("-/", i + 2); j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j])); i = j
        elif src.startswith("--", i):
            j = src.find("\n", i); j = n if j < 0 else j
            out.append(" " * (j - i)); i = j
        else:
            out.append(src[i]); i += 1
    return "".join(out)


def theorems(src):
    """[(full_name, signature_text, docstring, body_head)] with namespace tracking."""
    clean = strip_comments_keep_lines(src)
    res, ns = [], []
    events = [(m.start(), "ns", m.group(1)) for m in re.finditer(r"^namespace\s+(\S+)", clean, re.M)]
    events += [(m.start(), "end", m.group(1)) for m in re.finditer(r"^end\b[ \t]*(\S*)", clean, re.M)]
    events += [(m.start(), "sec", None) for m in re.finditer(r"^section\b", clean, re.M)]
    events += [(m.start(), "thm", m) for m in DECL.finditer(clean)]
    stack = []
    for pos, kind, val in sorted(events, key=lambda e: e[0]):
        if kind == "ns":
            stack.append(("ns", val))
        elif kind == "sec":
            stack.append(("sec", None))
        elif kind == "end":
            if stack:
                stack.pop()
        else:
            m = val
            name = m.group(1)
            prefix = ".".join(v for k, v in stack if k == "ns")
            full = f"{prefix}.{name}" if prefix and not name.startswith("_root_.") else name.replace("_root_.", "")
            rest = clean[m.start():]
            k = rest.find(":=")
            sig = rest[:k] if k >= 0 else rest
            body = rest[k + 2:k + 200] if k >= 0 else ""
            before = clean[:m.start()].rstrip()
            doc = ""
            if before.endswith("-/"):
                s = before.rfind("/--")
                if s >= 0:
                    doc = before[s:]
            res.append((full, sig, doc, body))
    return res


def norm(s):
    return " ".join(s.split())


def check(path, brief, lean_dir, bv_glob):
    fails, notes = [], []
    src = open(path).read()
    thms = theorems(src)
    is_bv = fnmatch.fnmatch(os.path.basename(path), bv_glob)
    # 1 + 2: compile a copy with #print axioms appended (line numbers of the original are kept)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as t:
        t.write(src + "\n\n" + "\n".join(f"#print axioms {n}" for n, *_ in thms) + "\n")
        tmp = t.name
    try:
        p = subprocess.run(["lake", "env", "lean", tmp], cwd=lean_dir, capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    out = (p.stdout + p.stderr).replace(tmp, path)
    for line in out.splitlines():
        if re.search(r":\d+:\d+: (warning|error):", line):
            fails.append("compile: " + line.strip())
    seen = set()
    for m in re.finditer(r"'([^']+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", out):
        name, axs = m.group(1), [a.strip() for a in (m.group(2) or "").split(",") if a.strip()]
        seen.add(name)
        bad = [a for a in axs if a not in STD and not (is_bv and "._native.bv_decide.ax_" in a)]
        if bad:
            fails.append(f"axioms: {name}: {', '.join(bad)}")
        if is_bv and any("bv_decide.ax_" in a for a in axs):
            notes.append(f"{name}: trusts the compiled LRAT check (bv_decide axiom); name it in the report")
    for n, *_ in thms:
        if n not in seen:
            fails.append(f"axioms: no #print axioms result for {n} (name resolution failed?)")
    if p.returncode != 0 and not any(f.startswith("compile:") for f in fails):
        fails.append(f"compile: lean exited {p.returncode}: {out.strip()[-400:]}")
    # 3: statements unchanged vs brief
    if brief:
        got = {n: norm(sig) for n, sig, _, _ in thms}
        for n, sig, _, body in theorems(open(brief).read()):
            if not re.match(r"\s*(by\s+)?sorry\b", body):
                continue
            if n not in got:
                fails.append(f"brief: headline {n} missing")
            elif got[n] != norm(sig):
                fails.append(f"brief: headline {n} statement changed")
    # 4: hA ids in docstrings must be binders; advisory checks
    for n, sig, doc, body in thms:
        for h in sorted(set(re.findall(r"hA\d+", doc))):
            if not re.search(rf"[({{\[]\s*{h}\b[^:]*:", sig):
                fails.append(f"hyp: {n}: docstring names {h} but it is not a binder")
        has_binder = re.search(r"[({\[]", sig.split(":", 1)[0] if ":" in sig else sig)
        if not has_binder and re.match(r"\s*(by\s+)?(decide|rfl)\b", body):
            notes.append(f"{n}: no parameters, closed by decide/rfl: transcribed literal, smoke test at best")
    literal = [n for n, *_ in thms if any(x.startswith(n + ":") for x in notes)]
    if thms and len(literal) == len(thms):
        fails.append("quantifier: no theorem ranges over anything; the file restates a diff")
    if thms and not any("mutant" in n.lower() for n, *_ in thms):
        notes.append("no theorem named *mutant*: show the model rejects a plausible wrong change")
    return fails, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="FILE or FILE:BRIEF")
    ap.add_argument("--lean-dir")
    ap.add_argument("--bv-glob", default="Bits*.lean")
    a = ap.parse_args()
    ok = True
    for spec in a.files:
        path, _, brief = spec.partition(":")
        fails, notes = check(path, brief or None, a.lean_dir or find_lean_dir(path), a.bv_glob)
        print(f"{'PASS' if not fails else 'FAIL'}  {path}")
        for f in fails:
            print("  FAIL", f)
        for x in notes:
            print("  note", x)
        ok &= not fails
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
