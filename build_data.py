# Build two local text domains from the Python stdlib (no downloads):
#  A = English prose (docstrings), B = Python code (docstrings/comments stripped)
import ast, io, os, sys, tokenize, sysconfig, random
root = sysconfig.get_paths()["stdlib"]
prose, code = [], []
files = []
for dp, dn, fn in os.walk(root):
    if "test" in dp or "site-packages" in dp or "idlelib" in dp: continue
    files += [os.path.join(dp, f) for f in fn if f.endswith(".py")]
files.sort()
for f in files:
    try: src = open(f, encoding="utf-8").read(); tree = ast.parse(src)
    except Exception: continue
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef, ast.Module)):
            d = ast.get_docstring(node)
            if d and len(d) > 80 and sum(c.isalpha() for c in d) / len(d) > 0.7:
                prose.append(" ".join(d.split()))
    try:
        out = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT: continue
            out.append(tok)
        s = tokenize.untokenize(out)
        s = "\n".join(l for l in s.splitlines() if l.strip() and not l.strip().startswith(('"""', "'''")))
        code.append(s)
    except Exception: pass
ok = lambda s: "".join(c for c in s if 32 <= ord(c) < 127 or c == "\n")
A = ok("\n".join(prose)); B = ok("\n".join(code))
print(len(prose), len(A), len(B))
open("data/prose.txt", "w").write(A); open("data/code.txt", "w").write(B[:len(A)*2])
