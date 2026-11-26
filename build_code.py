import ast, os, sysconfig
root = sysconfig.get_paths()["stdlib"]; out=[]; n=0
for dp, dn, fn in sorted(os.walk(root)):
    if "test" in dp or "idlelib" in dp: continue
    for f in sorted(fn):
        if not f.endswith(".py"): continue
        try: t = ast.parse(open(os.path.join(dp,f),encoding="utf-8").read())
        except Exception: continue
        for node in ast.walk(t):
            b = getattr(node, "body", None)
            if isinstance(b, list) and b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0],"value",None), ast.Constant) and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
        out.append(ast.unparse(t)); n += len(out[-1])
        if n > 2_200_000: break
    if n > 2_200_000: break
s = "".join(c for c in "\n".join(out) if 32 <= ord(c) < 127 or c == "\n")
open("data/code.txt","w").write(s); print(len(s))
