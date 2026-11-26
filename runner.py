import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
cfgs = json.load(open(sys.argv[1])); P = int(sys.argv[2]) if len(sys.argv) > 2 else 3
def go(c):
    with open(f"results/{c['name']}.log", "w") as f:
        subprocess.run([".venv/bin/python", "dsp.py", "--cfg", json.dumps(c)], stdout=f, stderr=subprocess.STDOUT)
    return c["name"]
with ThreadPoolExecutor(P) as ex:
    for n in ex.map(go, cfgs): print("done", n, flush=True)
