"""Upload explore code to ~/hys-explore on the hub and launch one job detached.

usage: launch.py NAME SCRIPT        (e.g. launch.py x1 x1_attention_pool.py)
       launch.py status
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "hear-you-scrape/tools"))
from jx import run  # noqa: E402

HERE = Path(__file__).parent

if sys.argv[1] == "status":
    run("""
import pathlib, os, subprocess
logs = pathlib.Path.home() / "hys-explore/logs"
for f in sorted(logs.glob("*.pid")):
    pid = int(f.read_text()); alive = os.path.exists(f"/proc/{pid}")
    print("==", f.stem, pid, "RUNNING" if alive else "finished")
    print(subprocess.run(["tail", "-n", "4", str(logs / (f.stem + ".log"))], capture_output=True, text=True).stdout)
print(subprocess.run("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)
""", 120)
    sys.exit()

name, script = sys.argv[1], sys.argv[2]
files = {p.name: p.read_text() for p in HERE.glob("*.py") if p.name != "launch.py"}
run(f"""
import pathlib, subprocess, sys
home = pathlib.Path.home() / "hys-explore"; (home / "logs").mkdir(parents=True, exist_ok=True)
for n, t in {files!r}.items():
    (home / n).write_text(t)
log = open(home / "logs" / "{name}.log", "w")
p = subprocess.Popen([sys.executable, "-u", str(home / "{script}")], stdout=log, stderr=subprocess.STDOUT,
                     cwd=str(home), start_new_session=True, env={{**__import__("os").environ, "PYTHONPATH": str(home)}})
(home / "logs" / "{name}.pid").write_text(str(p.pid))
print("launched {name}", p.pid)
""", 120)
