"""Wait for X7, then run X8."""
import os, runpy, time
from pathlib import Path
pid = int((Path.home() / "hys-explore/logs/x7.pid").read_text())
while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
    time.sleep(30)
print("x7 ended, starting x8", flush=True)
runpy.run_path(str(Path.home() / "hys-explore/x8_descriptions_batch64.py"), run_name="__main__")
