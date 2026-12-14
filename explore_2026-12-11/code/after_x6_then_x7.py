"""Wait for the X6 job to end, then run X7 in this process (keeps the GPU busy with one job at a time)."""
import os, runpy, time
from pathlib import Path
pid = int((Path.home() / "hys-explore/logs/x6.pid").read_text())
while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
    time.sleep(30)
print("x6 ended, starting x7", flush=True)
runpy.run_path(str(Path.home() / "hys-explore/x7_descriptions_centering.py"), run_name="__main__")
