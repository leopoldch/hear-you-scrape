"""Wait for X8, then run X9."""
import os, runpy, time
from pathlib import Path
pid = int((Path.home() / "hys-explore/logs/x8.pid").read_text())
while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
    time.sleep(30)
print("x8 ended, starting x9", flush=True)
runpy.run_path(str(Path.home() / "hys-explore/x9_words_plus_family.py"), run_name="__main__")
