"""Lance pytest et écrit le résultat dans results/tests.json (lu par le tableau des critères)."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/"], cwd=ROOT, capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1]
    count = lambda w: int(m.group(1)) if (m := re.search(rf"(\d+) {w}", last)) else 0
    res = dict(returncode=r.returncode, passed=count("passed"), failed=count("failed"), summary=last)
    (ROOT / "results/tests.json").write_text(json.dumps(res, indent=1))
    print(last)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
