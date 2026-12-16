#!/usr/bin/env bash
# À lancer UNE FOIS par l'utilisateur, avant Claude Code. Installe l'environnement et télécharge modèles et données en local.
set -euo pipefail
cd "$(dirname "$0")"
PY=/opt/homebrew/bin/python3.12
[ -x "$PY" ] || { echo "Python arm64 absent : lance d'abord  brew install python@3.12"; exit 1; }
[ "$("$PY" -c 'import platform;print(platform.machine())')" = "arm64" ] || { echo "Ce Python n'est pas arm64."; exit 1; }
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip freeze > requirements.lock.txt
export HF_HOME="$PWD/hf_cache"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
from datasets import load_dataset
for m in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]:
    snapshot_download(m)
os.makedirs("data", exist_ok=True)
def save(name, *args, **kw):
    ds = load_dataset(*args, **kw)
    ds.save_to_disk(os.path.join("data", name))
    print("ok", name, ds)
save("obqa", "allenai/openbookqa", "main")
save("arc_easy", "allenai/ai2_arc", "ARC-Easy")
save("arc_challenge", "allenai/ai2_arc", "ARC-Challenge")
save("winogrande_s", "allenai/winogrande", "winogrande_s")
save("boolq", "google/boolq")
from datasets import DatasetDict
mm = DatasetDict({sp: load_dataset("cais/mmlu", "all", split=sp) for sp in ["validation", "test"]})
mm.save_to_disk("data/mmlu"); print("ok mmlu", mm)
PY
python - <<'PY'
import torch
print("MPS disponible :", torch.backends.mps.is_available())
PY
pip check || true
echo "Installation terminée."
