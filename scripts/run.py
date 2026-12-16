"""Un run = un processus : python scripts/run.py --config configs/<run>.json  (reprise : JSON final présent -> rien à faire)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch  # noqa: E402

from src import runner  # noqa: E402
from src.model import flat  # noqa: E402


def add_clock(dt):
    f = ROOT / "results" / "clock.json"
    c = json.loads(f.read_text()) if f.exists() else {"active_seconds": 0.0}
    c["active_seconds"] += dt
    f.write_text(json.dumps(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    out_dir = ROOT / cfg.get("out", "results/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg['name']}.json"
    if out.exists():
        print("déjà fait :", out)
        return
    runner.CKPT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, opt, info = runner.train(cfg)
    res = dict(cfg=cfg, train=info)
    ck = {}
    if info["nan"]:
        res["status"] = "nan"
    else:
        ck["theta"] = flat(model.lora_params()).cpu()
        ck["theta0"] = model.theta0
        if cfg.get("save_fisher"):
            from src.data import train_subset
            from src.predict import fisher_diag
            ck["fisher"] = fisher_diag(model, train_subset(cfg.get("task", "obqa"), min(256, cfg["n_train"]), cfg["seed"])).cpu()
        if cfg["method"] in ("ucbopt", "adapt", "diag", "d"):
            ck["c"] = opt.curvature_flat().cpu()
            ck["vt"] = opt.vartheta_flat().cpu()
        if cfg["method"] == "ivon":
            ck["c"] = (opt.param_groups[0]["hess"] + opt.param_groups[0]["weight_decay"]).cpu()
        torch.save(ck, runner.CKPT / f"{cfg['name']}.pt")
        res["status"] = "ok"
        res["eval"] = runner.evaluate(cfg, model, opt)
        if cfg["method"] == "adamw" and cfg.get("also_laplace"):
            res["laplace"] = runner.laplace_eval(cfg, model)
        res["peak_mem_after_eval"] = runner.mem_gb()
    res["wall_time"] = time.time() - t0
    out.write_text(json.dumps(res, indent=1, default=float))
    add_clock(res["wall_time"])
    print("écrit", out, res["status"], f"{res['wall_time']:.0f}s")


if __name__ == "__main__":
    main()
