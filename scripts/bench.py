import sys, time, json, psutil, os
import torch
sys.path.insert(0, ".")
from src.data import train_subset, collate, val_halves
from src.model import LoraLM, DEVICE, predict_logits
dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[1]]
bs = int(sys.argv[2])
ex = train_subset("obqa", 200, 900)
print("len moyenne", sum(len(s) for s in ex.ids)/len(ex), "max", max(len(s) for s in ex.ids))
m = LoraLM(base_dtype=dt, seed=900)
opt = torch.optim.AdamW(m.lora_params(), lr=3e-4)
times = []
losses = []
for step in range(20):
    idx = list(range(step*bs % 200, step*bs % 200 + bs))
    ids, mask, lens, y, K = collate(ex, idx, DEVICE)
    t0 = time.time()
    z = m.logits(ids, mask, lens, K)
    loss = torch.nn.functional.cross_entropy(z, y)
    opt.zero_grad(); loss.backward(); opt.step()
    torch.mps.synchronize()
    times.append(time.time() - t0); losses.append(float(loss))
print(sys.argv[1], "bs", bs, "temps/pas (median après 3)", sorted(times[3:])[len(times[3:])//2], "loss", losses[0], "->", losses[-1], "nan:", any(l != l for l in losses))
print("mem driver Go", torch.mps.driver_allocated_memory()/1e9, "current", torch.mps.current_allocated_memory()/1e9, "rss Go", psutil.Process(os.getpid()).memory_info().rss/1e9)
va, vb = val_halves("obqa")
t0 = time.time(); z = predict_logits(m, vb); torch.mps.synchronize()
print("pred", len(vb), "ex en", time.time()-t0, "s")
