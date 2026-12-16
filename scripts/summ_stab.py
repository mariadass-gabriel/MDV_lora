import json, glob, sys
rows = []
for f in sorted(glob.glob(sys.argv[1])):
    r = json.load(open(f))
    c = r["cfg"]; t = r["train"]
    e = r.get("eval", {})
    ts = t["theta_stats"][-1] if t["theta_stats"] else {}
    print(f"{c['method']:7s} lr={c['hp']['lr']:<7g} nan={t['nan']!s:5} loss_last10={t['final_loss']} cal_nll_T={e.get('cal_nll_T')} acc={e.get('cal_acc')} step_t={t['step_time_median']} vt/c p05/50/95={ts.get('p05')},{ts.get('p50')},{ts.get('p95')} clip={ts.get('frac_clip')} tcap={ts.get('frac_tensor_cap')}")
