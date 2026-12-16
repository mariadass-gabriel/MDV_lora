import json, glob, sys
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "results/pilot/pilot_*.json")):
    r = json.load(open(f)); e = r["eval"]; t = r["train"]; k = r["cfg"]["name"]
    pm = t["peak_mem"]
    print(f"{k:14s} step={t['step_time_median']:.3f}s train={t['train_time']:.0f}s loss={t['final_loss']:.3f} mem(rss/mps)={pm['rss']:.1f}/{pm['mps']:.1f}Go T_map={e['T_map']:.2f} eval={e['eval_time']:.0f}s wall={r['wall_time']:.0f}s")
    for tag in ("map", "lin"):
        if tag in e:
            x = e[tag]
            print(f"   {tag}: nll={x['nll_id']:.3f} acc={x['acc_id']:.3f} ece={x['ece_id']:.3f} auroc={x['auroc_ood']:.3f} aurc_wc={x['aurc_worstcase']:.3f} aurc_ms={x['aurc_maxsoftmax']:.3f} nll_shift={x['nll_shift']:.3f} q4={x['nll_quant4']:.3f}" + (f" s2={e['s2']:g} T_lin={e['T_lin']:.2f}" if tag == "lin" else ""))
    if "laplace" in r:
        l = r["laplace"]; x = l["lin"]
        print(f"   laplace: nu={l['nu']} nll={x['nll_id']:.3f} auroc={x['auroc_ood']:.3f} aurc_wc={x['aurc_worstcase']:.3f} s2={l['s2']:g} fisher_t={l['fisher_time']:.1f}s")
    ts = t["theta_stats"]
    if ts:
        a = ts[-1]
        print(f"   theta/c final: p05={a['p05']:.3f} p50={a['p50']:.3f} p95={a['p95']:.3f} hors[0.1,0.9]={a['frac_outside']:.2f} " + " ".join(f"{kk}={a[kk]:.3g}" for kk in ("frac_clip", "frac_tensor_cap", "global_cap", "frac_at_cap") if kk in a))
