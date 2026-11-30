#!/usr/bin/env python3
"""Compare two `bozenai benchmark --url` outputs (oMLX vs bozenai): Markdown report + chart (HTML, PNG via headless Chrome).

usage: compare_report.py omlx.txt bozenai.txt [--out DIR] [--check omlx_check.txt]
"""
import math, os, re, subprocess, sys

def parse(path):
    gen, ctx = {}, {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(code|prose)\s+decode mean\s+([\d.]+) tok/s\s+median\s+([\d.]+).*time to first token\s+([\d.]+) ms", line)
        if m:
            gen[m[1]] = {"mean": float(m[2]), "median": float(m[3]), "ttft_ms": float(m[4])}
            continue
        m = re.match(r"\s*(code|prose)\s+(\d+)\s+\|\s+([\d.]+) ms\s+([\d.]+) tok/s\s+\|\s+([\d.]+) tok/s", line)
        if m:
            ctx[(m[1], int(m[2]))] = {"ttft_ms": float(m[3]), "prefill": float(m[4]), "decode": float(m[5])}
            continue
        m = re.match(r"\s*(code|prose)\s+(\d+)\s+\|\s+rejected", line)
        if m:
            ctx[(m[1], int(m[2]))] = None
    return gen, ctx

def bucket(n):
    """Group prompt lengths that differ by a few tokens (template overhead) under the requested size."""
    for b in (1024, 4096, 16384, 32768, 65536, 131072, 196608, 260000, 262144, 524000, 524288, 1048000, 1048576):
        if abs(n - b) <= max(64, b // 200):
            return b
    return n

def fmt_ctx(n):
    named = {260000: "256k", 262144: "256k", 524000: "512k", 524288: "512k", 1048000: "1M", 1048576: "1M"}
    return named.get(n, f"{round(n / 1024)}k" if n >= 1024 else str(n))

def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__); sys.exit(2)
    out = a[a.index("--out") + 1] if "--out" in a else os.path.dirname(os.path.abspath(a[1]))
    check = a[a.index("--check") + 1] if "--check" in a else None
    og, oc = parse(a[0])
    bg, bc = parse(a[1])
    oc = {(k, bucket(n)): v for (k, n), v in oc.items()}
    bc = {(k, bucket(n)): v for (k, n), v in bc.items()}
    ctxs = sorted({n for (_, n) in list(oc) + list(bc)})
    contaminated = False
    if check and os.path.exists(check):
        kv = dict(l.strip().split("=") for l in open(check) if "=" in l)
        contaminated = int(kv.get("served_requests", 0)) > int(kv.get("expected_requests", 0)) or int(kv.get("batched_events", 0)) > 0

    r = []
    r.append("# bozenai vs oMLX\n")
    if contaminated:
        r.append("> **Warning:** oMLX served requests from another client during its run; its numbers are pessimistic. Re-run when oMLX is otherwise idle.\n")
    r.append("## Short chats (decode tok/s, time to first token)\n")
    r.append("| kind | oMLX decode | bozenai decode | ratio | oMLX TTFT | bozenai TTFT |")
    r.append("|---|---|---|---|---|---|")
    for k in ("code", "prose"):
        if k in og and k in bg:
            r.append(f"| {k} | {og[k]['mean']:.1f} | {bg[k]['mean']:.1f} | {bg[k]['mean'] / og[k]['mean']:.2f}x | {og[k]['ttft_ms']:.0f} ms | {bg[k]['ttft_ms']:.0f} ms |")
    for k in ("code", "prose"):
        r.append(f"\n## Long context: {k} (prompt of N tokens, then 300 generated)\n")
        r.append("| context | oMLX prefill | bozenai prefill | ratio | oMLX TTFT | bozenai TTFT | oMLX decode | bozenai decode | ratio |")
        r.append("|---|---|---|---|---|---|---|---|---|")
        for n in ctxs:
            o, b = oc.get((k, n), "missing"), bc.get((k, n), "missing")
            if o == "missing" and b == "missing":
                continue
            cell = lambda x, f: "rejected" if x is None else ("—" if x == "missing" else f(x))
            pr = f"{b['prefill'] / o['prefill']:.2f}x" if isinstance(o, dict) and isinstance(b, dict) else "—"
            dr = f"{b['decode'] / o['decode']:.2f}x" if isinstance(o, dict) and isinstance(b, dict) else "—"
            pf = lambda x: "%.0f tok/s" % x["prefill"]
            tf = lambda x: "%.1f s" % (x["ttft_ms"] / 1000)
            df = lambda x: "%.1f" % x["decode"]
            r.append(f"| {fmt_ctx(n)} | {cell(o, pf)} | {cell(b, pf)} | {pr} | {cell(o, tf)} | {cell(b, tf)} | {cell(o, df)} | {cell(b, df)} | {dr} |")
    report = "\n".join(r) + "\n"
    open(os.path.join(out, "report.md"), "w").write(report)
    print(report)
    html = chart(og, oc, bg, bc, ctxs, contaminated)
    hp = os.path.join(out, "chart.html")
    open(hp, "w").write(html)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(chrome):
        png = os.path.join(out, "chart.png")
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", "--window-size=1600,900",
                        f"--screenshot={png}", "file://" + hp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        print(f"chart: {png}" if os.path.exists(png) else f"chart: {hp} (PNG render failed)")
    else:
        print(f"chart: {hp} (install Google Chrome to render the PNG)")

BZ, OM = "#338ced", "#e76624"   # validated categorical pair on the dark surface (CVD dE 27.5)
SURF, T1, T2, GRID = "#141414", "#efefef", "#9c9c9c", "#2c2c2c"

def chart(og, oc, bg, bc, ctxs, contaminated):
    PW, PH, ML, MR, MT, MB = 740, 300, 62, 96, 44, 38
    xmax = max(ctxs) if ctxs else 262144
    def series(c, kind, key):
        return [(n, c[(kind, n)][key]) for n in ctxs if isinstance(c.get((kind, n)), dict)]
    def panel(x0, y0, kind, key):
        bz, om = series(bc, kind, key), series(oc, kind, key)
        vals = [v for _, v in bz + om] or [1]
        if key == "decode":
            ymax = max(50, math.ceil(max(vals) / 50) * 50); yt = list(range(0, ymax + 1, 50 if ymax <= 250 else 100))
        else:
            ymax = max(2000, math.ceil(max(vals) / 1000) * 1000); yt = list(range(0, ymax + 1, 2000 if ymax > 4000 else 1000))
        iw, ih = PW - ML - MR, PH - MT - MB
        lx = lambda c: x0 + ML + (math.log2(c) - 10) / (math.log2(xmax) - 10 + 1e-9) * iw
        ly = lambda v: y0 + MT + ih - v / ymax * ih
        title = ("Decode speed" if key == "decode" else "Prefill speed") + f" · {kind}"
        unit = "tokens/s generated after the prompt" if key == "decode" else "prompt tokens/s"
        o = [f'<text x="{x0+ML}" y="{y0+20}" class="pt">{title}</text><text x="{x0+ML}" y="{y0+36}" class="ps">{unit}, by prompt length</text>']
        for v in yt:
            y = ly(v); lab = f"{v // 1000}k" if key == "prefill" and v else str(v)
            o.append(f'<line x1="{x0+ML}" x2="{x0+ML+iw}" y1="{y}" y2="{y}" stroke="{GRID}"/><text x="{x0+ML-10}" y="{y+4}" class="ax" text-anchor="end">{lab}</text>')
        for c in ctxs:
            if c in (1024, 4096, 16384, 65536, 260000, 262144, 524000, 524288, 1048000, 1048576):
                o.append(f'<text x="{lx(c)}" y="{y0+MT+ih+22}" class="ax" text-anchor="middle">{fmt_ctx(c)}</text>')
        # oMLX context limit marker
        lim = 262144
        if xmax > lim:
            o.append(f'<line x1="{lx(lim)}" x2="{lx(lim)}" y1="{y0+MT}" y2="{y0+MT+ih}" stroke="{T2}" stroke-dasharray="3 4" stroke-width="1"/>'
                     f'<text x="{lx(lim)+6}" y="{y0+MT+12}" class="en">oMLX limit 262k</text>')
        for pts, col in ((om, OM), (bz, BZ)):
            if not pts: continue
            o.append(f'<polyline points="{" ".join(f"{lx(c):.1f},{ly(v):.1f}" for c, v in pts)}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
            for c, v in pts:
                o.append(f'<circle cx="{lx(c):.1f}" cy="{ly(v):.1f}" r="4.5" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        # end labels
        f = (lambda v: f"{v:.0f}") if key == "decode" else (lambda v: f"{v/1000:.1f}k")
        labs = [(bz[-1], "bozenai")] if bz else []
        if om: labs.append((om[-1], "oMLX"))
        ys = [ly(p[1]) for p, _ in labs]
        if len(ys) == 2 and abs(ys[0] - ys[1]) < 34 and labs[0][0][0] == labs[1][0][0]:
            m = (ys[0] + ys[1]) / 2; ys = [m - 17, m + 17] if ys[0] < ys[1] else [m + 17, m - 17]
        for ((c, v), name), y in zip(labs, ys):
            o.append(f'<text x="{lx(c)+12}" y="{y-1}" class="ev">{f(v)}</text><text x="{lx(c)+12}" y="{y+13}" class="en">{name}</text>')
        return "".join(o)

    def best_common(kind, key):
        common = [n for n in ctxs if isinstance(oc.get((kind, n)), dict) and isinstance(bc.get((kind, n)), dict)]
        return max(common) if common else None
    tiles = []
    for kind in ("code", "prose"):
        n = best_common(kind, "decode")
        if n:
            b, o = bc[(kind, n)]["decode"], oc[(kind, n)]["decode"]
            tiles.append((f"{b / o:.1f}×" if b / o >= 1.5 else f"{(b / o - 1) * 100:+.0f}%", f"decode at {fmt_ctx(n)} context · {kind}", f"{b:.0f} vs {o:.0f} tok/s"))
    n = best_common("code", "prefill")
    if n:
        b, o = bc[("code", n)], oc[("code", n)]
        tiles.append((f"{b['ttft_ms']/1000:.1f} s", f"to first token, {fmt_ctx(n)} prompt", f"oMLX: {o['ttft_ms']/1000:.1f} s"))
    big = max([n for n in ctxs if isinstance(bc.get(("code", n)), dict)], default=None)
    if big and big > 262144:
        b = bc[("code", big)]
        tiles.append((fmt_ctx(big) + " context", f"{b['prefill']/1000:.1f}k tok/s prefill · {b['decode']:.0f} tok/s decode", "oMLX: rejected (max 262k)"))
    elif "code" in og and "code" in bg:
        tiles.append((f"{(bg['code']['mean']/og['code']['mean']-1)*100:+.0f}%", "decode, short chats · code", f"{bg['code']['mean']:.0f} vs {og['code']['mean']:.0f} tok/s"))
    th = "".join(f'<div class="tile"><div class="tv">{x}</div><div class="tl">{y}</div><div class="ts">{z}</div></div>' for x, y, z in tiles[:4])
    svg = "".join(panel(40 + ci * (PW + 40), r * (PH + 10), kind, key) for r, key in enumerate(("decode", "prefill")) for ci, kind in enumerate(("code", "prose")))
    warn = '<div class="warn">Warning: another client used oMLX during its run; oMLX numbers are pessimistic.</div>' if contaminated else ""
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{width:1600px;height:900px;background:{SURF};color:{T1};font-family:-apple-system,"SF Pro Display","Helvetica Neue",sans-serif;overflow:hidden;position:relative}}
.head{{display:flex;align-items:flex-end;justify-content:space-between;padding:34px 48px 0 48px}}
h1{{font-size:44px;font-weight:700;letter-spacing:-0.5px}} h1 .b{{color:{BZ}}} h1 .o{{color:{OM}}} h1 .vs{{color:{T2};font-weight:400}}
.sub{{font-size:18px;color:{T2};margin-top:6px}}
.legend{{display:flex;gap:22px;font-size:17px;padding-bottom:8px}}
.legend span::before{{content:"";display:inline-block;width:22px;height:4px;border-radius:2px;margin-right:8px;vertical-align:middle;background:var(--c)}}
.tiles{{display:flex;gap:16px;padding:22px 48px 6px 48px}} .tile{{flex:1;background:#1d1d1d;border-radius:12px;padding:14px 18px}}
.tv{{font-size:34px;font-weight:700;letter-spacing:-0.5px}} .tl{{font-size:15px;margin-top:2px}} .ts{{font-size:14px;color:{T2};margin-top:3px}}
svg text{{font-family:inherit}} .pt{{font-size:18px;font-weight:600;fill:{T1}}} .ps{{font-size:13px;fill:{T2}}} .ax{{font-size:13px;fill:{T2}}}
.ev{{font-size:16px;font-weight:700;fill:{T1}}} .en{{font-size:12px;fill:{T2}}}
.foot{{position:absolute;bottom:16px;left:48px;right:48px;font-size:13px;color:{T2};display:flex;justify-content:space-between}}
.warn{{position:absolute;top:12px;right:48px;font-size:14px;color:#efb000}}
</style></head><body>{warn}
<div class="head"><div><h1><span class="b">bozenai</span> <span class="vs">vs</span> <span class="o">oMLX</span></h1>
<div class="sub">same model weights, same prompts, same benchmark client · context up to {fmt_ctx(max(ctxs)) if ctxs else "?"}</div></div>
<div class="legend"><span style="--c:{BZ}">bozenai (Rust + hand-written Metal)</span><span style="--c:{OM}">oMLX (MLX)</span></div></div>
<div class="tiles">{th}</div>
<svg width="1600" height="640" viewBox="0 0 1600 640">{svg}</svg>
<div class="foot"><span>Sampled: temperature 1.0, top_p 0.95, top_k 20 · thinking off · MTP speculative decoding on both · prompts from oMLX's benchmark corpora (code_mixed, novel_en) · 300 tokens generated per point</span><span>bozenai benchmark --url</span></div>
</body></html>'''

if __name__ == "__main__":
    main()
