"""bozenai vs oMLX head-to-head chart: parses the two `benchmark` outputs and writes an SVG-in-HTML page
(rendered to PNG with headless Chrome). Usage: make_chart.py <bozenai.txt> <omlx.txt> <out.html> <date>"""
import re, sys, html

bz_txt, om_txt, out, date = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MODEL = sys.argv[5] if len(sys.argv) > 5 else "Qwen3.8-27B (4-bit g64, MTP)"

def parse(path):
    t = open(path).read()
    gen = {}
    for kind, tps, ttft in re.findall(r"^\s*(code|prose)\s+decode mean\s+([\d.]+) tok/s.*?time to first token (\d+) ms", t, re.M):
        gen[kind] = (float(tps), int(ttft))
    lc = {}
    for kind, ctx, pp, tg in re.findall(r"^\s*(code|prose)\s+(\d+) \|\s+\d+ ms\s+(\d+) tok/s \|\s+([\d.]+) tok/s", t, re.M):
        c = int(ctx)
        c = int(round(c / 1024.0)) * 1024   # 16383 -> 16384
        lc[(kind, c)] = (float(pp), float(tg))
    return gen, lc

bz_gen, bz = parse(bz_txt)
om_gen, om = parse(om_txt)
CTX = sorted({c for (_, c) in bz} & {c for (_, c) in om})
LBL = {c: f"{round(c / 1024 / 16) * 16 if c > 131072 else round(c / 1024)}k" for c in CTX}

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, SURF, WIN = "#191919", "#666666", "#e6e6e6", "#ffffff", "#e9f2fc"

W, H = 1600, 1060
svg = []
def T(x, y, s, size=14, fill=INK, anchor="start", weight=400):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>')

def rbar(x, y0, w, h, color):
    """bar anchored at the baseline y0, 4px rounded top"""
    if h <= 0: return
    r = min(4, h, w / 2)
    y = y0 - h
    svg.append(f'<path d="M{x:.1f},{y0:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
               f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y0:.1f} Z" fill="{color}"/>')

def nice_max(v):
    for step in [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000]:
        m = step * (int(v * 1.18 / step) + 1)
        if m / step <= 6: return m, step
    return v * 1.2, v / 5

def panel(x0, y0, pw, ph, title, idx, kind, unit):
    T(x0, y0 - 14, title, 17, INK, weight=600)
    pts = [(c, bz.get((kind, c)), om.get((kind, c))) for c in CTX]
    vmax = max(max(b[idx], o[idx]) for _, b, o in pts if b and o)
    top, step = nice_max(vmax)
    lx, plot_w, base = x0 + 46, pw - 46, y0 + ph
    # grid + y labels (recessive)
    v = 0
    while v <= top + 1e-9:
        y = base - ph * v / top
        svg.append(f'<line x1="{lx}" x2="{lx + plot_w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        T(lx - 8, y + 4, f"{v:,.0f}", 12, INK2, "end")
        v += step
    T(x0, y0 + 4, unit, 12, INK2) if False else None
    gw = plot_w / len(CTX)
    bw = min(34, gw * 0.28)
    for i, (c, b, o) in enumerate(pts):
        gx = lx + gw * i
        cx = gx + gw / 2
        if not (b and o):
            T(cx, base - 10, "n/a", 12, INK2, "middle"); continue
        bv, ov = b[idx], o[idx]
        win = bv > ov
        if win:   # shaded band behind contexts bozenai wins
            svg.append(f'<rect x="{gx + 4:.1f}" y="{y0 - 2:.1f}" width="{gw - 8:.1f}" height="{ph + 2:.1f}" rx="6" fill="{WIN}"/>')
        hb, ho = ph * bv / top, ph * ov / top
        rbar(cx - bw - 1, base, bw, hb, BLUE)
        rbar(cx + 1, base, bw, ho, ORANGE)
        # direct value labels (text ink, not series color)
        T(cx - 1 - bw / 2, base - hb - 6, f"{bv:,.0f}" if bv >= 100 else f"{bv:.1f}", 11.5, INK, "middle")
        T(cx + 1 + bw / 2, base - ho - 6, f"{ov:,.0f}" if ov >= 100 else f"{ov:.1f}", 11.5, INK, "middle")
        d = (bv / ov - 1) * 100
        ytag = base - max(hb, ho) - 26
        if abs(d) < 0.5:
            T(cx, ytag, "≈ tie", 13, INK2, "middle", 600)
        elif win:
            T(cx, ytag, f"▲ +{d:.0f}%", 13, "#1a5fb4", "middle", 700)
        else:
            T(cx, ytag, f"▼ {d:.0f}%", 13, INK2, "middle", 600)
        T(cx, base + 20, LBL[c], 13, INK, "middle", 600)
    svg.append(f'<line x1="{lx}" x2="{lx + plot_w}" y1="{base}" y2="{base}" stroke="#bdbdbd" stroke-width="1"/>')
    T(lx + plot_w / 2, base + 40, "prompt context (tokens)", 12, INK2, "middle")

# ---- header
T(48, 54, f"bozenai vs oMLX  -  {MODEL}, Apple M5 Ultra", 26, INK, weight=700)
T(48, 82, f"Same-day head-to-head, {date}. Same client and workload (temperature 1, top-p 0.95, top-k 20); each "
          "context = one cold prompt + 200 generated tokens; oMLX served isolated on a private port.", 14, INK2)
# legend
lgx = 48
svg.append(f'<rect x="{lgx}" y="100" width="14" height="14" rx="3" fill="{BLUE}"/>'); T(lgx + 20, 112, "bozenai", 14, INK, weight=600)
svg.append(f'<rect x="{lgx + 100}" y="100" width="14" height="14" rx="3" fill="{ORANGE}"/>'); T(lgx + 120, 112, "oMLX", 14, INK, weight=600)
svg.append(f'<rect x="{lgx + 190}" y="99" width="30" height="16" rx="4" fill="{WIN}" stroke="#c9dcf3"/>'); T(lgx + 228, 112, "context where bozenai is faster  (▲ = bozenai's lead, ▼ = its deficit)", 14, INK)

# ---- stat strip: generation + TTFT
cards = [("Generation, code", "code", 0, "tok/s", True), ("Generation, prose", "prose", 0, "tok/s", True),
         ("Time to first token", "code", 1, "ms", False)]
cx0, cw, cy = 48, 488, 136
for i, (lab, kind, j, unit, higher) in enumerate(cards):
    x = cx0 + i * (cw + 24)
    b, o = bz_gen.get(kind), om_gen.get(kind)
    if not (b and o): continue
    bv, ov = b[j], o[j]
    win = bv > ov if higher else bv < ov
    svg.append(f'<rect x="{x}" y="{cy}" width="{cw}" height="92" rx="10" fill="{WIN if win else "#f6f6f6"}" stroke="{"#c9dcf3" if win else "#e3e3e3"}"/>')
    T(x + 18, cy + 26, lab, 14, INK2, weight=600)
    svg.append(f'<rect x="{x + 18}" y="{cy + 48}" width="12" height="12" rx="3" fill="{BLUE}"/>')
    T(x + 36, cy + 62, f"{bv:.1f} {unit}" if unit != "ms" else f"{bv:.0f} ms", 26, INK, weight=700)
    svg.append(f'<rect x="{x + 230}" y="{cy + 48}" width="12" height="12" rx="3" fill="{ORANGE}"/>')
    T(x + 248, cy + 62, f"{ov:.1f} {unit}" if unit != "ms" else f"{ov:.0f} ms", 20, INK2, weight=600)
    d = (bv / ov - 1) * 100 if higher else (ov / bv - 1) * 100
    tag = (f"▲ +{d:.0f}%" if higher else f"▲ {ov / bv:.1f}x faster") if win else f"▼ {d:.0f}%"
    if abs(d) < 0.5: tag, win = "≈ tie", False
    T(x + cw - 18, cy + 26, tag, 14, "#1a5fb4" if win else INK2, "end", 700)
    T(x + 18, cy + 84, "mean decode speed, 6 code / 4 prose prompts" if j == 0 else "short code prompts, mean", 11.5, INK2)

# ---- 2x2 panels
px, pw, ph = 48, 732, 270
panel(px, 300, pw, ph, "Prefill (prompt processing) - code, tok/s", 0, "code", "tok/s")
panel(px + pw + 40, 300, pw, ph, "Prefill (prompt processing) - prose, tok/s", 0, "prose", "tok/s")
panel(px, 690, pw, ph, "Decode (token generation) - code, tok/s", 1, "code", "tok/s")
panel(px + pw + 40, 690, pw, ph, "Decode (token generation) - prose, tok/s", 1, "prose", "tok/s")
T(48, H - 18, "Run order: bozenai first (5 min idle before), 10 min cooldown, then oMLX. Single run per point; "
              "long runs on this machine vary up to ~10 % with thermal state.", 12, INK2)

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>bozenai vs oMLX</title>
<style>html,body{{margin:0;background:{SURF};}} svg{{font-family:-apple-system,'SF Pro Text','Helvetica Neue',Arial,sans-serif;display:block}}</style>
</head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<rect width="{W}" height="{H}" fill="{SURF}"/>{''.join(svg)}</svg></body></html>"""
open(out, "w").write(page)
print("wrote", out)
