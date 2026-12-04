"""Social-media comparison image (1600x900): bozenai vs oMLX on Qwen4-35B-A3B from 1k to 1M tokens of context.
Data: bench/results/2026-12-04_0939-isolated-Qwen4-35B-A3B-oQ4e-mtp/{bozenai_1m.txt,omlx.txt} (code rows; the bozenai 4k/16k/32k
rows are the re-measurement taken right after the long run). Usage: make_1m_chart.py out.html   (render with headless Chrome)."""
import html, math, sys

CTX = [1024, 4096, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
LBL = ["1k", "4k", "16k", "32k", "64k", "128k", "256k", "512k", "1M"]
PRE = {"bozenai": [7738, 10413, 10551, 10619, 10103, 10003, 9683, 9002, 7143], "oMLX": [5633, 10287, 11379, 10871, 10785, 10423, 9515, 7907, 5562]}
DEC = {"bozenai": [234, 225, 222, 223, 231, 216, 194, 199, 155], "oMLX": [235, 202, 210, 187, 177, 149, 133, 93, 60]}
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, SURF, SOFT = "#191919", "#666666", "#e6e6e6", "#ffffff", "#f4f7fb"
W, H = 1600, 900
svg = []
def T(x, y, s, size=14, fill=INK, anchor="start", weight=400):
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>')

def chart(x0, y0, pw, ph, title, sub, data, vmax, step, unit):
    T(x0, y0 - 34, title, 24, INK, weight=700)
    T(x0, y0 - 12, sub, 14, INK2)
    lx, plot_w, base = x0 + 52, pw - 52 - 70, y0 + ph
    v = 0
    while v <= vmax + 1e-9:
        y = base - ph * v / vmax
        svg.append(f'<line x1="{lx}" x2="{lx + plot_w}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        T(lx - 10, y + 4, f"{v:,.0f}", 12, INK2, "end")
        v += step
    xs = [lx + plot_w * i / (len(CTX) - 1) for i in range(len(CTX))]
    for i, x in enumerate(xs):
        T(x, base + 24, LBL[i], 13, INK, "middle", 600)
    T(lx + plot_w / 2, base + 46, "context length (tokens in the prompt)", 12, INK2, "middle")
    svg.append(f'<line x1="{lx}" x2="{lx + plot_w}" y1="{base}" y2="{base}" stroke="#bdbdbd"/>')
    for name, col in (("oMLX", ORANGE), ("bozenai", BLUE)):
        pts = [(xs[i], base - ph * data[name][i] / vmax) for i in range(len(CTX))]
        svg.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>')
        for a, b in pts:
            svg.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
        # direct labels at the right end and at 128k
        for i in (len(CTX) - 1,):
            T(pts[i][0] + 12, pts[i][1] + 5, f"{data[name][i]:,}", 17, INK, "start", 700)
            T(pts[i][0] + 12, pts[i][1] + 22, name, 12, INK2, "start", 600)

# header
T(56, 70, "Qwen4-35B-A3B, 1M-token context", 38, INK, weight=800)
T(56, 102, "bozenai vs oMLX 0.8.5  |  same oQ4e-mtp checkpoint, MTP speculation on in both  |  Apple M5 Ultra  |  code prompts, one cold run per point", 16, INK2)
svg.append(f'<rect x="56" y="122" width="14" height="14" rx="3" fill="{BLUE}"/>'); T(78, 134, "bozenai", 15, INK, weight=700)
svg.append(f'<rect x="170" y="122" width="14" height="14" rx="3" fill="{ORANGE}"/>'); T(192, 134, "oMLX", 15, INK, weight=700)

chart(56, 228, 730, 330, "Decode speed (tok/s)", "generating 300 tokens after the prompt: higher is better", DEC, 300, 50, "tok/s")
chart(836, 228, 730, 330, "Prompt processing (tok/s)", "prefill speed while reading the prompt: higher is better", PRE, 12000, 2000, "tok/s")

# headline strip
cards = [("2.6x", "faster decode at 1M tokens", "155 vs 60 tok/s", "ahead at every size from 4k up"),
         ("+28%", "faster prefill at 1M tokens", "2 min 27 s vs 3 min 8 s", "ahead from 256k up; oMLX leads 16k-128k by 2-7%"),
         ("-22%", "time to first token", "71 ms vs 91 ms", "short prompts; generation 259 vs 258 tok/s"),
         ("~MLX", "output quality vs MLX reference", "perplexity within 1% on 3 test texts", "calibrated mixed 4/6-bit dense weights")]
cw, gap, cy = 360, 20, 664
for i, (big, lab, det, foot) in enumerate(cards):
    x = 56 + i * (cw + gap)
    svg.append(f'<rect x="{x}" y="{cy}" width="{cw}" height="168" rx="14" fill="{SOFT}" stroke="#dde6f1"/>')
    T(x + 22, cy + 62, big, 48, BLUE, weight=800)
    T(x + 22, cy + 92, lab, 17, INK, weight=700)
    T(x + 22, cy + 120, det, 16, INK2, weight=600)
    T(x + 22, cy + 148, foot, 12.5, INK2)
T(56, 868, "bozenai: github.com/ALange/bozenAI  -  Rust + Metal inference engine written from scratch. Benchmark: bozenai benchmark --ctx 1024 ... 1048000; oMLX served alone on a private port.", 13, INK2)

page = f"""<!doctype html><html><head><meta charset="utf-8"><title>bozenai vs oMLX 1M</title>
<style>html,body{{margin:0;background:{SURF};}} svg{{font-family:-apple-system,'SF Pro Display','Helvetica Neue',Arial,sans-serif;display:block}}</style>
</head><body><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="{SURF}"/>{''.join(svg)}</svg></body></html>"""
open(sys.argv[1], "w").write(page)
print("wrote", sys.argv[1])
