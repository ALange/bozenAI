import math
ctx=[1024,4096,16384,32768,65536,131072,196608,260000]
D={
 ("decode","code"):  ([162.7,173.6,167.2,178.9,172.5,159.3,153.7,172.2],[151.8,139.8,134.0,118.2,111.5,90.3,85.6,87.8]),
 ("decode","prose"): ([145.9,145.5,129.4,137.1,127.7,130.4,132.2,130.9],[124.0,108.0,100.1,111.5,100.9,86.0,82.1,81.1]),
 ("prefill","code"): ([3948,4991,5233,5326,5332,5282,5219,5146],[2486,4306,4973,4969,4839,4752,4466,4249]),
 ("prefill","prose"):([4131,5019,5308,5364,5293,5267,5139,4971],[2606,4255,4975,4801,4656,4545,4376,4231]),
}
BZ,OM="#338ced","#e76624"
SURF,T1,T2,GRID="#141414","#efefef","#9c9c9c","#2c2c2c"
PW,PH=740,300   # panel size
ML,MR,MT,MB=62,92,44,38
def panel(x0,y0,kind,metric):
    bz,om=D[(metric,kind)]
    ymax=200 if metric=="decode" else 6000
    yt=[0,50,100,150,200] if metric=="decode" else [0,2000,4000,6000]
    iw,ih=PW-ML-MR,PH-MT-MB
    lx=lambda c:x0+ML+(math.log2(c)-10)/(math.log2(262144)-10)*iw
    ly=lambda v:y0+MT+ih-(v/ymax)*ih
    title={"decode":"Decode speed","prefill":"Prefill speed"}[metric]+f" · {kind}"
    unit="tokens/s generated" if metric=="decode" else "prompt tokens/s"
    o=[f'<text x="{x0+ML}" y="{y0+20}" class="pt">{title}</text><text x="{x0+ML}" y="{y0+36}" class="ps">{unit}, by prompt length</text>']
    for v in yt:
        y=ly(v); lab=f"{v//1000}k" if metric=="prefill" and v else str(v)
        o.append(f'<line x1="{x0+ML}" x2="{x0+ML+iw}" y1="{y}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0+ML-10}" y="{y+4}" class="ax" text-anchor="end">{lab}</text>')
    for c,lab in [(1024,"1k"),(4096,"4k"),(16384,"16k"),(65536,"64k"),(262144,"256k")]:
        o.append(f'<text x="{lx(c)}" y="{y0+MT+ih+22}" class="ax" text-anchor="middle">{lab}</text>')
    for vals,col,name in [(om,OM,"oMLX"),(bz,BZ,"bozenai")]:
        pts=" ".join(f"{lx(c):.1f},{ly(v):.1f}" for c,v in zip(ctx,vals))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        for c,v in zip(ctx,vals):
            o.append(f'<circle cx="{lx(c):.1f}" cy="{ly(v):.1f}" r="4.5" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
    # direct end labels (value at 256k), nudged apart
    ye_b,ye_o=ly(bz[-1]),ly(om[-1])
    if abs(ye_b-ye_o)<34: m=(ye_b+ye_o)/2; ye_b,ye_o=(m-17,m+17) if ye_b<ye_o else (m+17,m-17)
    fmt=lambda v:f"{v:.0f}" if metric=="decode" else f"{v/1000:.1f}k"
    xe=lx(260000)+12
    o.append(f'<text x="{xe}" y="{ye_b-1}" class="ev">{fmt(bz[-1])}</text><text x="{xe}" y="{ye_b+13}" class="en">bozenai</text>')
    o.append(f'<text x="{xe}" y="{ye_o-1}" class="ev">{fmt(om[-1])}</text><text x="{xe}" y="{ye_o+13}" class="en">oMLX</text>')
    return "".join(o)
tiles=[("2.0×","decode at 256k context · code","172 vs 88 tok/s"),
       ("+61%","decode at 256k context · prose","131 vs 81 tok/s"),
       ("50.5 s","to first token, 256k prompt","oMLX: 61.2 s"),
       ("+7% / +14%","decode, short chats","code 198 vs 184 · prose 159 vs 139")]
th="".join(f'<div class="tile"><div class="tv">{a}</div><div class="tl">{b}</div><div class="ts">{c}</div></div>' for a,b,c in tiles)
svg=[]
gx,gy=40,0
for r,metric in enumerate(["decode","prefill"]):
    for cidx,kind in enumerate(["code","prose"]):
        svg.append(panel(gx+cidx*(PW+40),gy+r*(PH+10),kind,metric))
html=f'''<!doctype html><html><head><meta charset="utf-8"><style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{width:1600px;height:900px;background:{SURF};color:{T1};font-family:-apple-system,"SF Pro Display","Helvetica Neue",sans-serif;overflow:hidden}}
.head{{display:flex;align-items:flex-end;justify-content:space-between;padding:34px 48px 0 48px}}
h1{{font-size:44px;font-weight:700;letter-spacing:-0.5px}}
h1 .b{{color:{BZ}}} h1 .o{{color:{OM}}} h1 .vs{{color:{T2};font-weight:400}}
.sub{{font-size:18px;color:{T2};margin-top:6px}}
.legend{{display:flex;gap:22px;font-size:17px;color:{T1};padding-bottom:8px}}
.legend span::before{{content:"";display:inline-block;width:22px;height:4px;border-radius:2px;margin-right:8px;vertical-align:middle;background:var(--c)}}
.tiles{{display:flex;gap:16px;padding:22px 48px 6px 48px}}
.tile{{flex:1;background:#1d1d1d;border-radius:12px;padding:14px 18px}}
.tv{{font-size:34px;font-weight:700;color:{T1};letter-spacing:-0.5px}}
.tl{{font-size:15px;color:{T1};margin-top:2px}} .ts{{font-size:14px;color:{T2};margin-top:3px}}
svg text{{font-family:inherit}} .pt{{font-size:18px;font-weight:600;fill:{T1}}} .ps{{font-size:13px;fill:{T2}}}
.ax{{font-size:13px;fill:{T2}}} .ev{{font-size:16px;font-weight:700;fill:{T1}}} .en{{font-size:12px;fill:{T2}}}
.foot{{position:absolute;bottom:16px;left:48px;right:48px;font-size:13px;color:{T2};display:flex;justify-content:space-between}}
</style></head><body>
<div class="head"><div><h1><span class="b">bozenai</span> <span class="vs">vs</span> <span class="o">oMLX</span></h1>
<div class="sub">Qwen3.8-Flash-Next on Apple M5 Ultra · same model weights, same prompts, same benchmark client</div></div>
<div class="legend"><span style="--c:{BZ}">bozenai (Rust + hand-written Metal)</span><span style="--c:{OM}">oMLX (MLX)</span></div></div>
<div class="tiles">{th}</div>
<svg width="1600" height="640" viewBox="0 0 1600 640">{"".join(svg)}</svg>
<div class="foot"><span>Sampled: temperature 1.0, top_p 0.95, top_k 20 · thinking off · MTP speculative decoding on both · prompts from oMLX's own benchmark corpora (code_mixed, novel_en) · 300 tokens generated per point</span><span>Nov 2026</span></div>
</body></html>'''
open("chart.html","w").write(html)
