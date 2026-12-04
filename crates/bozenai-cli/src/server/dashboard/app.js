const $ = id => document.getElementById(id);
const fmt = (v, d = 0) => v == null || !isFinite(v) ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtTok = v => v >= 1e9 ? fmt(v / 1e9, 2) + 'B' : v >= 1e6 ? fmt(v / 1e6, 2) + 'M' : v >= 1e4 ? fmt(v / 1e3, 1) + 'k' : fmt(v);
const fmtDur = s => { s = Math.floor(s); const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
  return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function setVal(id, v, unit) { $(id).innerHTML = v + (unit ? `<small>${unit}</small>` : ''); }

// theme: OS default, ?theme=light|dark, or the toggle
{ const t = new URLSearchParams(location.search).get('theme'); if (t) document.documentElement.dataset.theme = t; }
$('theme').onclick = () => {
  const cur = document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  document.documentElement.dataset.theme = cur === 'dark' ? 'light' : 'dark';
  if (last) render(last);
};

// ---- line chart (one y axis, 2px lines, crosshair + tooltip)
function niceMax(v) { if (v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p; return 10 * p; }
function chart(svg, xs, series, opts = {}) {
  const W = svg.clientWidth || 600, H = svg.clientHeight || 180, L = 44, R = 8, T = 8, B = 20;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const css = getComputedStyle(document.documentElement);
  const now = xs.length ? xs[xs.length - 1] : 0, x0 = now - 600;
  let ymax = niceMax(Math.max(opts.minMax || 1, ...series.flatMap(s => s.ys)));
  if (opts.integer) ymax = Math.max(4, Math.ceil(ymax / 4) * 4);  // whole-number ticks
  const X = t => L + (t - x0) / 600 * (W - L - R), Y = v => T + (1 - v / ymax) * (H - T - B);
  let g = '';
  for (let i = 0; i <= 4; i++) { const v = ymax * i / 4, y = Y(v);
    g += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" stroke="${css.getPropertyValue('--grid')}" stroke-width="1"/>`;
    g += `<text x="${L - 6}" y="${y + 3}" text-anchor="end">${fmtTok(v)}</text>`; }
  for (let m = 0; m <= 10; m += 2) { const x = X(x0 + m * 60); g += `<text x="${x}" y="${H - 5}" text-anchor="middle">${m === 10 ? 'now' : '-' + (10 - m) + 'm'}</text>`; }
  for (const s of series) {
    if (!xs.length) continue;
    const pts = xs.map((t, i) => `${X(t).toFixed(1)},${Y(s.ys[i]).toFixed(1)}`);
    const color = css.getPropertyValue(s.color);
    if (s.area) g += `<path d="M${X(xs[0])},${Y(0)} L${pts.join(' L')} L${X(now)},${Y(0)} Z" fill="${color}" opacity="0.12"/>`;
    g += `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" ${s.step ? 'shape-rendering="crispEdges"' : ''}/>`;
  }
  g += `<line class="xh" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="${css.getPropertyValue('--text-tertiary')}" stroke-width="1" visibility="hidden"/>`;
  g += `<rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent" class="hit"/>`;
  svg.innerHTML = g;
  const tip = svg.nextElementSibling, xh = svg.querySelector('.xh');
  const hit = svg.querySelector('.hit');
  hit.onmousemove = e => {
    if (!xs.length) return;
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width;
    const t = x0 + (px - L) / (W - L - R) * 600;
    let i = 0, best = 1e18; xs.forEach((v, j) => { const d = Math.abs(v - t); if (d < best) { best = d; i = j; } });
    const x = X(xs[i]); xh.setAttribute('x1', x); xh.setAttribute('x2', x); xh.setAttribute('visibility', 'visible');
    const ago = Math.round(now - xs[i]);
    tip.innerHTML = `<div style="color:var(--text-secondary)">${ago ? ago + ' s ago' : 'now'}</div>` +
      series.map(s => `<div><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:var(${s.color});margin-right:6px"></i>${s.name}: <b>${fmt(s.ys[i])}</b></div>`).join('');
    tip.style.display = 'block';
    const card = svg.parentElement.getBoundingClientRect();
    let left = e.clientX - card.left + 12; if (left + tip.offsetWidth > card.width) left -= tip.offsetWidth + 24;
    tip.style.left = left + 'px'; tip.style.top = (e.clientY - card.top - 10) + 'px';
  };
  hit.onmouseleave = () => { tip.style.display = 'none'; xh.setAttribute('visibility', 'hidden'); };
}

let last = null, filt = '', histView = [];
// the numbers for the selected model (or the whole server)
function view(m) {
  if (!filt || !m.by_model || !m.by_model[filt]) return m;
  const b = m.by_model[filt];
  return Object.assign({}, m, { model: filt, ctx: b.ctx, slots: b.slots || 1, totals: b.totals, recent: b.recent, now: b.now, series: b.series,
    active: m.active.filter(a => a.model === filt), history: m.history.filter(r => r.model === filt) });
}
function fillFilter(m) {
  const names = [...new Set([...(m.registry ? m.registry.models.filter(x => x.kind === 'chat' && x.state !== 'unloaded').map(x => x.name) : []), ...Object.keys(m.by_model || {})])].sort();
  const sel = $('f-model'), key = names.join('|');
  if (sel.dataset.key === key) return;
  sel.dataset.key = key;
  sel.innerHTML = '<option value="">All models</option>' + names.map(n => `<option ${n === filt ? 'selected' : ''}>${esc(n)}</option>`).join('');
}
$('f-model').onchange = e => { filt = e.target.value; if (last) render(last); };
function render(m0) {
  last = m0; fillFilter(m0); alerts(m0);
  const m = view(m0);
  const rg = m.registry, ready = rg ? rg.models.filter(x => x.state === 'ready') : [];
  $('model').textContent = ready.length > 1 ? `${ready.length} models loaded` : ready.length === 1 ? ready[0].name : m.model;
  if (rg && !$('tab-models').hidden) renderModels(rg);
  if (m.ctx) $('model').title = `last loaded: ${m.model} · ctx ${fmtTok(m.ctx)} · ${m.slots} slot${m.slots > 1 ? 's' : ''}`;
  $('uptime').textContent = 'up ' + fmtDur(m.uptime_s);
  const st = $('status'); st.className = 'pill ' + (m.now.active ? 'busy' : 'live');
  $('status-text').textContent = m.now.active ? 'generating' : 'idle';
  setVal('t-gen', fmt(m.now.gen_tps), 'tok/s');
  $('t-gen-sub').textContent = `engine busy ${fmt(m.now.busy_60s * 100)}% of last 60 s`;
  setVal('t-dec', m.recent.decode_tps_p50 ? fmt(m.recent.decode_tps_p50, 1) : '—', 'tok/s');
  $('t-tpr').textContent = m.recent.tok_per_round_p50 ? `${fmt(m.recent.tok_per_round_p50, 2)} tokens per speculative round` : 'no requests yet';
  setVal('t-pf', m.recent.prefill_tps_p50 ? fmt(m.recent.prefill_tps_p50) : '—', 'tok/s');
  setVal('t-ttft', m.recent.n ? fmt(m.recent.ttft_p50_ms) : '—', 'ms p50');
  $('t-ttft95').textContent = m.recent.n ? `p95 ${fmt(m.recent.ttft_p95_ms)} ms` : ' ';
  setVal('t-act', `${m.now.active}<small>/ ${m.slots} active</small>`);
  $('t-act-sub').textContent = `${m.now.queued} queued`;
  setVal('t-req', fmt(m.totals.requests));
  $('t-req-sub').textContent = `${fmtTok(m.totals.prompt_tokens)} prompt · ${fmtTok(m.totals.completion_tokens)} generated · ${m.totals.errors} errors`;
  setVal('t-cache', m.prefix_cache && m.totals.prompt_tokens ? fmt(m.totals.cache_hit_rate * 100, 1) + '%' : '—');
  $('t-cache-sub').textContent = m.prefix_cache ? `${m.prefix_cache.entries} entries · ${fmt(m.prefix_cache.bytes / 1e9, 1)} / ${fmt(m.prefix_cache.budget / 1e9, 0)} GB` : 'cache off';
  setVal('t-mem', m.memory.total_bytes ? m.memory.free_pct + '%' : '—');
  $('t-mem-sub').textContent = m.memory.total_bytes ? `of ${fmt(m.memory.total_bytes / 2 ** 30)} GB unified memory` : ' ';

  const xs = m.series.map(p => p[0]);
  chart($('c-gen'), xs, [{ name: 'generated', ys: m.series.map(p => p[1]), color: '--series-1', area: true }], { minMax: 50 });
  chart($('c-pf'), xs, [{ name: 'prefill', ys: m.series.map(p => p[2]), color: '--series-2', area: true }], { minMax: 1000 });
  chart($('c-seq'), xs, [{ name: 'active', ys: m.series.map(p => p[3]), color: '--series-1' }, { name: 'queued', ys: m.series.map(p => p[4]), color: '--series-3' }], { minMax: Math.max(2, m.slots), integer: true });

  const showModel = !filt && ((m.registry && m.registry.models.filter(x => x.state === 'ready').length > 1) || Object.keys(m.by_model || {}).length > 1);
  const mcol = showModel ? '<th>model</th>' : '', mcell = r => showModel ? `<td>${esc(r.model || '')}</td>` : '';
  $('active').innerHTML = m.active.length ? `<table><tr><th>request</th>${mcol}<th>phase</th><th>prompt</th><th>cached</th><th>progress</th><th>generated</th><th>decode tok/s</th><th>TTFT ms</th><th>queued ms</th><th>elapsed</th></tr>` +
    m.active.map(a => `<tr><td>${esc(a.id.slice(-10))}</td>${mcell(a)}<td><span class="tag ${a.phase}">${a.phase}</span></td><td>${fmt(a.prompt)}</td><td>${fmt(a.cached)}</td>
      <td><div class="bar"><div style="width:${Math.min(100, a.generated / Math.max(1, a.max_tokens) * 100)}%"></div></div></td><td>${fmt(a.generated)} / ${fmt(a.max_tokens)}</td>
      <td>${fmt(a.decode_tps, 1)}</td><td>${fmt(a.ttft_ms)}</td><td>${fmt(a.queue_ms)}</td><td>${fmt(a.elapsed_s, 1)} s</td></tr>`).join('') + '</table>'
    : '<div class="empty">No sequence running.</div>';
  histView = m.history.slice(0, 50);
  $('history').innerHTML = histView.length ? `<table><tr><th>request</th>${mcol}<th>finished</th><th>prompt</th><th>cached</th><th>generated</th><th>queued ms</th><th>TTFT ms</th><th>prefill tok/s</th><th>decode tok/s</th><th>tok/round</th><th>finish</th></tr>` +
    histView.map((r, i) => `<tr data-i="${i}" class="${r.finish === 'error' ? 'err' : ''}"><td>${esc(r.id.slice(-10))}</td>${mcell(r)}<td>${new Date(r.end_ms).toLocaleTimeString()}</td><td>${fmt(r.prompt)}</td><td>${fmt(r.cached)}</td><td>${fmt(r.completion)}</td>
      <td>${fmt(r.queue_ms)}</td><td>${r.finish === 'error' ? '—' : fmt(r.ttft_ms)}</td><td>${r.finish !== 'error' && r.prompt - r.cached >= 32 ? fmt(r.prefill_tps) : '—'}</td><td>${r.finish === 'error' ? '—' : fmt(r.decode_tps, 1)}</td><td>${r.finish === 'error' ? '—' : fmt(r.tok_per_round, 2)}</td>
      <td><span class="tag" ${r.error ? `title="${esc(r.error)}"` : ''}>${r.finish}</span></td></tr>`).join('') + '</table>'
    : '<div class="empty">No completed requests yet.</div>';
  document.querySelectorAll('#history tr[data-i]').forEach(tr => tr.onclick = () => showReq(histView[+tr.dataset.i]));
}

// ---- request detail drawer
function showReq(r) {
  const mt = r.meta || {}, row = (k, v) => `<dt>${k}</dt><dd>${v == null || v === '' ? '—' : v}</dd>`;
  const hit = r.prompt ? fmt(100 * r.cached / r.prompt, 1) + ' %' : '—', ok = r.finish !== 'error';
  $('d-title').textContent = 'Request ' + r.id.slice(-10);
  $('d-body').innerHTML = (r.error ? `<div class="errbox">${esc(r.error)}</div>` : '') +
    `<dl>${row('model', esc(r.model))}${row('finished', new Date(r.end_ms).toLocaleString())}${row('finish reason', r.finish)}
      ${row('prompt tokens', fmt(r.prompt))}${row('cached (prefix hit)', `${fmt(r.cached)} (${hit})`)}${row('generated', fmt(r.completion))}
      ${row('queue wait', fmt(r.queue_ms) + ' ms')}${ok ? row('time to first token', fmt(r.ttft_ms) + ' ms') + row('prefill', r.prompt - r.cached >= 32 ? fmt(r.prefill_tps) + ' tok/s' : 'cache / too short') + row('decode', fmt(r.decode_tps, 1) + ' tok/s') + row('tokens per round', fmt(r.tok_per_round, 2)) : ''}
      ${row('temperature', mt.greedy ? mt.temperature + ' (greedy)' : mt.temperature)}${row('top-p / top-k', `${mt.top_p} / ${mt.top_k}`)}${row('seed', mt.seed)}${row('max tokens', mt.max_tokens)}
      ${row('thinking', mt.thinking ? 'on' : 'off')}${row('stream', mt.stream ? 'yes' : 'no')}${row('images', mt.images)}</dl>
    <button class="mbtn" id="d-copy">Copy JSON</button> <span style="font-size:12px;color:var(--text-tertiary)">Prompts and replies are never stored by the server.</span>`;
  $('d-copy').onclick = () => navigator.clipboard && navigator.clipboard.writeText(JSON.stringify(r, null, 2));
  $('drawer').hidden = false;
}
$('d-close').onclick = () => $('drawer').hidden = true;
document.querySelector('#drawer .dbg').onclick = () => $('drawer').hidden = true;
addEventListener('keydown', e => { if (e.key === 'Escape') $('drawer').hidden = true; });

// ---- alerts: warnings computed from the live snapshot
let queueSince = 0;
function alerts(m) {
  const out = [], rg = m.registry;
  if (rg) {
    const u = rg.memory.loaded_gb / rg.memory.budget_gb;
    if (u > 0.9) out.push(['warn', `Memory budget ${fmt(u * 100)} % used (${fmt(rg.memory.loaded_gb, 1)} of ${fmt(rg.memory.budget_gb, 0)} GB): loading another model evicts an idle one.`, 'models']);
    rg.models.filter(x => x.state === 'error').forEach(x => out.push(['crit', `${x.name} failed to load: ${(x.error || '').slice(0, 140)}`, 'logs']));
  }
  if (m.memory && m.memory.total_bytes && m.memory.free_pct < 10) out.push(['crit', `System memory nearly exhausted: ${m.memory.free_pct} % free.`, 'models']);
  if (m.now.queued > 0) { queueSince = queueSince || Date.now(); if (Date.now() - queueSince > 30000) out.push(['warn', `${m.now.queued} request${m.now.queued > 1 ? 's' : ''} waiting in the queue for more than 30 s.`, 'dash']); } else queueSince = 0;
  const errs = (m.history || []).filter(r => r.finish === 'error' && r.end_ms > Date.now() - 300000);
  if (errs.length) out.push(['warn', `${errs.length} failed request${errs.length > 1 ? 's' : ''} in the last 5 minutes (latest: ${errs[0].error.slice(0, 100)}).`, 'logs']);
  const key = JSON.stringify(out);
  if ($('alerts').dataset.k === key) return;
  $('alerts').dataset.k = key;
  $('alerts').innerHTML = out.map(([c, t, go]) => `<div class="alert ${c === 'crit' ? 'crit' : ''}"><span>${c === 'crit' ? '⛔' : '⚠'}</span><span>${esc(t)}</span><a data-go="${go}">${go === 'logs' ? 'open log' : go === 'models' ? 'models' : 'dashboard'}</a></div>`).join('');
  $('alerts').querySelectorAll('a').forEach(a => a.onclick = () => showTab(a.dataset.go));
}

// ---- connect card
$('conn-toggle').onclick = async () => {
  const c = $('connect'); c.hidden = !c.hidden; if (c.hidden) return;
  try {
    const i = await (await api('/admin/api/info')).json();
    const base = i.base_url + '/v1', model = i.chat_loaded[0] || i.default_model || i.chat_installed[0] || 'MODEL', emb = i.embedding_loaded[0] || i.embedding_installed[0];
    const NL = ' \\\n  ', key = i.api_key_required ? 'YOUR_KEY' : 'not-needed', hdr = i.api_key_required ? NL + '-H "Authorization: Bearer YOUR_KEY"' : '';
    const snip = (t, code) => `<h3>${t}<button class="mbtn copy">Copy</button></h3><pre>${esc(code)}</pre>`;
    $('conn-body').innerHTML = `<div style="font-size:13px;margin-bottom:6px">Base URL <b style="font-family:var(--mono)">${esc(base)}</b> · API key ${i.api_key_required ? '<b>required</b>' : 'not required'} · loaded: ${i.chat_loaded.concat(i.embedding_loaded).map(n => `<code>${esc(n)}</code>`).join(', ') || 'none (a request loads the model)'}</div>` +
      snip('curl', `curl ${base}/chat/completions${NL}-H "Content-Type: application/json"${hdr}${NL}-d '{"model":"${model}","messages":[{"role":"user","content":"Hello"}],"stream":true}'`) +
      snip('Python (openai)', `from openai import OpenAI\nclient = OpenAI(base_url="${base}", api_key="${key}")\nr = client.chat.completions.create(model="${model}", messages=[{"role": "user", "content": "Hello"}])\nprint(r.choices[0].message.content)`) +
      (emb ? snip('Embeddings', `curl ${base}/embeddings -H "Content-Type: application/json"${hdr} -d '{"model":"${emb}","input":"hello"}'`) : '');
    $('conn-body').querySelectorAll('.copy').forEach(b => b.onclick = () => { navigator.clipboard && navigator.clipboard.writeText(b.closest('h3').nextElementSibling.textContent); b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1200); });
  } catch (e) { $('conn-body').textContent = 'Could not read /admin/api/info: ' + e.message; }
};

// ---- shared: stream one chat completion from this server
function chatBody(over) {
  const num = id => $(id).value === '' ? undefined : +$(id).value;
  return Object.assign({ model: $('c-model').value || undefined, max_tokens: +$('c-max').value || 2048, temperature: +$('c-temp').value, top_p: num('c-topp'), top_k: num('c-topk'), seed: num('c-seed'),
    chat_template_kwargs: { enable_thinking: $('c-think').checked } }, over);
}
async function streamChat(body, signal, onDelta) {
  const t0 = performance.now(); let usage = null, tFirst = 0, tEnd = 0;
  const r = await api('/v1/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.assign({ stream: true, stream_options: { include_usage: true } }, body)), signal });
  if (!r.ok) { let msg = 'HTTP ' + r.status; try { msg = (await r.json()).error.message; } catch (_) {} throw new Error(msg); }
  const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl; while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const d = line.slice(5).trim(); if (d === '[DONE]') continue;
      let j; try { j = JSON.parse(d); } catch (_) { continue; }
      if (j.error) throw new Error(j.error.message);
      if (j.usage) usage = j.usage;
      const dl = j.choices && j.choices[0] && j.choices[0].delta; if (!dl) continue;
      if (dl.content || dl.reasoning_content) { tFirst = tFirst || performance.now(); tEnd = performance.now(); }
      if (onDelta) onDelta(dl);
    }
  }
  if (!usage && !tFirst) throw new Error('the server closed the stream without a reply');
  const n = usage ? usage.completion_tokens : 0, dt = tFirst ? Math.max((tEnd - tFirst) / 1000, 1e-3) : 0;
  return { usage, n, prompt: usage ? usage.prompt_tokens : 0, ttft_ms: tFirst ? tFirst - t0 : null, decode_tps: n > 1 && dt ? (n - 1) / dt : null, total_ms: performance.now() - t0 };
}
const statLine = s => `${s.n} tokens · ${fmt(s.decode_tps, 1)} tok/s · ${fmt(s.ttft_ms)} ms to first token${s.prompt ? ' · ' + fmt(s.prompt) + ' prompt tokens' : ''}`;

// ---- markdown (escape first; headings, lists, tables, bold/italic, links, fenced code with a copy button)
function inl(t) {
  return esc(t).replace(/`([^`\n]+)`/g, '<code>$1</code>').replace(/\*\*([^*\n]+)\*\*/g, '<b>$1</b>').replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, '$1<i>$2</i>')
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}
function mdText(t) {
  const L = t.split('\n'); let out = '', list = null, para = [];
  const flush = () => { if (para.length) { out += '<p style="margin:4px 0">' + para.join('<br>') + '</p>'; para = []; } };
  const endList = () => { if (list) { out += `</${list}>`; list = null; } };
  for (let i = 0; i < L.length; i++) {
    const l = L[i]; let m;
    if ((m = l.match(/^(#{1,4})\s+(.*)/))) { flush(); endList(); out += `<h${m[1].length < 3 ? 3 : 4}>${inl(m[2])}</h${m[1].length < 3 ? 3 : 4}>`; }
    else if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < L.length && /^\s*\|[\s:|-]+\|\s*$/.test(L[i + 1])) {
      flush(); endList(); const cells = r => r.trim().replace(/^\||\|$/g, '').split('|').map(x => x.trim());
      out += '<table><tr>' + cells(l).map(c => `<th>${inl(c)}</th>`).join('') + '</tr>'; i += 2;
      for (; i < L.length && /^\s*\|.*\|\s*$/.test(L[i]); i++) out += '<tr>' + cells(L[i]).map(c => `<td>${inl(c)}</td>`).join('') + '</tr>';
      i--; out += '</table>';
    }
    else if ((m = l.match(/^\s*[-*+]\s+(.*)/))) { flush(); if (list !== 'ul') { endList(); out += '<ul>'; list = 'ul'; } out += `<li>${inl(m[1])}</li>`; }
    else if ((m = l.match(/^\s*\d+[.)]\s+(.*)/))) { flush(); if (list !== 'ol') { endList(); out += '<ol>'; list = 'ol'; } out += `<li>${inl(m[1])}</li>`; }
    else if (!l.trim()) { flush(); endList(); }
    else { endList(); para.push(inl(l)); }
  }
  flush(); endList(); return out;
}
function md(s) {
  return s.split(/```/).map((part, i) => {
    if (i % 2) { const nl = part.indexOf('\n'); return `<pre><button class="cpy">Copy</button><code>${esc(nl >= 0 ? part.slice(nl + 1) : part)}</code></pre>`; }
    return mdText(part);
  }).join('');
}
document.addEventListener('click', e => { const b = e.target.closest && e.target.closest('.cpy'); if (b) { navigator.clipboard && navigator.clipboard.writeText(b.nextElementSibling.textContent); b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1200); } });

// ---- chat: conversations kept in this browser
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch (_) { return d; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (_) {} } };
let convs = store.get('bozenai.chats', null), curId = localStorage.getItem('bozenai.chat.cur');
if (!convs) { const old = store.get('bozenai.chat', []); convs = [{ id: 'c' + Date.now(), title: old.length ? (old[0].text || 'Chat').slice(0, 40) : 'New chat', sys: '', msgs: old, t: Date.now() }]; }
if (!convs.find(c => c.id === curId)) curId = convs[0].id;
const chat = { img: null, ctl: null };
const conv = () => convs.find(c => c.id === curId);
const saveChat = () => { store.set('bozenai.chats', convs.map(c => Object.assign({}, c, { msgs: c.msgs.map(m => ({ role: m.role, text: m.text, img: m.img, reasoning: m.reasoning, stats: m.stats, error: m.error })) }))); localStorage.setItem('bozenai.chat.cur', curId); };
function drawConvs() {
  $('c-conv').innerHTML = convs.slice().sort((a, b) => b.t - a.t).map(c => `<option value="${c.id}" ${c.id === curId ? 'selected' : ''}>${esc(c.title)}</option>`).join('');
  $('c-sys').value = conv().sys || '';
}
function drawChat() {
  const box = $('msgs'), msgs = conv().msgs;
  box.innerHTML = msgs.length ? msgs.map(m => {
    const think = m.reasoning ? `<details ${m.live && !m.text ? 'open' : ''}><summary>thinking</summary><div>${esc(m.reasoning)}</div></details>` : '';
    return `<div class="msg ${m.role}${m.error ? ' error' : ''}">${m.img ? `<img src="${m.img}">` : ''}${think}${m.error || m.role === 'user' ? esc(m.text).replace(/\n/g, '<br>') : md(m.text)}${m.stats ? `<div class="stats">${esc(m.stats)}</div>` : ''}</div>`;
  }).join('') : '<div class="empty">Say something to the model.</div>';
  box.scrollTop = box.scrollHeight;
}
function setBusy(b) { $('c-send').disabled = b; $('c-stop').disabled = !b; $('c-attach').disabled = b; $('c-regen').disabled = b; $('c-edit').disabled = b; }
async function sendChat(regen) {
  const c = conv();
  if (regen) { while (c.msgs.length && c.msgs[c.msgs.length - 1].role === 'assistant') c.msgs.pop(); if (!c.msgs.length) return; }
  else {
    const text = $('c-in').value.trim();
    if (!text && !chat.img) return;
    c.msgs.push({ role: 'user', text, img: chat.img });
    if (c.msgs.length === 1 && /^New chat/.test(c.title)) { c.title = (text || 'Image').slice(0, 40); }
    $('c-in').value = ''; chat.img = null; $('c-att').hidden = true; $('c-file').value = '';
  }
  c.t = Date.now(); c.sys = $('c-sys').value;
  const bot = { role: 'assistant', text: '', reasoning: '', live: true };
  c.msgs.push(bot); setBusy(true); drawChat(); drawConvs();
  const hist = c.msgs.slice(0, -1).filter(m => !m.error && (m.text || m.img)).map(m => ({ role: m.role,
    content: m.img ? [{ type: 'image_url', image_url: { url: m.img } }, { type: 'text', text: m.text || 'Describe this image.' }] : m.text }));
  const messages = (c.sys ? [{ role: 'system', content: c.sys }] : []).concat(hist);
  chat.ctl = new AbortController();
  try {
    const s = await streamChat(chatBody({ messages }), chat.ctl.signal, dl => { if (dl.content) bot.text += dl.content; if (dl.reasoning_content) bot.reasoning += dl.reasoning_content; drawChat(); });
    bot.stats = statLine(s);
  } catch (e) {
    if (e.name === 'AbortError') bot.stats = 'stopped';
    else { bot.error = true; bot.text = (bot.text ? bot.text + '\n\n' : '') + 'Error: ' + e.message; }
  }
  bot.live = false; chat.ctl = null; saveChat(); setBusy(false); drawChat();
}
$('c-send').onclick = () => sendChat();
$('c-regen').onclick = () => sendChat(true);
$('c-edit').onclick = () => {
  const m = conv().msgs; while (m.length && m[m.length - 1].role === 'assistant') m.pop();
  const u = m.pop(); if (u) { $('c-in').value = u.text || ''; chat.img = u.img || null; } saveChat(); drawChat(); $('c-in').focus();
};
$('c-stop').onclick = () => chat.ctl && chat.ctl.abort();
$('c-in').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!$('c-send').disabled) sendChat(); } };
$('c-new').onclick = () => { if (chat.ctl) chat.ctl.abort(); const c = { id: 'c' + Date.now(), title: 'New chat', sys: $('c-sys').value, msgs: [], t: Date.now() }; convs.push(c); curId = c.id; saveChat(); drawConvs(); drawChat(); };
$('c-conv').onchange = e => { if (chat.ctl) chat.ctl.abort(); curId = e.target.value; saveChat(); drawConvs(); drawChat(); };
$('c-ren').onclick = () => { const n = prompt('Chat name:', conv().title); if (n) { conv().title = n.slice(0, 60); saveChat(); drawConvs(); } };
$('c-del').onclick = () => { if (!confirm('Delete this chat?')) return; if (chat.ctl) chat.ctl.abort(); convs = convs.filter(c => c.id !== curId); if (!convs.length) convs.push({ id: 'c' + Date.now(), title: 'New chat', sys: '', msgs: [], t: Date.now() }); curId = convs[0].id; saveChat(); drawConvs(); drawChat(); };
$('c-sys').onchange = () => { conv().sys = $('c-sys').value; saveChat(); };
$('c-attach').onclick = () => $('c-file').click();
$('c-file').onchange = () => {
  const f = $('c-file').files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => { chat.img = rd.result; $('c-att').hidden = false; $('c-att').textContent = '📎 ' + f.name + ' attached'; };
  rd.readAsDataURL(f);
};
// compare: the same prompt to two models at once
let cmpCtl = null;
$('c-cmp-toggle').onclick = () => { const c = $('cmp'); c.hidden = !c.hidden; if (!c.hidden) fillModelSelect(); };
$('cmp-run').onclick = async () => {
  const text = $('cmp-in').value.trim(); if (!text) return;
  const messages = ($('c-sys').value ? [{ role: 'system', content: $('c-sys').value }] : []).concat([{ role: 'user', content: text }]);
  cmpCtl = new AbortController(); $('cmp-run').disabled = true; $('cmp-stop').disabled = false;
  const side = async (sel, out) => {
    const el = $(out), model = $(sel).value; let txt = '', rs = '';
    const paint = (stats, err) => { el.className = 'msg' + (err ? ' error' : ''); el.innerHTML = `<b style="font-size:12px;color:var(--text-secondary)">${esc(model)}</b>` + (rs ? `<details><summary>thinking</summary><div>${esc(rs)}</div></details>` : '') + (err ? esc(err) : md(txt)) + (stats ? `<div class="stats">${esc(stats)}</div>` : ''); };
    paint('waiting…');
    try { const s = await streamChat(chatBody({ model, messages }), cmpCtl.signal, dl => { if (dl.content) txt += dl.content; if (dl.reasoning_content) rs += dl.reasoning_content; paint(); }); paint(statLine(s)); }
    catch (e) { paint(e.name === 'AbortError' ? 'stopped' : '', e.name === 'AbortError' ? '' : 'Error: ' + e.message); }
  };
  await Promise.all([side('cmp-a', 'cmp-oa'), side('cmp-b', 'cmp-ob')]);
  $('cmp-run').disabled = false; $('cmp-stop').disabled = true; cmpCtl = null;
};
$('cmp-stop').onclick = () => cmpCtl && cmpCtl.abort();
drawConvs(); drawChat();

// ---- API key (when the server was started with --api-key) and the models tab
const KEY = () => localStorage.getItem('bozenkey') || '';
function askKey() { const k = prompt('API key for this server:'); if (k !== null) { localStorage.setItem('bozenkey', k); location.reload(); } }
function api(url, opts = {}) {
  opts.headers = Object.assign({}, opts.headers, KEY() ? { Authorization: 'Bearer ' + KEY() } : {});
  return fetch(url, opts).then(r => { if (r.status === 401) { $('keybtn').hidden = false; askKey(); } return r; });
}
$('keybtn').onclick = askKey;
let selModel = null, modelsNow = [];
let pendingOpen = location.hash.startsWith('#models/') ? decodeURIComponent(location.hash.slice(8)) : null;   // deep link: #models/<name> opens that model's settings
const SET_FIELDS = [['ctx', 'number', 'Context length (tokens)', true, 1024, 2097152, 1024], ['concurrency', 'number', 'Sequence slots (1-8)', true, 1, 8, 1],
  ['prefix_cache_gb', 'number', 'Prefix cache (GB)', true, 0, 1024, 1], ['max_tokens', 'number', 'Default max tokens', false, 1, 1000000, 256],
  ['temperature', 'number', 'Default temperature', false, 0, 5, 0.05], ['top_p', 'number', 'Default top-p', false, 0, 1, 0.05], ['top_k', 'number', 'Default top-k', false, 0, 1000, 1],
  ['thinking', 'bool', 'Thinking on by default', false], ['reasoning_format', 'sel', 'Reasoning format', false], ['pinned', 'bool', 'Pinned (never evicted to make room)', false],
  ['autoload', 'bool', 'Load on the first request', false]];
const adm = (name, action, method = 'POST', body) => api('/admin/api/models/' + encodeURIComponent(name) + '/' + action, { method, body: body ? JSON.stringify(body) : undefined })
  .then(async r => { const j = await r.json().catch(() => ({})); if (!r.ok) throw new Error(j.error ? j.error.message : 'HTTP ' + r.status); return j; });
const segColor = i => `hsl(${(i * 67 + 212) % 360} 62% 52%)`;
let srvDirty = false;
function renderModels(rg) {
  if (!rg) return;
  modelsNow = rg.models;
  const bud = rg.memory.budget_gb, on = rg.models.filter(m => m.state !== 'unloaded' && m.state !== 'error');
  $('mmem').textContent = `${fmt(rg.memory.loaded_gb, 1)} GB of ${fmt(bud, 0)} GB memory budget in use (estimated: weights + KV cache for each model's context)`;
  $('mmembar').innerHTML = on.map((m, i) => `<div style="width:${Math.min(100, 100 * m.est_gb / bud)}%;background:${segColor(i)};${m.state === 'loading' ? 'opacity:.55' : ''}" title="${esc(m.name)}: ${fmt(m.est_gb, 1)} GB"></div>`).join('');
  $('mmemleg').innerHTML = on.map((m, i) => `<span><i style="background:${segColor(i)}"></i>${esc(m.name)} ${fmt(m.est_gb, 1)} GB</span>`).join('') + `<span>free ${fmt(Math.max(0, bud - rg.memory.loaded_gb), 1)} GB</span>`;
  const bm = (last && last.by_model) || {};
  $('mrows').innerHTML = rg.models.map(m => {
    const busy = m.state === 'loading' || m.state === 'unloading', pm = bm[m.name], n = esc(m.name);
    const act = m.state === 'ready' ? (m.in_flight ? `${m.in_flight} running` : `idle ${fmtDur(m.idle_s)}`) : m.state === 'error' ? `<span title="${esc(m.error || '')}" style="color:var(--crit)">${esc((m.error || '').slice(0, 50))}</span> <a data-go="logs" style="cursor:pointer;text-decoration:underline">log</a>` : '';
    const mem = m.kind === 'chat' ? `<span title="weights ${fmt(m.weights_gb, 1)} GB + KV cache ${fmt(m.kv_gb, 1)} GB (ctx ${fmtTok(m.settings.ctx)} × ${m.settings.concurrency} slot${m.settings.concurrency > 1 ? 's' : ''})">${fmt(m.est_gb, 1)} GB</span>` : `${fmt(m.est_gb, 1)} GB`;
    return `<tr data-m="${n}"><td class="name">${m.default ? '★ ' : ''}${n}${m.settings.pinned ? ' 📌' : ''}</td><td>${m.kind}</td><td><span class="st ${m.state}">${m.state}</span>${m.state === 'loading' ? `<span class="phase">${esc(m.phase || '')} · ${fmt(m.loading_s)} s</span>` : ''}</td>
      <td>${mem}</td><td>${m.load_s != null ? m.load_s + ' s' : '—'}</td><td>${pm && pm.recent.decode_tps_p50 ? fmt(pm.recent.decode_tps_p50, 1) + ' tok/s' : '—'}</td>
      <td>${pm ? fmt(pm.totals.requests) + (pm.totals.errors ? ` <span style="color:var(--crit)">(${pm.totals.errors} err)</span>` : '') : '—'}</td><td>${act}</td>
      <td class="act">${m.state === 'ready' ? `<button class="mbtn" data-a="unload" ${m.in_flight ? 'title="waits for the running requests"' : ''}>Unload</button>` : `<button class="mbtn primary" data-a="load" ${busy ? 'disabled' : ''}>Load</button>`}${!m.default && m.kind === 'chat' ? '<button class="mbtn" data-a="default" title="answer requests that name no installed model">Make default</button>' : ''}<button class="mbtn" data-a="set">Settings</button></td></tr>`;
  }).join('');
  if (pendingOpen) { const n = pendingOpen; pendingOpen = null; openSettings(n); }
  document.querySelectorAll('#mrows button').forEach(b => b.onclick = async () => {
    const name = b.closest('tr').dataset.m, a = b.dataset.a;
    if (a === 'set') { openSettings(name); return; }
    b.disabled = true; $('mmsg').textContent = '';
    try { await adm(name, a); } catch (e) { alert(e.message); }
    refreshModels();
  });
  document.querySelectorAll('#mrows a[data-go]').forEach(a => a.onclick = () => showTab('logs'));
  if (!srvDirty && rg.server) fillServer(rg);
}
function fillServer(rg) {
  const v = rg.server, chats = rg.models.filter(m => m.kind === 'chat');
  $('srv-grid').innerHTML = `<label>Memory budget (GB)<input type="number" data-s="memory_gb" value="${v.memory_gb}" min="1" max="4096" step="1"></label>
    <label>Unload idle models after (minutes, 0 = never)<input type="number" data-s="idle_unload_minutes" value="${v.idle_unload_minutes}" min="0" step="1"></label>
    <label>Default model<select data-s="default_model"><option value="">(none: the only / first chat model)</option>${chats.map(m => `<option ${m.name === v.default_model ? 'selected' : ''}>${esc(m.name)}</option>`).join('')}</select></label>
    <label class="chk"><input type="checkbox" data-s="autoload" ${v.autoload ? 'checked' : ''}> Load a model on its first request</label>
    <label>API key<span style="color:var(--text-primary);font-size:13px">${v.api_key_required ? 'required (set with --api-key at start)' : 'not required'}</span></label>`;
  $('srv-grid').querySelectorAll('[data-s]').forEach(el => el.oninput = el.onchange = () => { srvDirty = true; });
}
$('srv-apply').onclick = async () => {
  const body = {};
  $('srv-grid').querySelectorAll('[data-s]').forEach(el => { const k = el.dataset.s; body[k] = el.type === 'checkbox' ? el.checked : k === 'default_model' ? (el.value || null) : +el.value; });
  try {
    const r = await api('/admin/api/server', { method: 'PUT', body: JSON.stringify(body) }); const j = await r.json();
    if (!r.ok) throw new Error(j.error ? j.error.message : 'HTTP ' + r.status);
    srvDirty = false; $('srv-msg').textContent = 'Saved and applied.';
  } catch (e) { $('srv-msg').textContent = 'Not saved: ' + e.message; }
  refreshModels();
};
$('srv-unload').onclick = async () => {
  if (!confirm('Unload every loaded model? Running requests finish first.')) return;
  await api('/admin/api/unload-all', { method: 'POST' }); refreshModels();
};
function openSettings(name) {
  selModel = name; const m = modelsNow.find(x => x.name === name); if (!m) return;
  const old = $('set-est'); if (old) old.remove();
  $('mset').hidden = false; $('mset-title').textContent = 'Settings · ' + name; $('mmsg').textContent = '';
  $('mset-grid').innerHTML = SET_FIELDS.map(([k, t, label, reload, lo, hi, step]) => {
    const v = m.settings[k], hint = reload ? ' <span class="reload">· applies on reload</span>' : '';
    if (t === 'bool') return `<label class="chk"><input type="checkbox" data-k="${k}" ${v ? 'checked' : ''}> ${label}${hint}</label>`;
    if (t === 'sel') return `<label>${label}${hint}<select data-k="${k}">${['separate', 'inline'].map(o => `<option ${o === v ? 'selected' : ''}>${o}</option>`).join('')}</select></label>`;
    return `<label>${label}${hint}<input type="number" data-k="${k}" value="${typeof v === 'number' ? +v.toFixed(3) : v}" min="${lo}" max="${hi}" step="${step}"></label>`;
  }).join('');
  const upd = () => {
    const g = k => +document.querySelector(`#mset-grid [data-k="${k}"]`).value, kvTok = m.kind === 'chat' && m.settings.ctx ? m.kv_gb * 1e9 / (m.settings.ctx * Math.max(1, m.settings.concurrency)) : 0;
    const kv = kvTok * g('ctx') * Math.max(1, g('concurrency')) / 1e9, extra = m.est_gb - 1.05 * m.weights_gb - m.kv_gb, est = 1.05 * m.weights_gb + extra + kv;
    const others = modelsNow.filter(x => x.name !== m.name && (x.state === 'ready' || x.state === 'loading')).reduce((a, x) => a + x.est_gb, 0), bud = (last && last.registry ? last.registry.memory.budget_gb : 0);
    const e = $('set-est'); e.className = 'est' + (bud && est + others > bud ? ' bad' : '');
    e.textContent = `Estimated memory when loaded: ${fmt(est, 1)} GB (weights ${fmt(m.weights_gb, 1)}${kvTok ? ' + KV cache ' + fmt(kv, 1) : ''}${extra > 0.5 ? ' + ' + fmt(extra, 1) + ' repacked' : ''})` + (bud && est + others > bud ? `. Does not fit next to the other loaded models in the ${fmt(bud, 0)} GB budget; idle ones will be evicted, busy or pinned ones cannot.` : '.') + (m.kind === 'chat' && !m.kv_known ? ' (KV size of this architecture is unknown, not included)' : '');
  };
  $('mset-grid').insertAdjacentHTML('beforebegin', '<div class="est" id="set-est"></div>');
  $('mset-grid').querySelectorAll('[data-k="ctx"],[data-k="concurrency"]').forEach(el => el.oninput = upd); upd();
  $('mset').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
$('mset-close').onclick = () => { $('mset').hidden = true; selModel = null; };
$('mset-apply').onclick = async () => {
  if (!selModel) return;
  const body = {};
  document.querySelectorAll('#mset-grid [data-k]').forEach(el => { body[el.dataset.k] = el.type === 'checkbox' ? el.checked : el.tagName === 'SELECT' ? el.value : +el.value; });
  try {
    const r = await adm(selModel, 'settings', 'PUT', body);
    $('mmsg').textContent = r.reload_needed.length ? `Saved. ${r.reload_needed.join(', ')} take effect after a reload ` : 'Saved and applied.';
    if (r.reload_needed.length) {
      const b = document.createElement('button'); b.className = 'mbtn'; b.textContent = 'Reload now'; b.style.marginLeft = '8px';
      b.onclick = async () => { b.disabled = true; try { await adm(selModel, 'unload'); for (let i = 0; i < 600; i++) { await new Promise(r => setTimeout(r, 500)); const l = await (await api('/admin/api/models')).json(); if (l.models.find(x => x.name === selModel).state === 'unloaded') break; } await adm(selModel, 'load'); $('mmsg').textContent = 'Reloading…'; } catch (e) { alert(e.message); } refreshModels(); };
      $('mmsg').appendChild(b);
    }
  } catch (e) { $('mmsg').textContent = 'Not saved: ' + e.message; }
  refreshModels();
};
function refreshModels() { api('/admin/api/models').then(r => r.json()).then(renderModels).catch(() => {}); }
function fillModelSelect() {
  api('/v1/models').then(r => r.json()).then(j => {
    const chats = j.data.filter(m => m.type === 'chat'), opt = m => `<option value="${esc(m.id)}">${esc(m.id)}${m.loaded ? '' : ' (not loaded)'}</option>`;
    for (const [id, first] of [['c-model', '<option value="">(server default)</option>'], ['cmp-a', ''], ['cmp-b', ''], ['b-model', '']]) {
      const sel = $(id), cur = sel.value; sel.innerHTML = first + chats.map(opt).join(''); if (cur) sel.value = cur;
      else if (['c-model', 'cmp-a', 'b-model'].includes(id) && chats.some(m => m.loaded)) sel.value = chats.find(m => m.loaded).id;   // no server default: start with a loaded model
      else if (id === 'cmp-b' && chats.length > 1) sel.selectedIndex = 1;
    }
  }).catch(() => {});
}
const TABS = ['dash', 'models', 'chat', 'bench', 'logs'];
function showTab(t) {
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === t));
  TABS.forEach(x => $('tab-' + x).hidden = x !== t);
  history.replaceState(null, '', t === 'dash' ? location.pathname + location.search : '#' + t);
  curTab = t;
  if (t === 'dash' && last) render(last); else if (t === 'models') { if (last) renderModels(last.registry); refreshModels(); } else if (t === 'chat') { fillModelSelect(); drawChat(); $('c-in').focus(); }
  else if (t === 'logs') pollLog(); else if (t === 'bench' && window.benchShow) benchShow();
}
let curTab = 'dash';
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));

// ---- server log tab
const logs = { lines: [], next: 0, paused: false, timer: null };
const logTime = t => new Date(t).toLocaleTimeString();
function drawLog() {
  const f = $('l-filter').value.toLowerCase(), box = $('logbox');
  const rows = logs.lines.filter(l => !f || l.text.toLowerCase().includes(f));
  box.innerHTML = rows.slice(-1500).map(l => `<div class="${/error|failed|panic|cannot|not found/i.test(l.text) ? 'e' : /warn/i.test(l.text) ? 'w' : ''}"><time>${logTime(l.t)}</time>${esc(l.text)}</div>`).join('');
  $('l-info').textContent = `${rows.length} of ${logs.lines.length} lines`;
  if ($('l-follow').checked) box.scrollTop = box.scrollHeight;
}
async function pollLog() {
  clearTimeout(logs.timer);
  if (curTab !== 'logs') return;
  if (!logs.paused) {
    try { const j = await (await api('/admin/api/log?since=' + logs.next)).json(); if (j.lines.length) { logs.lines.push(...j.lines); if (logs.lines.length > 5000) logs.lines.splice(0, logs.lines.length - 5000); drawLog(); } logs.next = j.next; } catch (_) {}
  }
  logs.timer = setTimeout(pollLog, 1500);
}
$('l-filter').oninput = drawLog;
$('l-pause').onclick = () => { logs.paused = !logs.paused; $('l-pause').textContent = logs.paused ? 'Resume' : 'Pause'; };
$('l-dl').onclick = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([logs.lines.map(l => new Date(l.t).toISOString() + ' ' + l.text).join('\n')], { type: 'text/plain' })); a.download = 'bozenai-server.log'; a.click(); };

// live updates over SSE; reconnects on its own, falls back to polling if the stream is unavailable
function connect() {
  const es = new EventSource('/metrics/stream' + (KEY() ? '?key=' + encodeURIComponent(KEY()) : ''));
  es.onmessage = e => { try { render(JSON.parse(e.data)); } catch (_) {} };
  es.onerror = () => { $('status').className = 'pill down'; $('status-text').textContent = 'reconnecting'; };
}
api('/metrics').then(r => r.json()).then(render).catch(() => {});
// ?once = a single snapshot (static captures / screenshots); otherwise live
if (!new URLSearchParams(location.search).has('once')) connect();
addEventListener('resize', () => last && render(last));

// ---- in-browser benchmark (through this server's public API)
function mulberry32(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const VOCAB = (() => {
  const r = mulberry32(12345), C = 'bcdfghklmnprstvwz', V = 'aeiou', w = [];
  while (w.length < 2000) { let x = ''; const n = 1 + Math.floor(r() * 3); for (let i = 0; i < n; i++) x += C[Math.floor(r() * C.length)] + V[Math.floor(r() * V.length)] + (r() < .3 ? C[Math.floor(r() * C.length)] : ''); w.push(x); }
  return w;
})();
function benchText(chars, seed) {   // random words, unique per seed, ~chars long; the salt in front defeats the prefix cache
  const r = mulberry32(seed), out = [`Reference ${seed.toString(36)}:`]; let n = out[0].length;
  while (n < chars) { const w = VOCAB[Math.floor(r() * VOCAB.length)]; out.push(w); n += w.length + 1; }
  return out.join(' ');
}
const bench = { runs: store.get('bozenai.bench', []), cur: null, ctl: null, overlay: new Set() };
const benchTask = 'Read the text above, then write a long, imaginative story of your own.';
async function benchOne(model, chars, gen, signal) {
  const seed = Math.floor(Math.random() * 2 ** 31);
  const body = { model, messages: [{ role: 'user', content: benchText(chars, seed) + '\n\n' + benchTask }], max_tokens: gen, temperature: 0.7, chat_template_kwargs: { enable_thinking: false } };
  return streamChat(body, signal);
}
function benchChart(svg, runs, field) {
  const W = svg.clientWidth || 500, H = svg.clientHeight || 180, L = 44, R = 12, T = 8, B = 22, css = getComputedStyle(document.documentElement);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const xs = [...new Set(runs.flatMap(r => r.pts.map(p => p.size)))].sort((a, b) => a - b), ymax = niceMax(Math.max(1, ...runs.flatMap(r => r.pts.map(p => p[field] || 0))));
  const X = v => xs.length < 2 ? (L + W - R) / 2 : L + xs.indexOf(v) / (xs.length - 1) * (W - L - R), Y = v => T + (1 - v / ymax) * (H - T - B);
  let g = '';
  for (let i = 0; i <= 4; i++) { const v = ymax * i / 4, y = Y(v); g += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" stroke="${css.getPropertyValue('--grid')}"/><text x="${L - 6}" y="${y + 3}" text-anchor="end">${fmtTok(v)}</text>`; }
  xs.forEach(x => g += `<text x="${X(x)}" y="${H - 6}" text-anchor="middle">${fmtTok(x)}</text>`);
  runs.forEach(r => {
    const col = css.getPropertyValue(r.color), pts = r.pts.filter(p => p[field] != null).sort((a, b) => a.size - b.size);
    g += `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts.map(p => X(p.size) + ',' + Y(p[field])).join(' ')}"/>`;
    pts.forEach(p => g += `<circle cx="${X(p.size)}" cy="${Y(p[field])}" r="4" fill="${col}" stroke="${css.getPropertyValue('--surface-1')}" stroke-width="2"><title>${esc(r.name)} · ${fmt(p.size)} tokens: ${fmt(p[field], 1)} tok/s</title></circle>`);
  });
  svg.innerHTML = g;
}
function summarize(run) {   // per prompt size: hot value = mean of the repetitions after the first (or the only one)
  const by = {}; run.rows.forEach(r => (by[r.size] = by[r.size] || []).push(r));
  return Object.entries(by).map(([size, rs]) => { const hot = rs.length > 1 ? rs.slice(1) : rs, avg = k => { const v = hot.map(r => r[k]).filter(x => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    return { size: +size, prompt: avg('prompt'), ttft_ms: avg('ttft_ms'), prefill_tps: avg('prefill_tps'), decode_tps: avg('decode_tps'), cold_ttft_ms: rs[0].ttft_ms }; }).sort((a, b) => a.size - b.size);
}
const COLORS = ['--series-1', '--series-2', '--series-3'];
function drawBench() {
  const shown = [bench.cur && { name: 'this run', color: COLORS[0], pts: summarize(bench.cur) }].filter(Boolean);
  [...bench.overlay].slice(0, 2).forEach((id, i) => { const r = bench.runs.find(x => x.id === id); if (r) shown.push({ name: `${r.model} ${new Date(r.t).toLocaleString()}`, color: COLORS[shown.length % 3], pts: summarize(r) }); });
  benchChart($('b-cpf'), shown, 'prefill_tps'); benchChart($('b-cdec'), shown, 'decode_tps');
  const cur = bench.cur;
  $('b-table').innerHTML = cur && cur.rows.length ? '<table><tr><th>target tokens</th><th>run</th><th>prompt tokens</th><th>TTFT ms</th><th>prefill tok/s</th><th>decode tok/s</th><th>generated</th></tr>' +
    cur.rows.map((r, i) => `<tr><td>${fmtTok(r.size)}</td><td>${r.rep === 0 ? 'cold' : 'hot ' + r.rep}</td><td>${fmt(r.prompt)}</td><td>${fmt(r.ttft_ms)}</td><td>${fmt(r.prefill_tps)}</td><td>${fmt(r.decode_tps, 1)}</td><td>${fmt(r.n)}</td></tr>`).join('') + '</table>' : '';
  $('b-hist').innerHTML = bench.runs.length ? '<table><tr><th>when</th><th>model</th><th>sizes</th><th>decode tok/s (smallest → largest)</th><th></th></tr>' + bench.runs.slice().reverse().map(r => { const s = summarize(r);
    return `<tr data-id="${r.id}"><td>${new Date(r.t).toLocaleString()}</td><td>${esc(r.model)}</td><td>${s.map(x => fmtTok(x.size)).join(', ')}</td><td>${fmt(s[0] && s[0].decode_tps, 1)} → ${fmt(s.length && s[s.length - 1].decode_tps, 1)}</td>
      <td class="act"><button class="mbtn" data-a="ov">${bench.overlay.has(r.id) ? 'Hide in charts' : 'Compare'}</button><button class="mbtn" data-a="csv">CSV</button><button class="mbtn" data-a="del">Delete</button></td></tr>`; }).join('') + '</table>' : '<div class="empty">No saved runs yet.</div>';
  document.querySelectorAll('#b-hist button').forEach(b => b.onclick = () => {
    const id = b.closest('tr').dataset.id, r = bench.runs.find(x => x.id === id), a = b.dataset.a;
    if (a === 'ov') { bench.overlay.has(id) ? bench.overlay.delete(id) : bench.overlay.add(id); }
    else if (a === 'del') { bench.runs = bench.runs.filter(x => x.id !== id); bench.overlay.delete(id); store.set('bozenai.bench', bench.runs); }
    else if (a === 'csv') { const csv = 'model,target_tokens,run,prompt_tokens,ttft_ms,prefill_tps,decode_tps,generated\n' + r.rows.map(x => [r.model, x.size, x.rep === 0 ? 'cold' : 'hot', x.prompt, Math.round(x.ttft_ms), Math.round(x.prefill_tps), x.decode_tps && x.decode_tps.toFixed(1), x.n].join(',')).join('\n');
      const l = document.createElement('a'); l.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); l.download = 'bozenai-bench.csv'; l.click(); }
    drawBench();
  });
}
window.benchShow = () => { fillModelSelect(); drawBench(); };
$('b-run').onclick = async () => {
  const model = $('b-model').value, sizes = $('b-ctx').value.split(/[,\s]+/).map(x => Math.round(parseFloat(x.replace(/k$/i, '')) * (/k$/i.test(x) ? 1000 : 1))).filter(x => x > 0), gen = +$('b-gen').value || 128, reps = Math.max(1, +$('b-rep').value || 1);
  if (!model || !sizes.length) { $('b-msg').textContent = 'Pick a model and at least one prompt size.'; return; }
  bench.ctl = new AbortController(); $('b-run').disabled = true; $('b-stop').disabled = false;
  bench.cur = { id: 'b' + Date.now(), t: Date.now(), model, gen, rows: [] };
  const say = t => $('b-msg').textContent = t;
  try {
    say('loading the model and measuring tokens per character …');
    const p1 = await benchOne(model, 400, 1, bench.ctl.signal), p2 = await benchOne(model, 4000, 1, bench.ctl.signal);
    const tpc = Math.max(0.05, (p2.prompt - p1.prompt) / (4000 - 400));   // tokens per character of the synthetic text
    for (const size of sizes) for (let rep = 0; rep < reps; rep++) {
      say(`${fmtTok(size)} tokens, run ${rep + 1} of ${reps} …`);
      const s = await benchOne(model, Math.round(size / tpc), gen, bench.ctl.signal);
      bench.cur.rows.push({ size, rep, prompt: s.prompt, n: s.n, ttft_ms: s.ttft_ms, prefill_tps: s.ttft_ms ? s.prompt / (s.ttft_ms / 1000) : null, decode_tps: s.decode_tps });
      drawBench();
    }
    say('Done. Saved to the list below.');
  } catch (e) { say(e.name === 'AbortError' ? 'Stopped.' : 'Failed: ' + e.message); }
  if (bench.cur.rows.length) { bench.runs.push(bench.cur); bench.runs = bench.runs.slice(-20); store.set('bozenai.bench', bench.runs); }
  bench.ctl = null; $('b-run').disabled = false; $('b-stop').disabled = true; drawBench();
};
$('b-stop').onclick = () => bench.ctl && bench.ctl.abort();

for (const t of TABS) if (location.hash === '#' + t || (t === 'models' && location.hash.startsWith('#models'))) showTab(t);
