// Collapsible development panel. Every control writes straight into `settings` (or calls back into the
// app), and the renderer reads those values every frame, so the controls change the actual rendering.

import { applyPreset, PRESETS, QualityName, settings } from '../core/config';

export interface PanelHooks {
  stats: () => [string, string][];
  viewpoints: { name: string; go: () => void }[];
  resetCamera: () => void;
  toggleWalk: () => void;
  regenerate: (seed: number) => void;
}

export class DebugPanel {
  private el: HTMLElement;
  private statsEl!: HTMLElement;
  private graph!: HTMLCanvasElement;
  private frameTimes = new Float32Array(160);
  private ftIndex = 0;
  private acc = 0;
  private frames = 0;
  private lastUpdate = 0;
  fps = 0;
  frameMs = 0;
  private refreshers: (() => void)[] = [];

  constructor(private hooks: PanelHooks) {
    this.el = document.getElementById('debug')!;
    this.build();
    addEventListener('keydown', (e) => {
      if (e.code === 'F1' || e.code === 'Backquote') { e.preventDefault(); this.el.classList.toggle('hidden'); }
    });
  }

  private build() {
    const h = this.hooks;
    this.el.innerHTML = '';
    const hdr = document.createElement('div');
    hdr.className = 'hdr';
    hdr.innerHTML = '<b>Debug</b><span>▾</span>';
    hdr.onclick = () => this.el.classList.toggle('collapsed');
    const body = document.createElement('div');
    body.className = 'body';
    this.el.append(hdr, body);

    const section = (t: string) => { const e = document.createElement('h3'); e.textContent = t; body.append(e); };
    section('Performance');
    this.statsEl = document.createElement('div');
    body.append(this.statsEl);
    this.graph = document.createElement('canvas');
    this.graph.className = 'graph';
    this.graph.width = 280; this.graph.height = 38;
    body.append(this.graph);

    section('Rendering');
    const sel = document.createElement('select');
    for (const k of Object.keys(PRESETS)) { const o = document.createElement('option'); o.value = k; o.textContent = k; sel.append(o); }
    sel.value = settings.qualityName;
    sel.onchange = () => { applyPreset(sel.value as QualityName); this.refreshers.forEach((f) => f()); };
    this.row(body, 'Quality', sel);
    this.slider(body, 'Render scale', 0.4, 1, 0.05, () => settings.q.renderScale, (v) => (settings.q.renderScale = v));
    this.slider(body, 'Veg. density', 0, 1.5, 0.05, () => settings.vegetationDensity, (v) => (settings.vegetationDensity = v));
    this.slider(body, 'Render dist.', 0.4, 2, 0.05, () => settings.renderDistance, (v) => (settings.renderDistance = v));
    this.slider(body, 'Shadow dist.', 60, 900, 10, () => settings.q.shadowDistance, (v) => (settings.q.shadowDistance = v));
    this.check(body, 'Show terrain LOD', () => settings.showTerrainLod, (v) => (settings.showTerrainLod = v));
    this.check(body, 'Freeze culling', () => settings.freezeCulling, (v) => (settings.freezeCulling = v));

    section('Environment');
    this.slider(body, 'Time of day', 5.5, 19.5, 0.05, () => settings.timeOfDay, (v) => (settings.timeOfDay = v), (v) => {
      const hh = Math.floor(v), mm = Math.round((v - hh) * 60);
      return `${hh}:${String(mm).padStart(2, '0')}`;
    });
    this.slider(body, 'Time flow', 0, 0.2, 0.005, () => settings.timeFlow, (v) => (settings.timeFlow = v), (v) => (v ? `${(v * 60).toFixed(1)}m/s` : 'off'));
    this.slider(body, 'Fog density', 0, 3, 0.05, () => settings.fogDensity, (v) => (settings.fogDensity = v));
    this.slider(body, 'Haze', 0, 3, 0.05, () => settings.haze, (v) => (settings.haze = v));
    this.slider(body, 'Wind', 0, 1.5, 0.05, () => settings.wind, (v) => (settings.wind = v));
    this.slider(body, 'Exposure', -2, 2, 0.1, () => settings.exposureBias, (v) => (settings.exposureBias = v));

    section('World');
    const seed = document.createElement('input');
    seed.type = 'number';
    seed.value = String(settings.seed);
    seed.style.width = '90px';
    const regen = this.button('Regenerate', () => h.regenerate(Number(seed.value) >>> 0));
    const wrap = document.createElement('span');
    wrap.append(seed, ' ', regen);
    this.row(body, 'Seed', wrap);

    section('Camera');
    const btns = document.createElement('div');
    btns.className = 'btns';
    btns.append(this.button('Reset camera', h.resetCamera), this.button('Walk / fly (G)', h.toggleWalk));
    body.append(btns);
    const vps = document.createElement('div');
    vps.className = 'btns';
    h.viewpoints.forEach((v, i) => vps.append(this.button(`${i + 1} ${v.name}`, v.go)));
    body.append(vps);
  }

  private row(parent: HTMLElement, label: string, ctl: HTMLElement) {
    const r = document.createElement('div');
    r.className = 'ctl';
    const l = document.createElement('label');
    l.textContent = label;
    r.append(l, ctl);
    ctl.style.gridColumn = 'span 2';
    parent.append(r);
  }

  private button(t: string, f: () => void) {
    const b = document.createElement('button');
    b.textContent = t;
    b.onclick = (e) => { e.stopPropagation(); f(); (e.target as HTMLElement).blur(); };
    return b;
  }

  private slider(parent: HTMLElement, label: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void, fmt?: (v: number) => string) {
    const r = document.createElement('div');
    r.className = 'ctl';
    const l = document.createElement('label');
    l.textContent = label;
    const inp = document.createElement('input');
    inp.type = 'range'; inp.min = String(min); inp.max = String(max); inp.step = String(step);
    const out = document.createElement('output');
    const show = () => { const v = get(); inp.value = String(v); out.textContent = fmt ? fmt(v) : v.toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0); };
    inp.oninput = () => { set(Number(inp.value)); show(); };
    show();
    this.refreshers.push(show);
    r.append(l, inp, out);
    parent.append(r);
  }

  private check(parent: HTMLElement, label: string, get: () => boolean, set: (v: boolean) => void) {
    const r = document.createElement('div');
    r.className = 'ctl';
    const l = document.createElement('label');
    l.textContent = label;
    const inp = document.createElement('input');
    inp.type = 'checkbox';
    inp.checked = get();
    inp.onchange = () => set(inp.checked);
    inp.style.justifySelf = 'start';
    r.append(l, inp);
    parent.append(r);
  }

  refresh() { this.refreshers.forEach((f) => f()); }

  tick(dtMs: number, now: number) {
    this.frameTimes[this.ftIndex++ % this.frameTimes.length] = dtMs;
    this.acc += dtMs;
    this.frames++;
    if (now - this.lastUpdate < 250) return;
    this.fps = (this.frames * 1000) / Math.max(1, this.acc);
    this.frameMs = this.acc / Math.max(1, this.frames);
    this.acc = 0; this.frames = 0; this.lastUpdate = now;
    if (this.el.classList.contains('hidden') || this.el.classList.contains('collapsed')) return;
    const rows = this.hooks.stats();
    this.statsEl.innerHTML = rows.map(([k, v]) => `<div class="row"><span>${k}</span><span>${v}</span></div>`).join('');
    // frame time graph (16.7 / 33.3 ms guides)
    const g = this.graph.getContext('2d')!;
    const W = this.graph.width, H = this.graph.height;
    g.clearRect(0, 0, W, H);
    const scale = H / 50;
    g.strokeStyle = 'rgba(255,255,255,0.15)';
    for (const ms of [16.7, 33.3]) { g.beginPath(); g.moveTo(0, H - ms * scale); g.lineTo(W, H - ms * scale); g.stroke(); }
    g.fillStyle = '#d6a84e';
    const n = this.frameTimes.length;
    for (let i = 0; i < n; i++) {
      const v = this.frameTimes[(this.ftIndex + i) % n];
      const bh = Math.min(H, v * scale);
      g.fillRect((i / n) * W, H - bh, W / n + 0.5, bh);
    }
  }
}
