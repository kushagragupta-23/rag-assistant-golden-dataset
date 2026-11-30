from __future__ import annotations

import html

from portfolio_theme import ABOUT_HTML, THEME_CSS, art_data_uri


def render_page(
    *,
    title: str,
    eyebrow: str,
    description: str,
    body: str,
    script: str = "",
    steps: list[str] | None = None,
    accent: str = "#38bdf8",
    accent_2: str = "#8b5cf6",
    theme: str = "console",
    art: str = "",
) -> str:
    safe_title = html.escape(title)
    page = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#05070c">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&family=Sora:wght@500;600;700;800&family=Manrope:wght@500;600;700;800&family=Outfit:wght@500;600;700;800&family=IBM+Plex+Sans:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #05070c;
  --bg2: #090d16;
  --panel: rgba(12, 17, 29, 0.72);
  --panel2: rgba(7, 11, 20, 0.88);
  --line: rgba(255,255,255,.085);
  --line2: rgba(255,255,255,.16);
  --text: #f4f7fb;
  --muted: #9aa6b8;
  --muted2: #667085;
  --accent: __ACCENT__;
  --accent2: __ACCENT2__;
  --good: #3ddc97;
  --warn: #f7c948;
  --bad: #ff6b8a;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  --sans: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --ease: cubic-bezier(.16,1,.3,1);
  --mx: 50%;
  --my: 20%;
}
* { box-sizing: border-box; }
html { color-scheme: dark; scroll-behavior: smooth; }
body {
  margin: 0;
  min-height: 100vh;
  overflow-x: hidden;
  color: var(--text);
  font-family: var(--sans);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
body::before {
  content: "";
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background:
    radial-gradient(720px circle at var(--mx) var(--my), color-mix(in srgb, var(--accent) 13%, transparent), transparent 48%),
    radial-gradient(circle at 15% 10%, color-mix(in srgb, var(--accent) 12%, transparent), transparent 32rem),
    radial-gradient(circle at 85% 0%, color-mix(in srgb, var(--accent2) 12%, transparent), transparent 35rem),
    linear-gradient(180deg, rgba(5,7,12,.18), #05070c 78%);
}
body::after {
  content: "";
  position: fixed;
  inset: 0;
  z-index: 2;
  pointer-events: none;
  opacity: .42;
  background-image:
    linear-gradient(rgba(255,255,255,.032) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.032) 1px, transparent 1px);
  background-size: 42px 42px;
  mask-image: linear-gradient(to bottom, black, transparent 76%);
}
#webgl {
  position: fixed;
  inset: 0;
  z-index: 1;
  width: 100vw;
  height: 100vh;
  pointer-events: none;
  opacity: .88;
}
#noise {
  position: fixed;
  inset: 0;
  z-index: 3;
  pointer-events: none;
  opacity: .055;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.7'/%3E%3C/svg%3E");
}
#scroll-progress {
  position: fixed;
  top: 0;
  left: 0;
  z-index: 100;
  width: 0%;
  height: 2px;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  box-shadow: 0 0 18px var(--accent);
}
a { color: inherit; }
button, input, select, textarea { font: inherit; }
button { -webkit-tap-highlight-color: transparent; }
::selection { background: color-mix(in srgb, var(--accent) 40%, transparent); }
.shell {
  position: relative;
  z-index: 5;
  width: min(1460px, calc(100% - 36px));
  margin: 0 auto;
  padding: 18px 0 42px;
}
.topbar {
  position: sticky;
  top: 14px;
  z-index: 50;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  padding: 9px 10px 9px 12px;
  border: 1px solid rgba(255,255,255,.1);
  border-radius: 999px;
  background: rgba(5,8,14,.66);
  backdrop-filter: blur(24px) saturate(150%);
  box-shadow: 0 16px 50px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.04);
}
.brand { display: flex; align-items: center; min-width: 0; gap: 11px; font-size: 14px; font-weight: 800; letter-spacing: -.02em; }
.brand-mark {
  width: 34px;
  height: 34px;
  position: relative;
  display: grid;
  place-items: center;
  flex: none;
  border-radius: 12px;
  overflow: hidden;
  color: #020617;
  font-size: 11px;
  font-weight: 950;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  box-shadow: 0 0 28px color-mix(in srgb, var(--accent) 36%, transparent);
}
.brand-mark::after {
  content:"";
  position:absolute;
  inset:-60%;
  background:linear-gradient(110deg,transparent 35%,rgba(255,255,255,.62) 48%,transparent 62%);
  transform:translateX(-80%) rotate(18deg);
  animation:shine 4.8s var(--ease) infinite;
}
.brand span:last-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.nav { display: flex; align-items: center; gap: 7px; color: var(--muted); font-size: 12px; font-weight: 650; }
.nav a, .status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  min-height: 32px;
  padding: 7px 11px;
  border: 1px solid rgba(255,255,255,.085);
  border-radius: 999px;
  text-decoration: none;
  background: rgba(255,255,255,.035);
  transition: border-color .2s, color .2s, background .2s, transform .2s;
}
.nav a:hover { color: var(--text); border-color: color-mix(in srgb, var(--accent) 42%, var(--line)); transform: translateY(-1px); }
.status-pill { color: #c8f7d7; }
.status-pill::before { content:""; width:7px; height:7px; border-radius:50%; background:#4ade80; box-shadow:0 0 12px #4ade80; }
.hero {
  display: grid;
  grid-template-columns: minmax(0, 1.28fr) minmax(350px, .72fr);
  gap: clamp(28px, 4vw, 70px);
  align-items: center;
  min-height: 355px;
  padding: clamp(42px, 6vw, 76px) 4px 28px;
}
.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 18px;
  color: var(--accent);
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: .15em;
  text-transform: uppercase;
}
.eyebrow::before { content:""; width: 28px; height: 1px; background: linear-gradient(90deg, transparent, var(--accent)); box-shadow: 0 0 12px var(--accent); }
h1 {
  max-width: 980px;
  margin: 0;
  font-size: clamp(44px, 7.1vw, 92px);
  line-height: .88;
  letter-spacing: -.075em;
  font-weight: 850;
}
.gradient-text {
  background: linear-gradient(112deg, #fff 0%, #eef4ff 36%, color-mix(in srgb, var(--accent) 88%, white) 72%, var(--accent2) 112%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  filter: drop-shadow(0 12px 38px rgba(0,0,0,.32));
}
.subtitle { max-width: 820px; margin: 22px 0 0; color: #a7b0c2; font-size: clamp(15px, 1.4vw, 18px); line-height: 1.72; letter-spacing: -.01em; }
.hero-side { position: relative; display: grid; gap: 12px; perspective: 900px; }
.hero-side::before {
  content:"";
  position:absolute;
  inset:-26px;
  z-index:-1;
  border-radius:34px;
  background: radial-gradient(circle at 50% 20%, color-mix(in srgb, var(--accent) 15%, transparent), transparent 68%);
  filter: blur(4px);
}
.pipeline-step {
  position: relative;
  display: grid;
  grid-template-columns: 32px 1fr;
  gap: 12px;
  align-items: center;
  padding: 14px 15px;
  border: 1px solid rgba(255,255,255,.095);
  border-radius: 18px;
  overflow: hidden;
  background: linear-gradient(180deg, rgba(255,255,255,.055), rgba(255,255,255,.022));
  backdrop-filter: blur(20px);
  color: #aab4c5;
  font-size: 13px;
  line-height: 1.45;
  box-shadow: 0 18px 54px rgba(0,0,0,.25), inset 0 1px 0 rgba(255,255,255,.05);
  transform-style: preserve-3d;
  transition: transform .35s var(--ease), border-color .25s, background .25s;
}
.pipeline-step::before {
  content:"";
  position:absolute;
  inset:0;
  background: radial-gradient(240px circle at var(--px,20%) var(--py,20%), color-mix(in srgb, var(--accent) 14%, transparent), transparent 48%);
  opacity:0;
  transition:opacity .25s;
}
.pipeline-step:hover { transform: translateY(-3px) rotateX(1.2deg) rotateY(-1.2deg); border-color: color-mix(in srgb, var(--accent) 36%, var(--line)); }
.pipeline-step:hover::before { opacity:1; }
.step-index {
  width: 30px;
  height: 30px;
  display: grid;
  place-items: center;
  border-radius: 10px;
  color: #020617;
  font-family: var(--mono);
  font-weight: 850;
  font-size: 11px;
  background: linear-gradient(135deg, var(--accent), color-mix(in srgb, var(--accent2) 72%, white));
  box-shadow: 0 0 20px color-mix(in srgb, var(--accent) 28%, transparent);
}
.metrics { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; margin: 12px 0 18px; }
.metric {
  position: relative;
  min-height: 112px;
  padding: 18px;
  border: 1px solid rgba(255,255,255,.09);
  border-radius: 22px;
  overflow: hidden;
  background: linear-gradient(180deg, rgba(255,255,255,.052), rgba(255,255,255,.018));
  backdrop-filter: blur(18px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.045), 0 18px 50px rgba(0,0,0,.18);
  transition: transform .28s var(--ease), border-color .22s, background .22s;
}
.metric::before {
  content:"";
  position:absolute;
  inset:0;
  opacity:0;
  background: radial-gradient(280px circle at var(--px,50%) var(--py,0%), color-mix(in srgb, var(--accent) 16%, transparent), transparent 52%);
  transition: opacity .22s;
}
.metric::after {
  content:"";
  position:absolute;
  left:18px;
  right:18px;
  top:0;
  height:1px;
  background:linear-gradient(90deg,transparent,color-mix(in srgb, var(--accent) 54%, transparent),transparent);
  opacity:.6;
}
.metric:hover { transform: translateY(-3px); border-color: color-mix(in srgb, var(--accent) 34%, var(--line)); }
.metric:hover::before { opacity:1; }
.metric-label { position:relative; color: #8994a8; font-family: var(--mono); font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .12em; }
.metric-value { position:relative; margin-top: 13px; font-family: var(--mono); font-size: clamp(27px,3vw,39px); line-height: .9; font-weight: 800; letter-spacing: -.07em; font-variant-numeric: tabular-nums; }
.metric-note { position:relative; margin-top: 11px; color: #6f7b90; font-size: 12px; line-height: 1.42; }
.metric.good .metric-value { color: var(--good); text-shadow: 0 0 24px rgba(61,220,151,.18); }
.metric.warn .metric-value { color: var(--warn); text-shadow: 0 0 24px rgba(247,201,72,.18); }
.metric.bad .metric-value { color: var(--bad); text-shadow: 0 0 24px rgba(255,107,138,.18); }
.metric.accent .metric-value { color: var(--accent); text-shadow: 0 0 24px color-mix(in srgb, var(--accent) 24%, transparent); }
.workspace { display: grid; grid-template-columns: minmax(360px, 440px) minmax(0,1fr); gap: 16px; align-items: stretch; }
.panel {
  position: relative;
  border: 1px solid rgba(255,255,255,.095);
  border-radius: 26px;
  overflow: hidden;
  background:
    linear-gradient(180deg, rgba(255,255,255,.052), rgba(255,255,255,.018)),
    rgba(7,11,20,.72);
  backdrop-filter: blur(24px) saturate(145%);
  box-shadow: 0 30px 90px rgba(0,0,0,.34), inset 0 1px 0 rgba(255,255,255,.05);
}
.panel::before {
  content:"";
  position:absolute;
  inset:0;
  z-index:0;
  pointer-events:none;
  background: radial-gradient(440px circle at var(--px,20%) var(--py,0%), color-mix(in srgb, var(--accent) 9%, transparent), transparent 48%);
  opacity:.72;
}
.panel::after {
  content:"";
  position:absolute;
  inset:0;
  z-index:0;
  pointer-events:none;
  border-radius:inherit;
  padding:1px;
  background: linear-gradient(115deg, transparent 8%, color-mix(in srgb, var(--accent) 42%, transparent) 32%, transparent 55%, color-mix(in srgb, var(--accent2) 24%, transparent) 82%, transparent);
  mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
  mask-composite: exclude;
  opacity:.38;
}
.panel > * { position: relative; z-index: 1; }
.panel-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  min-height: 59px;
  padding: 16px 19px;
  border-bottom: 1px solid rgba(255,255,255,.075);
  background: linear-gradient(180deg, rgba(255,255,255,.035), rgba(255,255,255,.012));
}
.panel-title { margin: 0; font-size: 14px; font-weight: 800; letter-spacing: -.025em; }
.panel-tag { color: var(--accent); font-family: var(--mono); font-size: 10px; font-weight: 700; letter-spacing: .11em; text-transform: uppercase; }
.panel-body { padding: 19px; }
.stack { display: grid; gap: 14px; }
.grid-2 { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; }
.grid-3 { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: 12px; }
.field label {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 8px;
  color: #818da2;
  font-family: var(--mono);
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .115em;
}
input, select, textarea {
  width: 100%;
  border: 1px solid rgba(255,255,255,.13);
  border-radius: 14px;
  outline: none;
  padding: 12px 13px;
  color: var(--text);
  caret-color: var(--accent);
  background: rgba(2,5,11,.62);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
  transition: border-color .18s, box-shadow .18s, background .18s;
}
input:hover, select:hover, textarea:hover { border-color: rgba(255,255,255,.2); }
input:focus, select:focus, textarea:focus { border-color: color-mix(in srgb, var(--accent) 72%, white); box-shadow: 0 0 0 4px color-mix(in srgb, var(--accent) 15%, transparent), 0 0 26px color-mix(in srgb, var(--accent) 8%, transparent); background: rgba(2,5,11,.86); }
textarea { min-height: 142px; resize: vertical; line-height: 1.55; }
select { appearance: none; background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%); background-position: calc(100% - 18px) 50%, calc(100% - 13px) 50%; background-size: 5px 5px; background-repeat: no-repeat; }
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; }
.chip, .segmented button {
  border: 1px solid rgba(255,255,255,.1);
  border-radius: 999px;
  padding: 8px 11px;
  color: #9ca8bb;
  background: rgba(255,255,255,.04);
  cursor: pointer;
  font-size: 12px;
  font-weight: 700;
  transition: transform .2s var(--ease), color .2s, border-color .2s, background .2s, box-shadow .2s;
}
.chip:hover, .chip.active, .segmented button:hover, .segmented button.active {
  color: var(--text);
  border-color: color-mix(in srgb, var(--accent) 45%, var(--line));
  background: color-mix(in srgb, var(--accent) 13%, rgba(255,255,255,.035));
  box-shadow: 0 0 22px color-mix(in srgb, var(--accent) 10%, transparent);
  transform: translateY(-1px);
}
.segmented { display: grid; grid-template-columns: repeat(3,1fr); gap: 5px; padding: 5px; border: 1px solid rgba(255,255,255,.09); border-radius: 16px; background: rgba(2,5,11,.45); }
.segmented button { border-radius: 12px; padding: 10px 8px; }
.actions { display: flex; flex-wrap: wrap; gap: 10px; }
.btn {
  position: relative;
  isolation: isolate;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 43px;
  border: 0;
  border-radius: 14px;
  overflow: hidden;
  padding: 11px 16px;
  color: #020617;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  box-shadow: 0 14px 34px color-mix(in srgb, var(--accent) 18%, transparent), inset 0 1px 0 rgba(255,255,255,.32);
  font-weight: 850;
  letter-spacing: -.01em;
  cursor: pointer;
  text-decoration: none;
  transition: transform .2s var(--ease), filter .2s, opacity .2s, box-shadow .2s;
}
.btn::after {
  content:"";
  position:absolute;
  inset:-40% -80%;
  z-index:-1;
  background: linear-gradient(105deg, transparent 38%, rgba(255,255,255,.46) 50%, transparent 62%);
  transform: translateX(-65%) rotate(10deg);
  transition: transform .55s var(--ease);
}
.btn:hover { transform: translateY(-2px); filter: brightness(1.08); box-shadow: 0 18px 44px color-mix(in srgb, var(--accent) 24%, transparent), inset 0 1px 0 rgba(255,255,255,.35); }
.btn:hover::after { transform: translateX(65%) rotate(10deg); }
.btn.secondary { color: var(--text); background: rgba(255,255,255,.065); border: 1px solid rgba(255,255,255,.14); box-shadow: none; }
.btn.ghost { color: var(--accent); background: color-mix(in srgb, var(--accent) 9%, transparent); border: 1px solid color-mix(in srgb, var(--accent) 32%, transparent); box-shadow: none; }
.btn.danger { color: #fff1f2; background: rgba(190,18,60,.72); border: 1px solid rgba(251,113,133,.4); box-shadow: none; }
.btn:disabled { opacity: .58; cursor: wait; transform: none; }
.result-banner {
  display: flex;
  justify-content: space-between;
  gap: 14px;
  align-items: center;
  padding: 13px 15px;
  border-radius: 17px;
  border: 1px solid rgba(255,255,255,.09);
  background: rgba(255,255,255,.035);
}
.result-banner strong { font-size: 13px; letter-spacing:-.01em; }
.result-banner span { color: var(--muted); font-size: 12px; text-align:right; }
.result-banner.good { border-color: rgba(61,220,151,.32); background: rgba(6,78,59,.18); }
.result-banner.warn { border-color: rgba(247,201,72,.32); background: rgba(120,53,15,.16); }
.result-banner.bad { border-color: rgba(255,107,138,.32); background: rgba(127,29,29,.18); }
.output { min-height: 100%; }
.empty-state {
  position: relative;
  display: grid;
  place-items: center;
  min-height: 300px;
  padding: 28px;
  border: 1px dashed rgba(255,255,255,.16);
  border-radius: 21px;
  overflow: hidden;
  color: var(--muted);
  text-align: center;
  background:
    radial-gradient(circle at 50% 0%, color-mix(in srgb, var(--accent) 11%, transparent), transparent 46%),
    rgba(2,5,11,.32);
}
.empty-state::before {
  content:"";
  position:absolute;
  inset:0;
  background: repeating-linear-gradient(0deg, transparent 0 8px, rgba(255,255,255,.018) 8px 9px);
  mask-image: radial-gradient(circle at center, black, transparent 82%);
}
.empty-state > div { position:relative; }
.empty-state p { max-width: 520px; margin: 10px auto 0; line-height:1.6; }
.empty-icon {
  width: 62px;
  height: 62px;
  margin: 0 auto 16px;
  display: grid;
  place-items: center;
  border-radius: 20px;
  border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent);
  background: color-mix(in srgb, var(--accent) 12%, transparent);
  color: var(--accent);
  font-size: 25px;
  box-shadow: 0 0 32px color-mix(in srgb, var(--accent) 15%, transparent), inset 0 1px 0 rgba(255,255,255,.1);
  animation: float 4.2s ease-in-out infinite;
}
.answer { padding: 17px; border-radius: 18px; border: 1px solid rgba(255,255,255,.095); background: rgba(2,5,11,.48); line-height: 1.68; color:#dce4ef; }
.cards { display: grid; gap: 11px; }
.item-card {
  position:relative;
  padding: 15px;
  border: 1px solid rgba(255,255,255,.09);
  border-radius: 17px;
  overflow:hidden;
  background: rgba(255,255,255,.04);
  transition: transform .2s var(--ease), border-color .2s, background .2s;
}
.item-card::before { content:""; position:absolute; inset:0; background:radial-gradient(250px circle at var(--px,20%) var(--py,0%), color-mix(in srgb, var(--accent) 9%, transparent), transparent 52%); opacity:0; transition:opacity .2s; }
.item-card:hover { transform: translateY(-2px); border-color: color-mix(in srgb, var(--accent) 35%, var(--line)); }
.item-card:hover::before { opacity:1; }
.item-card > * { position:relative; }
.item-head { display: flex; justify-content: space-between; gap: 12px; align-items: center; margin-bottom: 9px; }
.item-title { font-weight: 800; font-size: 13px; letter-spacing:-.01em; }
.score { color: var(--accent); font-size: 11px; font-weight: 750; font-family: var(--mono); font-variant-numeric:tabular-nums; }
.item-body { color: var(--muted); font-size: 13px; line-height: 1.6; }
.kv-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 10px; }
.kv { padding: 12px; border: 1px solid rgba(255,255,255,.08); border-radius: 14px; background: rgba(2,5,11,.36); }
.kv .k { color: #79869b; font-family: var(--mono); font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .085em; }
.kv .v { margin-top: 6px; font-size: 13px; font-weight: 750; overflow-wrap: anywhere; font-variant-numeric:tabular-nums; }
.progress { height: 8px; overflow: hidden; border-radius: 999px; background: rgba(255,255,255,.075); box-shadow: inset 0 1px 2px rgba(0,0,0,.32); }
.progress > span { display: block; height: 100%; width: var(--w,0%); border-radius: inherit; background: linear-gradient(90deg, var(--accent), var(--accent2)); box-shadow: 0 0 14px color-mix(in srgb, var(--accent) 32%, transparent); }
.timeline { position: relative; display: grid; gap: 11px; }
.timeline-item { display: grid; grid-template-columns: 29px 1fr; gap: 10px; color: var(--muted); font-size: 13px; line-height: 1.55; }
.timeline-dot { width: 28px; height: 28px; display: grid; place-items: center; border-radius: 10px; background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.1); color: var(--accent); font-family: var(--mono); font-size: 11px; font-weight: 800; }
.timeline-item strong { display: block; color: var(--text); margin-bottom: 2px; }
.table-wrap { overflow: auto; border: 1px solid rgba(255,255,255,.09); border-radius: 18px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric:tabular-nums; }
th, td { padding: 12px 14px; text-align: left; border-bottom: 1px solid rgba(255,255,255,.075); }
th { color: #7f8b9f; font-family: var(--mono); font-size: 10px; letter-spacing: .1em; text-transform: uppercase; background: rgba(255,255,255,.035); }
tr:last-child td { border-bottom: 0; }
pre { margin: 0; padding: 16px; max-height: 420px; overflow: auto; border: 1px solid rgba(255,255,255,.09); border-radius: 18px; background: rgba(1,4,10,.88); color: #d5e6ff; font: 12px/1.6 var(--mono); box-shadow: inset 0 1px 0 rgba(255,255,255,.025); }
.footer { display: flex; justify-content: space-between; gap: 16px; margin-top: 22px; padding: 18px 2px 0; border-top: 1px solid rgba(255,255,255,.08); color: #707c91; font-size: 12px; }
.footer a { color: var(--accent); text-decoration: none; font-weight: 750; }
.hidden { display: none !important; }
.reveal { opacity: 0; transform: translateY(18px); transition: opacity .75s var(--ease), transform .75s var(--ease); }
.reveal.in { opacity: 1; transform: translateY(0); }
@keyframes shine { 0%,55% { transform:translateX(-90%) rotate(18deg); } 82%,100% { transform:translateX(90%) rotate(18deg); } }
@keyframes float { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-7px); } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: .001ms !important; animation-iteration-count: 1 !important; transition-duration: .001ms !important; scroll-behavior: auto !important; } #webgl { display:none; } }
@media (max-width: 1120px) { .hero, .workspace { grid-template-columns: 1fr; } .hero { min-height:auto; } .metrics { grid-template-columns: repeat(2,1fr); } }
@media (max-width: 700px) {
  .shell { width: min(100% - 22px, 1460px); padding-top: 10px; }
  .topbar { align-items:flex-start; border-radius:22px; flex-direction:column; }
  .nav { flex-wrap:wrap; }
  .hero { padding-top: 36px; }
  h1 { font-size: clamp(40px, 14vw, 64px); }
  .metrics,.grid-2,.grid-3,.kv-grid { grid-template-columns: 1fr; }
  .panel-body { padding:15px; }
  .result-banner { align-items:flex-start; flex-direction:column; }
  .result-banner span { text-align:left; }
  .footer { flex-direction:column; }
}
</style>
</head>
<body data-theme="__THEME__">
<div id="scroll-progress"></div>
<canvas id="webgl" aria-hidden="true"></canvas>
<div id="noise" aria-hidden="true"></div>
<div class="shell">
  <header class="topbar">
    <div class="brand"><div class="brand-mark"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 2.8 20 7.3v9.4l-8 4.5-8-4.5V7.3l8-4.5Z" stroke="currentColor" stroke-width="1.8"/><path d="M8 12h8M12 8v8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></div><span>__TITLE__</span></div>
    <nav class="nav" aria-label="Project links"><span class="status-pill">API online</span><a href="/docs" target="_blank" rel="noreferrer">API docs</a><a href="/health" target="_blank" rel="noreferrer">Health</a></nav>
  </header>
  <section class="hero reveal in">
    <div>
      <div class="eyebrow">__EYEBROW__</div>
      <h1><span class="gradient-text">__TITLE__</span></h1>
      <p class="subtitle">__DESCRIPTION__</p>
    </div>
    <div class="hero-side" aria-label="Execution pipeline">
__ART____PIPELINE_STEPS__
    </div>
  </section>
__BODY__
__ABOUT__
  <footer class="footer"><span>Kushagra Gupta · Open-source AI engineering portfolio</span><span><a href="/docs" target="_blank" rel="noreferrer">OpenAPI</a> · <a href="/health" target="_blank" rel="noreferrer">Health check</a></span></footer>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/0.149.0/three.min.js"></script>
<script>
const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pretty = (value) => JSON.stringify(value, null, 2);
const setBusy = (button, busy, label) => { if (!button) return; button.disabled = busy; if (label) button.textContent = label; };
const requestJSON = async (url, options={}) => { const response = await fetch(url, options); const data = await response.json().catch(() => ({detail: response.statusText})); if (!response.ok) throw new Error(data.detail || response.statusText); return data; };
const field = (label, value) => `<div class="kv"><div class="k">${esc(label)}</div><div class="v">${esc(value ?? '—')}</div></div>`;
const progress = (value, label='') => `<div style="display:grid;gap:7px"><div style="display:flex;justify-content:space-between;color:var(--muted);font-size:12px"><span>${esc(label)}</span><strong>${esc(value)}%</strong></div><div class="progress"><span style="--w:${Math.max(0,Math.min(100,Number(value)||0))}%"></span></div></div>`;

(function initMotionSystem() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = document.documentElement;
  window.addEventListener('pointermove', (event) => {
    const x = (event.clientX / Math.max(1, window.innerWidth)) * 100;
    const y = (event.clientY / Math.max(1, window.innerHeight)) * 100;
    root.style.setProperty('--mx', x.toFixed(2) + '%');
    root.style.setProperty('--my', y.toFixed(2) + '%');
  }, { passive: true });

  const progressBar = $('scroll-progress');
  const updateProgress = () => {
    const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    if (progressBar) progressBar.style.width = Math.min(100, (window.scrollY / max) * 100) + '%';
  };
  window.addEventListener('scroll', updateProgress, { passive: true });
  updateProgress();

  document.querySelectorAll('.metric,.pipeline-step,.item-card,.panel').forEach((el) => {
    el.addEventListener('pointermove', (event) => {
      const rect = el.getBoundingClientRect();
      el.style.setProperty('--px', ((event.clientX - rect.left) / Math.max(1, rect.width)) * 100 + '%');
      el.style.setProperty('--py', ((event.clientY - rect.top) / Math.max(1, rect.height)) * 100 + '%');
    }, { passive: true });
  });

  const revealItems = document.querySelectorAll('.metrics,.workspace,.footer');
  revealItems.forEach((el) => el.classList.add('reveal'));
  if ('IntersectionObserver' in window && !reduced) {
    const observer = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) { entry.target.classList.add('in'); observer.unobserve(entry.target); }
    }), { threshold: .08 });
    revealItems.forEach((el) => observer.observe(el));
  } else {
    revealItems.forEach((el) => el.classList.add('in'));
  }
})();

(function initWebGL() {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced || typeof THREE === 'undefined') return;
  try {
    const canvas = $('webgl');
    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.8));
    renderer.setSize(window.innerWidth, window.innerHeight);
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x05070c, 0.018);
    const camera = new THREE.PerspectiveCamera(58, window.innerWidth / window.innerHeight, .1, 120);
    camera.position.set(0, 0, 24);

    const accent = new THREE.Color('__ACCENT__');
    const accent2 = new THREE.Color('__ACCENT2__');

    const knot = new THREE.Mesh(
      new THREE.TorusKnotGeometry(6.3, 1.45, 170, 18, 2, 3),
      new THREE.MeshBasicMaterial({ color: accent, wireframe: true, transparent: true, opacity: .24 })
    );
    knot.position.set(10, 1.6, -8);
    knot.rotation.set(.8, .2, -.2);
    scene.add(knot);

    const core = new THREE.Mesh(
      new THREE.IcosahedronGeometry(3.1, 1),
      new THREE.MeshBasicMaterial({ color: accent2, wireframe: true, transparent: true, opacity: .19 })
    );
    core.position.set(-10, -2.8, -5);
    scene.add(core);

    const count = 1050;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const radius = 11 + Math.random() * 18;
      const theta = Math.random() * Math.PI * 2;
      const y = (Math.random() - .5) * 16;
      positions[i * 3] = Math.cos(theta) * radius;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = Math.sin(theta) * radius - 8;
      const mix = Math.random();
      const c = accent.clone().lerp(accent2, mix);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }
    const particleGeometry = new THREE.BufferGeometry();
    particleGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    particleGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const particles = new THREE.Points(
      particleGeometry,
      new THREE.PointsMaterial({ size: .082, vertexColors: true, transparent: true, opacity: .84, depthWrite: false, blending: THREE.AdditiveBlending })
    );
    scene.add(particles);

    const ringGroup = new THREE.Group();
    for (let i = 0; i < 3; i++) {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(10 + i * 2.7, .012, 8, 180),
        new THREE.MeshBasicMaterial({ color: i % 2 ? accent2 : accent, transparent: true, opacity: .12 - i * .025 })
      );
      ring.rotation.x = Math.PI / 2 + i * .17;
      ring.rotation.y = i * .24;
      ringGroup.add(ring);
    }
    ringGroup.position.y = -3.5;
    scene.add(ringGroup);

    let mouseX = 0;
    let mouseY = 0;
    window.addEventListener('pointermove', (event) => {
      mouseX = (event.clientX / window.innerWidth - .5) * 2;
      mouseY = (event.clientY / window.innerHeight - .5) * 2;
    }, { passive: true });
    window.addEventListener('resize', () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }, { passive: true });

    const clock = new THREE.Clock();
    function animate() {
      const t = clock.getElapsedTime();
      knot.rotation.x = .72 + t * .075;
      knot.rotation.y = t * .11;
      core.rotation.x = t * .11;
      core.rotation.y = -t * .13;
      particles.rotation.y = t * .018 + mouseX * .045;
      particles.rotation.x = mouseY * .025;
      ringGroup.rotation.z = t * .035;
      camera.position.x += (mouseX * 1.5 - camera.position.x) * .025;
      camera.position.y += (-mouseY * 1.1 - camera.position.y) * .025;
      camera.lookAt(0, 0, -5);
      renderer.render(scene, camera);
      requestAnimationFrame(animate);
    }
    animate();
  } catch (error) {
    console.warn('WebGL motion background disabled', error);
  }
})();
__SCRIPT__
</script>
</body>
</html>"""
    pipeline_steps = steps or [
        "Validate input and enforce safety controls before execution.",
        "Run the production workflow through typed backend contracts.",
        "Render auditable output, metrics, and failure traces immediately.",
    ]
    steps_html = "\n".join(
        f'      <div class="pipeline-step"><span class="step-index">{idx:02d}</span><span>{html.escape(step)}</span></div>'
        for idx, step in enumerate(pipeline_steps, start=1)
    )
    page = page.replace("@media (prefers-reduced-motion", THEME_CSS + "@media (prefers-reduced-motion", 1)
    art_uri = art or art_data_uri(theme, accent, accent_2)
    art_html = f'<figure class="hero-art reveal"><img src="{html.escape(art_uri, quote=True)}" alt="Generative project artwork for {html.escape(title)}"></figure>\n'
    return (
        page.replace("__PIPELINE_STEPS__", steps_html)
        .replace("__TITLE__", safe_title)
        .replace("__EYEBROW__", html.escape(eyebrow))
        .replace("__DESCRIPTION__", html.escape(description))
        .replace("__BODY__", body)
        .replace("__SCRIPT__", script)
        .replace("__ABOUT__", ABOUT_HTML)
        .replace("__ART__", art_html)
        .replace("__THEME__", html.escape(theme, quote=True))
        .replace("__ACCENT2__", accent_2)
        .replace("__ACCENT__", accent)
    )
