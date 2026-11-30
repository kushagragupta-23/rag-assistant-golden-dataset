from __future__ import annotations

from urllib.parse import quote


THEME_CSS = r'''
.hero-art { position:relative; overflow:hidden; border:1px solid rgba(255,255,255,.12); border-radius:24px; background:rgba(255,255,255,.04); box-shadow:0 24px 70px rgba(0,0,0,.32), inset 0 1px 0 rgba(255,255,255,.05); }
.hero-art img { display:block; width:100%; height:auto; aspect-ratio:16/9; object-fit:cover; }
.hero-art::after { content:""; position:absolute; inset:0; background:linear-gradient(180deg,transparent 55%,rgba(0,0,0,.42)); pointer-events:none; }
.about { display:grid; grid-template-columns:minmax(0,1.1fr) minmax(280px,.9fr); gap:16px; margin:18px 0 8px; align-items:stretch; }
.about-card,.about-art { position:relative; overflow:hidden; border:1px solid rgba(255,255,255,.1); border-radius:28px; background:linear-gradient(180deg,rgba(255,255,255,.055),rgba(255,255,255,.02)),rgba(7,11,20,.72); backdrop-filter:blur(22px); box-shadow:0 28px 80px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.05); }
.about-card { padding:clamp(22px,3vw,34px); }
.about-kicker { color:var(--accent); font-family:var(--mono); font-size:10px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
.about h2 { margin:10px 0 12px; font-size:clamp(30px,4vw,52px); line-height:.95; letter-spacing:-.06em; }
.about-lede { max-width:760px; margin:0; color:#aeb8c9; font-size:clamp(14px,1.35vw,17px); line-height:1.7; }
.about-facts { display:flex; flex-wrap:wrap; gap:8px; margin:18px 0; }
.about-facts span { padding:7px 10px; border:1px solid color-mix(in srgb,var(--accent) 28%,rgba(255,255,255,.1)); border-radius:999px; color:#dbe4f2; background:color-mix(in srgb,var(--accent) 9%,rgba(255,255,255,.035)); font-size:12px; font-weight:750; }
.about-note { margin:0; color:#8f9bb0; font-size:13px; line-height:1.65; }
.about-links { display:flex; gap:10px; margin-top:18px; }
.about-links a { display:inline-flex; align-items:center; min-height:36px; padding:8px 13px; border:1px solid rgba(255,255,255,.12); border-radius:999px; color:var(--text); text-decoration:none; font-size:12px; font-weight:800; background:rgba(255,255,255,.045); transition:transform .2s,border-color .2s,background .2s; }
.about-links a:hover { transform:translateY(-1px); border-color:color-mix(in srgb,var(--accent) 45%,rgba(255,255,255,.12)); background:color-mix(in srgb,var(--accent) 12%,rgba(255,255,255,.05)); }
.about-art { min-height:280px; display:grid; place-items:center; background:radial-gradient(circle at 50% 30%,color-mix(in srgb,var(--accent) 18%,transparent),transparent 62%),rgba(255,255,255,.025); }
.about-orbit { position:absolute; width:230px; height:230px; border:1px solid color-mix(in srgb,var(--accent) 38%,transparent); border-radius:50%; animation:spin 16s linear infinite; }
.about-orbit.two { width:330px; height:330px; border-color:color-mix(in srgb,var(--accent2) 30%,transparent); animation-duration:24s; animation-direction:reverse; }
.about-core { position:relative; display:grid; place-items:center; width:104px; height:104px; border-radius:32px; color:#020617; font-weight:950; letter-spacing:-.05em; background:linear-gradient(135deg,var(--accent),var(--accent2)); box-shadow:0 0 50px color-mix(in srgb,var(--accent) 35%,transparent); }
@keyframes spin { to { transform:rotate(360deg); } }
body[data-theme='rag'] { --sans:"Space Grotesk",Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#03111f; --bg2:#071a2c; --panel:rgba(8,24,40,.74); --panel2:rgba(4,15,27,.9); --line:rgba(125,211,252,.16); --line2:rgba(125,211,252,.28); --text:#effaff; --muted:#9db8cf; --muted2:#6f8ba4; }
body[data-theme='rag'] .hero { grid-template-columns:minmax(0,1fr) minmax(360px,.92fr); }
body[data-theme='rag'] .hero-side { order:-1; }
body[data-theme='rag'] .metric { border-radius:18px; }
body[data-theme='agent'] { --sans:"IBM Plex Sans",Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#120507; --bg2:#1d090b; --panel:rgba(38,10,13,.76); --panel2:rgba(18,5,8,.92); --line:rgba(251,113,133,.18); --line2:rgba(251,113,133,.32); --text:#fff1f2; --muted:#d8a0aa; --muted2:#9b6f7c; }
body[data-theme='agent'] .hero { grid-template-columns:1fr; min-height:300px; }
body[data-theme='agent'] .hero-side { grid-template-columns:repeat(3,minmax(0,1fr)); }
body[data-theme='agent'] .hero-art { grid-column:1/-1; order:-1; }
body[data-theme='agent'] .pipeline-step { border-radius:12px; font-family:var(--mono); }
body[data-theme='agent'] .panel { border-radius:14px; }
body[data-theme='triage'] { --sans:Sora,Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#03130f; --bg2:#062019; --panel:rgba(8,34,28,.74); --panel2:rgba(4,22,18,.9); --line:rgba(74,222,128,.16); --line2:rgba(74,222,128,.3); --text:#effff5; --muted:#9dc7b4; --muted2:#6f9884; }
body[data-theme='triage'] .hero { grid-template-columns:minmax(0,1.05fr) minmax(360px,.95fr); }
body[data-theme='triage'] .hero-side { order:2; }
body[data-theme='triage'] .workspace { grid-template-columns:minmax(360px,420px) minmax(0,1fr); }
body[data-theme='extract'] { --sans:Manrope,Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#0d0a06; --bg2:#171009; --panel:rgba(38,27,14,.74); --panel2:rgba(18,13,7,.9); --line:rgba(251,191,36,.16); --line2:rgba(251,191,36,.3); --text:#fff8ea; --muted:#d8c4a5; --muted2:#9c8464; }
body[data-theme='extract'] .hero { grid-template-columns:minmax(0,1.12fr) minmax(340px,.88fr); }
body[data-theme='extract'] .hero-side { order:-1; }
body[data-theme='extract'] .panel { border-radius:20px; }
body[data-theme='extract'] .answer { background:rgba(255,248,234,.055); }
body[data-theme='monitor'] { --sans:"IBM Plex Sans",Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#070a08; --bg2:#0d120e; --panel:rgba(15,24,18,.78); --panel2:rgba(7,12,9,.92); --line:rgba(110,231,183,.15); --line2:rgba(110,231,183,.28); --text:#eefbf3; --muted:#9dbfa9; --muted2:#6d8a78; }
body[data-theme='monitor'] .hero { grid-template-columns:minmax(0,1fr) minmax(320px,.78fr); min-height:280px; padding-top:34px; }
body[data-theme='monitor'] .metrics { margin-top:4px; }
body[data-theme='monitor'] .panel { border-radius:16px; }
body[data-theme='monitor'] .table-wrap { border-radius:14px; }
body[data-theme='mcp'] { --sans:Outfit,Inter,ui-sans-serif,system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; --bg:#080716; --bg2:#100c24; --panel:rgba(22,17,48,.76); --panel2:rgba(10,8,24,.92); --line:rgba(129,140,248,.16); --line2:rgba(129,140,248,.3); --text:#f3f1ff; --muted:#aaa4cf; --muted2:#716b96; }
body[data-theme='mcp'] .hero { grid-template-columns:1fr; min-height:320px; text-align:center; }
body[data-theme='mcp'] .hero > div:first-child { max-width:900px; margin:0 auto; }
body[data-theme='mcp'] .subtitle { margin-left:auto; margin-right:auto; }
body[data-theme='mcp'] .hero-side { max-width:820px; margin:0 auto; width:100%; grid-template-columns:1fr; }
body[data-theme='mcp'] .hero-art { order:-1; }
@media (max-width:1120px) { .about { grid-template-columns:1fr; } .about-art { min-height:220px; } }
'''

ABOUT_HTML = '''
  <section class="about reveal" aria-label="About Kushagra Gupta">
    <div class="about-card">
      <div class="about-kicker">Built by</div>
      <h2>Kushagra Gupta</h2>
      <p class="about-lede">AI &amp; Data Science PGP 2027 at Jio Institute · B.Tech CSE, SRMIST (8.78 CGPA) · former HCLTech Graduate Engineer Trainee · AI Intern at IntellAxis AI · NTU Singapore exchange.</p>
      <div class="about-facts"><span>RAG &amp; agents</span><span>LLM evals</span><span>Document AI</span><span>Automation</span><span>MCP security</span><span>Open source</span></div>
      <p class="about-note">Led the technology track for the first-place Jio AI-Native case competition and ships production-style AI systems with tests, Docker, observability, and audit trails.</p>
      <div class="about-links"><a href="https://github.com/kushagragupta-23" target="_blank" rel="noreferrer">GitHub</a><a href="https://huggingface.co/kushagragupta1998" target="_blank" rel="noreferrer">Hugging Face</a></div>
    </div>
    <div class="about-art" aria-hidden="true"><div class="about-orbit"></div><div class="about-orbit two"></div><div class="about-core">KG</div></div>
  </section>
'''


def _art_svg(theme: str, accent: str, accent_2: str) -> str:
    motifs = {
        "rag": f'<g stroke="{accent}" stroke-opacity=".55" stroke-width="2"><path d="M120 500 300 360l160-90 220 80 180-70" fill="none"/><path d="M300 360l120 180 260-40" fill="none"/><path d="M420 180l160 180" fill="none"/></g><g fill="{accent_2}"><circle cx="120" cy="500" r="14"/><circle cx="300" cy="360" r="18"/><circle cx="420" cy="180" r="14"/><circle cx="640" cy="270" r="20"/><circle cx="820" cy="200" r="14"/><circle cx="760" cy="430" r="16"/></g><g fill="{accent}"><rect x="250" y="470" width="90" height="120" rx="12" opacity=".85"/><rect x="390" y="500" width="90" height="120" rx="12" opacity=".65"/></g>',
        "agent": f'<path d="M600 150 820 250v210c0 150-90 240-220 290-130-50-220-140-220-290V250L600 150Z" fill="none" stroke="{accent}" stroke-width="10" opacity=".9"/><rect x="520" y="360" width="160" height="125" rx="18" fill="{accent_2}" opacity=".85"/><path d="M565 360v-45a35 35 0 0 1 70 0v45" fill="none" stroke="{accent}" stroke-width="12"/><circle cx="600" cy="420" r="15" fill="#081018"/><path d="M600 430v28" stroke="#081018" stroke-width="10" stroke-linecap="round"/><path d="M250 520l80-80 60 60 120-140" fill="none" stroke="{accent_2}" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>',
        "triage": f'<g opacity=".9"><rect x="140" y="220" width="250" height="330" rx="24" fill="{accent}" opacity=".16" stroke="{accent}" stroke-width="4"/><rect x="475" y="180" width="250" height="370" rx="24" fill="{accent_2}" opacity=".16" stroke="{accent_2}" stroke-width="4"/><rect x="810" y="240" width="250" height="310" rx="24" fill="{accent}" opacity=".1" stroke="{accent}" stroke-width="4"/></g><g fill="#fff" opacity=".85"><rect x="175" y="270" width="180" height="18" rx="9"/><rect x="175" y="320" width="130" height="14" rx="7"/><rect x="175" y="365" width="160" height="14" rx="7"/><rect x="510" y="235" width="180" height="18" rx="9"/><rect x="510" y="285" width="140" height="14" rx="7"/><rect x="510" y="330" width="170" height="14" rx="7"/><rect x="845" y="290" width="180" height="18" rx="9"/><rect x="845" y="340" width="130" height="14" rx="7"/><rect x="845" y="385" width="150" height="14" rx="7"/></g><g stroke="{accent_2}" stroke-width="8" fill="none" stroke-linecap="round"><path d="M390 390h70M725 390h70"/></g>',
        "extract": f'<g transform="rotate(-4 600 360)"><rect x="360" y="140" width="480" height="440" rx="28" fill="{accent}" opacity=".14" stroke="{accent}" stroke-width="6"/><rect x="410" y="205" width="380" height="24" rx="12" fill="{accent_2}" opacity=".8"/><rect x="410" y="270" width="300" height="18" rx="9" fill="#fff" opacity=".55"/><rect x="410" y="315" width="340" height="18" rx="9" fill="#fff" opacity=".4"/><rect x="410" y="360" width="260" height="18" rx="9" fill="#fff" opacity=".45"/><rect x="410" y="430" width="180" height="80" rx="14" fill="{accent_2}" opacity=".28" stroke="{accent_2}" stroke-width="4"/></g><g fill="none" stroke="{accent}" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"><path d="M800 560l45 45 90-110"/></g><circle cx="845" cy="150" r="70" fill="{accent_2}" opacity=".2"/>',
        "monitor": f'<g fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M120 520V300" stroke="{accent_2}" stroke-width="8" opacity=".55"/><path d="M220 520V380" stroke="{accent}" stroke-width="8" opacity=".65"/><path d="M320 520V250" stroke="{accent_2}" stroke-width="8" opacity=".75"/><path d="M420 520V180" stroke="{accent}" stroke-width="8" opacity=".9"/></g><path d="M120 430c120-160 240-220 360-120s240 40 360-80 180-120 240-60" fill="none" stroke="{accent}" stroke-width="10"/><circle cx="900" cy="180" r="18" fill="{accent_2}"/><g fill="{accent_2}" opacity=".8"><circle cx="180" cy="170" r="10"/><circle cx="360" cy="120" r="10"/><circle cx="600" cy="220" r="10"/><circle cx="840" cy="140" r="10"/></g><rect x="150" y="590" width="900" height="10" rx="5" fill="#ffffff" opacity=".08"/>',
        "mcp": f'<g transform="rotate(3 600 360)"><rect x="300" y="150" width="600" height="390" rx="30" fill="{accent}" opacity=".12" stroke="{accent}" stroke-width="6"/><rect x="300" y="150" width="600" height="70" rx="30" fill="{accent_2}" opacity=".22"/><circle cx="350" cy="185" r="10" fill="{accent}"/><circle cx="390" cy="185" r="10" fill="{accent_2}"/><circle cx="430" cy="185" r="10" fill="{accent}"/></g><g fill="none" stroke="{accent_2}" stroke-width="10" stroke-linecap="round"><path d="M430 390l80 80 160-180"/><path d="M690 300h120M750 240v120"/></g><g fill="{accent}" opacity=".9"><rect x="470" y="300" width="60" height="16" rx="8"/><rect x="470" y="345" width="100" height="16" rx="8"/><rect x="470" y="390" width="80" height="16" rx="8"/></g><circle cx="820" cy="520" r="90" fill="{accent_2}" opacity=".16"/>',
    }
    motif = motifs.get(theme, motifs["rag"])
    grid = "".join(f'<path d="M{120 + i * 90} 0v675M0 {120 + i * 90}h1200"/>' for i in range(8))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675">'
        f'<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#05070d"/><stop offset="1" stop-color="{accent}" stop-opacity=".32"/></linearGradient>'
        f'<radialGradient id="glow" cx=".5" cy=".45" r=".65"><stop stop-color="{accent_2}" stop-opacity=".38"/><stop offset="1" stop-color="{accent_2}" stop-opacity="0"/></radialGradient></defs>'
        '<rect width="1200" height="675" fill="url(#bg)"/><rect width="1200" height="675" fill="url(#glow)"/>'
        f'<g opacity=".16" stroke="#ffffff" stroke-width="2">{grid}</g>{motif}</svg>'
    )


def art_data_uri(theme: str, accent: str, accent_2: str) -> str:
    return "data:image/svg+xml;charset=utf-8," + quote(_art_svg(theme, accent, accent_2), safe="")
