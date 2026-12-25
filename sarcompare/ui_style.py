# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Look of the web app: one stylesheet and the small HTML pieces (hero, module banners, chips, footer) shared by
all pages. The look follows the project website: a white page, large titles in Newsreader, and the colours left to real
photographs (static/img). Each module keeps an accent: ocean blue for Ground Motion, forest green for Forests & Biomass,
burnt orange for Disasters. Fonts are served by the app itself (static/fonts, SIL Open Font License), so visitors'
browsers do not contact a font service."""

from __future__ import annotations

import html

ACCENTS = {
    "motion": {"accent": "#1f5f8b", "deep": "#0b2e4f", "soft": "#e8f1f8", "ink": "#123b5c"},
    "forest": {"accent": "#2a7a4f", "deep": "#0f3d28", "soft": "#e8f4ec", "ink": "#174a30"},
    "disaster": {"accent": "#c2410c", "deep": "#7c2d12", "soft": "#fdf0e8", "ink": "#7c2d12"},
    "neutral": {"accent": "#1f5f8b", "deep": "#14324a", "soft": "#eef2f5", "ink": "#1f2933"},
}

CSS = """
<style>
:root{--accent:#1f5f8b;--accent-deep:#0b2e4f;--accent-soft:#e8f1f8;--accent-ink:#123b5c;
  --ink:#10212e;--ink2:#46586a;--muted:#5d6f80;--line:#dde4ea;--card:#ffffff;--page:#ffffff;
  --display:Newsreader,Georgia,serif;
  --shadow:0 1px 2px rgba(16,24,40,.05),0 1px 3px rgba(16,24,40,.04)}
[data-testid="stMainBlockContainer"]{max-width:1220px;padding-top:4.2rem;padding-bottom:1rem}
[data-testid="stHeader"]{background:rgba(255,255,255,.92);backdrop-filter:blur(6px)}
h1,h2,h3,h4{letter-spacing:-.01em;color:var(--ink)}

/* ---------- Home: the monsoon cloud, and the flood beside it (one real photograph each) */
.st-key-home_hero{position:relative;overflow:hidden;border-radius:20px;min-height:600px;justify-content:center;gap:0;
  padding:52px 56px 96px;margin:4px 0 34px;background:#fff url(app/static/img/home.webp) 50% 50%/cover}
.st-key-home_hero h1{font:500 4.15rem/1 var(--display);letter-spacing:-.032em;padding:0;margin:0;max-width:7.4em}
.st-key-home_hero .lead{font-size:1.1rem;line-height:1.55;color:var(--ink);margin:22px 0 0;max-width:min(26em,44%);
  text-shadow:0 0 12px #fff,0 0 4px #fff}
.st-key-home_hero *{position:static}
.st-key-home_hero::before{content:"";position:absolute;left:50%;right:0;bottom:0;height:72%;
  background:linear-gradient(rgba(5,18,30,0),rgba(5,18,30,.82))}
.st-key-home_hero .by{position:absolute;left:56px;bottom:32px;font-size:.92rem;margin:0;text-shadow:0 0 10px #fff,0 0 4px #fff}
.st-key-home_hero .fact{position:absolute;left:calc(50% + 44px);right:44px;bottom:34px;color:#fff}
.st-key-home_hero .fact strong{display:block;font:500 4.2rem/.95 var(--display);letter-spacing:-.03em;margin-bottom:10px}
.st-key-home_hero .fact b{font-weight:600;font-size:1rem}
.st-key-home_hero .fact p{margin:6px 0 0;font-size:.86rem;line-height:1.5;color:#e3ecf2}
.st-key-home_buttons{margin-top:44px}
.st-key-home_buttons a > :has([data-testid="stIconMaterial"]),.st-key-home_buttons [data-testid="stIconMaterial"]{display:none}
.st-key-home_buttons [data-testid="stPageLink-NavLink"]{border-radius:99px;padding:11px 26px;background:#cf4419}
.st-key-home_buttons [data-testid="stPageLink-NavLink"]:hover{background:#b23812}
.st-key-home_buttons > div:nth-child(2) [data-testid="stPageLink-NavLink"]{background:rgba(255,255,255,.78);
  box-shadow:inset 0 0 0 1.5px var(--ink)}
.st-key-home_buttons > div:nth-child(2) [data-testid="stPageLink-NavLink"] p{color:var(--ink)!important}
.st-key-home_buttons > div:nth-child(2) [data-testid="stPageLink-NavLink"]:hover{background:#fff}

/* ... three ways in, each with a real place and a real number */
.shot{position:relative;overflow:hidden;aspect-ratio:4/3;border-radius:14px;background-size:cover;background-position:50% 50%}
.shot::after{content:"";position:absolute;inset:40% 0 0 0;background:linear-gradient(rgba(5,18,30,0),rgba(5,18,30,.78))}
.shot strong{position:absolute;z-index:1;left:20px;right:14px;bottom:16px;color:#fff;
  font:500 2.7rem/1 var(--display);letter-spacing:-.025em}
.way h3{font:500 1.75rem/1.1 var(--display);letter-spacing:-.015em;padding:0;margin:18px 0 8px}
.way p{margin:0 0 6px;color:var(--ink2);line-height:1.55}
.way p.where{color:var(--ink);font-weight:500}
[class*="st-key-home_card_"]{height:100%}
[class*="st-key-home_card_"] [data-testid="stPageLink-NavLink"]{background:none;padding:2px 0}
[class*="st-key-home_card_"] [data-testid="stPageLink-NavLink"] p,
[class*="st-key-home_card_"] [data-testid="stPageLink-NavLink"] span{color:var(--ink)!important}
[class*="st-key-home_card_"] [data-testid="stPageLink-NavLink"]:hover p{text-decoration:underline;text-underline-offset:4px}

/* ---------- banner of the other pages: a real photograph, dark enough to read on */
.banner{position:relative;overflow:hidden;border-radius:18px;padding:36px 38px 34px;margin:2px 0 20px;color:#fff;
  background:linear-gradient(90deg,rgba(5,18,30,.86) 0,rgba(5,18,30,.6) 52%,rgba(5,18,30,.06) 100%),
  var(--photo,none) 50% 45%/cover,#13324b}
.banner h1{color:#fff;font:500 2.7rem/1.05 var(--display);letter-spacing:-.022em;margin:0 0 10px;padding:0}
.banner p{margin:0;color:rgba(255,255,255,.92);font-size:1.02rem;line-height:1.5;max-width:640px}

/* ---------- demos: hidden against found */
.st-key-card_demo h3{font:500 2.1rem/1.1 var(--display);letter-spacing:-.02em}
.tbl{overflow-x:auto}
table.checks{border-collapse:collapse;width:100%;font-size:.95rem}
table.checks th,table.checks td{text-align:left;padding:10px 16px 10px 0;border:0;border-bottom:1px solid var(--line);
  vertical-align:top}
table.checks th{font-weight:600;color:var(--ink2)}
table.checks .yes{color:#1c7a45;font-weight:600;white-space:nowrap}
table.checks .no{color:#b23812;font-weight:600;white-space:nowrap}

/* ---------- cards: every keyed container whose key starts with card_ or step_ */
[class*="st-key-card_"],[class*="st-key-step_"],[class*="st-key-panel_"]{background:var(--card);border-color:var(--line)!important;
  border-radius:16px!important;box-shadow:var(--shadow)}
[class*="st-key-step_"]{padding:6px 8px 8px}
[class*="st-key-card_"] img,[class*="st-key-panel_"] img{border-radius:10px}

/* ---------- step headers */
.step{display:flex;align-items:center;gap:12px;font-family:"Plus Jakarta Sans",Inter,sans-serif;font-size:1.16rem;
  font-weight:700;margin:4px 0 4px;color:var(--ink)}
.step .n{background:var(--accent);color:#fff;border-radius:10px;min-width:30px;height:30px;display:inline-flex;
  align-items:center;justify-content:center;font-size:.92rem;font-weight:700}
.hint{color:var(--muted);font-size:.93rem;margin:0 0 12px 42px}

/* ---------- section titles */
.section{display:flex;align-items:baseline;gap:12px;margin:30px 0 12px}
.section h2{font:500 2.1rem/1.1 var(--display);letter-spacing:-.02em;margin:0;padding:0}
.section .sub{color:var(--muted);font-size:.95rem}

/* ---------- how-it-works tiles */
.how{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:6px 0 4px}
@media(max-width:800px){.how{grid-template-columns:1fr}}
.how .tile{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 18px 16px;box-shadow:var(--shadow)}
.how .num{display:inline-flex;width:30px;height:30px;border-radius:9px;align-items:center;justify-content:center;
  background:var(--accent-soft);color:var(--accent);font-weight:700;margin-bottom:8px}
.how h4{margin:0 0 4px;padding:0;font-size:1.05rem}
.how p{margin:0;color:var(--ink2);font-size:.93rem;line-height:1.5}

/* ---------- chips */
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 2px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:5px 12px;font-size:.86rem;
  color:var(--ink2)}
.chip b{color:var(--ink);font-weight:600}
.badge{display:inline-block;background:#fff4d6;color:#7a5200;border:1px solid #f0d58a;border-radius:999px;
  padding:2px 10px;font-size:.8rem;font-weight:600;vertical-align:middle}

/* ---------- widgets */
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;
  box-shadow:var(--shadow)}
[data-testid="stMetricLabel"]{color:var(--muted)}
[data-testid="stMetricValue"]{font-family:"Plus Jakarta Sans",Inter,sans-serif;font-weight:700;font-size:1.85rem;color:var(--accent-ink)}
[data-testid="stBaseButton-primary"]{background:var(--accent);border-color:var(--accent);font-weight:600;
  box-shadow:0 1px 2px rgba(16,24,40,.12)}
[data-testid="stBaseButton-primary"]:hover{background:var(--accent-deep);border-color:var(--accent-deep)}
[data-testid="stPageLink-NavLink"]{background:var(--accent);border-radius:10px;padding:6px 14px;width:fit-content}
[data-testid="stPageLink-NavLink"] p,[data-testid="stPageLink-NavLink"] span{color:#fff!important;font-weight:600}
[data-testid="stPageLink-NavLink"]:hover{background:var(--accent-deep)}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
[data-testid="stTab"]{padding:8px 14px;border-radius:10px 10px 0 0}
[data-testid="stTabPanel"]{background:var(--card);border:1px solid var(--line);border-top:0;
  border-radius:0 0 16px 16px;padding:18px 22px 20px;box-shadow:var(--shadow)}
[data-testid="stTab"][aria-selected="true"] p{color:var(--accent);font-weight:700}
[data-testid="stExpander"] details{background:var(--card);border-color:var(--line);border-radius:12px}
[data-testid="stExpander"] summary p{font-weight:600}
.st-key-in_short{background:var(--accent-soft)!important;border:1px solid transparent!important;
  border-left:5px solid var(--accent)!important;border-radius:14px!important}
.st-key-in_short h4{margin-top:0}

.st-key-downloads [data-testid="stDownloadButton"] button{width:100%;justify-content:flex-start}

/* ---------- phones */
@media(max-width:640px){
  .banner{padding:24px 22px}
  .banner h1{font-size:2rem}
  .section{flex-wrap:wrap;gap:2px 12px}
  .hint{margin-left:0}
  [data-testid="stMainBlockContainer"]{padding-top:3.6rem}
}

@media(max-width:1000px){
  .st-key-home_hero{min-height:0;padding:34px 22px 0;background-image:url(app/static/img/home_cloud.webp)}
  .st-key-home_hero::before{display:none}
  .st-key-home_hero h1{font-size:min(3.6rem,11.6vw);max-width:none}
  .st-key-home_hero .lead{max-width:34em}
  .st-key-home_buttons{margin-top:38px}
  .st-key-home_hero .by,.st-key-home_hero .fact{position:static}
  .st-key-home_hero .by{margin-top:14px}
  .st-key-home_hero .fact{margin:30px -22px 0;padding:150px 22px 22px;
    background:linear-gradient(rgba(5,18,30,0) 25%,rgba(5,18,30,.82)),url(app/static/img/home_flood.webp) 50% 50%/cover}
  .st-key-home_hero .fact strong{font-size:3.4rem}
}

/* ---------- footer */
.app-footer{display:grid;grid-template-columns:1.3fr 1.6fr 1fr;gap:28px;border-top:1px solid var(--line);
  margin-top:48px;padding:22px 2px 6px;color:var(--muted);font-size:.84rem;line-height:1.55}
@media(max-width:900px){.app-footer{grid-template-columns:1fr}}
.app-footer h5{font-family:"Plus Jakarta Sans",Inter,sans-serif;font-size:.8rem;letter-spacing:.08em;
  text-transform:uppercase;color:var(--ink2);margin:0 0 8px;padding:0}
.app-footer a{color:var(--accent);text-decoration:none}
.app-footer a:hover{text-decoration:underline}
.app-footer .brand{font-family:"Plus Jakarta Sans",Inter,sans-serif;font-weight:800;color:var(--ink);font-size:1rem}
.app-footer ul{list-style:none;padding:0;margin:0}
.app-footer li{margin:0 0 4px}
</style>
"""


def accent_css(module: str) -> str:
    """Page colours for one module (the CSS variables above), injected by that page only."""
    a = ACCENTS.get(module, ACCENTS["neutral"])
    return (f"<style>:root{{--accent:{a['accent']};--accent-deep:{a['deep']};--accent-soft:{a['soft']};"
            f"--accent-ink:{a['ink']}}}</style>")


PHOTOS = {"motion": "plate_ground_motion", "forest": "plate_forests", "disaster": "plate_floods"}


def opening(title: str, lead: str, author: str) -> str:
    """Home's opening text, over the cloud."""
    e = html.escape
    return (f'<div class="opening"><h1>{e(title)}</h1><p class="lead">{e(lead)}</p>'
            f'<p class="by">Created by <b>{e(author)}</b></p></div>')


def fact(number: str, what: str, note: str) -> str:
    """... and one real number, over the flood."""
    e = html.escape
    return f'<div class="fact"><strong>{e(number)}</strong><b>{e(what)}</b><p>{e(note)}</p></div>'


def card(photo: str, number: str, title: str, where: str, text: str) -> str:
    e = html.escape
    return (f'<div class="way"><div class="shot" style="background-image:url({e(photo)})"><strong>{e(number)}</strong></div>'
            f'<h3>{e(title)}</h3><p class="where">{e(where)}</p><p>{e(text)}</p></div>')


def banner(module: str, title: str, text: str) -> str:
    e = html.escape
    photo = f' style="--photo:url(app/static/img/{PHOTOS[module]}.webp)"' if module in PHOTOS else ""
    return f'<div class="banner"{photo}><h1>{e(title)}</h1><p>{e(text)}</p></div>'


def chips(items: list[tuple[str, str]]) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip"><b>{html.escape(a)}</b> {html.escape(b)}</span>'
                                           for a, b in items) + "</div>"


def section(title: str, sub: str = "") -> str:
    s = f'<span class="sub">{html.escape(sub)}</span>' if sub else ""
    return f'<div class="section"><h2>{html.escape(title)}</h2>{s}</div>'


def how(tiles: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div class="tile"><div class="num">{i + 1}</div><h4>{html.escape(t)}</h4>'
                    f"<p>{html.escape(d)}</p></div>" for i, (t, d) in enumerate(tiles))
    return f'<div class="how">{cells}</div>'
