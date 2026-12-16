"""Kómek - Student Final Grade Forecast (Intro to ML, Team 18, KBTU).

Loads the saved SVR pipeline from model.joblib (no training in the app)
and predicts the final Portuguese grade G3 (0-20) from 30 simple answers.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import prepare
from texts import O, Q, T

st.set_page_config(page_title="Kómek · Grade Forecast", page_icon="🦉", layout="wide",
                   initial_sidebar_state="expanded")
HERE = Path(__file__).parent


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    saved = joblib.load(HERE / "model.joblib")
    return saved["model"], saved["columns"]


MODEL, COLUMNS = load_model()


def predict(raw: dict) -> float:
    X = prepare(pd.DataFrame([raw]), columns=COLUMNS)
    return float(min(20, max(0, MODEL.predict(X)[0])))


# ---------------------------------------------------------------- state
# Default answers = the most common answer in the data
DEFAULTS = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
    "Medu": 2, "Fedu": 2, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
    "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "no", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
    "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 5, "absences": 0,
}
PRESETS = {
    # strong ~14.4, average ~13.6, at-risk ~8.3 with the saved SVR
    "ex_strong": {**DEFAULTS, "studytime": 3, "Medu": 4, "Fedu": 4, "famrel": 5, "goout": 2},
    "ex_avg": dict(DEFAULTS),
    "ex_risk": {**DEFAULTS, "failures": 2, "higher": "no", "studytime": 1, "school": "MS", "absences": 8},
}
LANGS = ["EN", "RU", "KZ"]

ss = st.session_state
ss.setdefault("lang", "EN")
ss.setdefault("theme", "light")          # light by default
ss.setdefault("lang_w", ss.lang)
ss.setdefault("theme_w", ss.theme)
for k, v in DEFAULTS.items():
    ss.setdefault("in_" + k, v)          # the answers (same for every language)

L = ss.lang
t, q, o = T[L], Q[L], O[L]
DARK = ss.theme == "dark"


ss.setdefault("ver", 0)


def wk(k):
    """Widget key. It has the language (labels are redrawn) and a version (examples rebuild the form)."""
    return f"w_{k}_{L}_{ss.ver}"


for k in DEFAULTS:                       # fill the widgets of this language from the answers
    if wk(k) not in ss:
        ss[wk(k)] = ss["in_" + k]


def clear_widgets():
    for key in [x for x in ss.keys() if str(x).startswith("w_")]:
        del ss[key]
    ss.ver += 1


def on_lang():
    if ss.lang_w is None:                # clicked the selected one again
        ss.lang_w = ss.lang
        return
    for k in DEFAULTS:                   # keep what the user already chose
        if wk(k) in ss and ss[wk(k)] is not None:
            ss["in_" + k] = ss[wk(k)]
    ss.lang = ss.lang_w
    clear_widgets()


def on_theme():
    if ss.theme_w is None:
        ss.theme_w = ss.theme
    else:
        ss.theme = ss.theme_w


def apply_preset(name):
    for k, v in PRESETS[name].items():
        ss["in_" + k] = v
    clear_widgets()
    ss.pop("result", None)


def answers() -> dict:
    raw = {k: ss.get(wk(k)) for k in DEFAULTS}
    return {k: (ss["in_" + k] if v is None else v) for k, v in raw.items()}


# ---------------------------------------------------------------- style
LIGHT_VARS = """--bg:#F3F7F5;--surface:#FFFFFF;--surface2:#EAF2EE;--text:#080F18;--muted:#4A5D57;
--border:#D5E2DC;--accent:#155E4B;--accent-soft:#DFF0E8;--owl:#102A24;--owl2:#1E4A3F;--belly:#D7EFE5;
--gold:#E8A93A;--good:#15803D;--good-soft:#E3F5EA;--mid:#B45309;--mid-soft:#FDF0DC;--bad:#C62828;
--bad-soft:#FDE6E6;--shadow:0 10px 30px rgba(8,15,24,.08);--on-accent:#FFFFFF;--pill:#FFFFFF;"""
DARK_VARS = """--bg:#0C0C0E;--surface:#151517;--surface2:#1E1E22;--text:#EDEDEF;--muted:#A0A0A8;
--border:#2A2A30;--accent:#3DDC97;--accent-soft:#1D2622;--owl:#2E6E5C;--owl2:#3B8A73;--belly:#DDEFE7;
--gold:#F5C25A;--good:#5EEA9B;--good-soft:#16261F;--mid:#FBBF24;--mid-soft:#2A2315;--bad:#FF8A8A;
--bad-soft:#2C1A1A;--shadow:0 10px 30px rgba(0,0,0,.5);--on-accent:#04201A;--pill:#2C2C32;"""


def html(s: str):
    """Render HTML. Lines are stripped so Markdown does not turn them into code blocks."""
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


CSS = (HERE / "style.css").read_text(encoding="utf-8")
html(f"<style>:root{{{DARK_VARS if DARK else LIGHT_VARS}}}{CSS}</style>")


# ---------------------------------------------------------------- small line icons
def icon(name, size=20):
    paths = {
        "line": '<path d="M3 20h18"/><path d="M4 16l5-5 4 3 7-8"/>',
        "knn": '<circle cx="12" cy="12" r="2.5"/><circle cx="5" cy="7" r="1.8"/><circle cx="19" cy="6" r="1.8"/>'
               '<circle cx="6" cy="18" r="1.8"/><circle cx="18" cy="18" r="1.8"/><path d="M12 12L5 7M12 12l7-6M12 12l-6 6M12 12l6 6" opacity=".5"/>',
        "tree": '<circle cx="12" cy="4.5" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="18" r="2"/>'
                '<path d="M12 6.5v4M12 10.5L6 16M12 10.5L18 16"/>',
        "svr": '<path d="M3 17c4 0 4-10 9-10s5 10 9 10"/><path d="M3 13c4 0 4-10 9-10s5 10 9 10" opacity=".35" stroke-dasharray="2 3"/>',
        "bulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/>',
        "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17.5v.5"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>')


# ---------------------------------------------------------------- owl mascot
def owl(mood="idle", size=170):
    """Original owl mascot drawn in SVG. mood: idle, good, mid, bad."""
    if mood == "good":
        eyes = ('<path d="M66 108 q12 -14 24 0" stroke="#0E1630" stroke-width="5" fill="none" stroke-linecap="round"/>'
                '<path d="M110 108 q12 -14 24 0" stroke="#0E1630" stroke-width="5" fill="none" stroke-linecap="round"/>'
                '<circle cx="62" cy="126" r="7" fill="#FF9DB0" opacity=".7"/><circle cx="138" cy="126" r="7" fill="#FF9DB0" opacity=".7"/>'
                '<path d="M160 60 l4 -10 l4 10 l10 4 l-10 4 l-4 10 l-4 -10 l-10 -4z" fill="var(--gold)"/>')
    elif mood == "bad":
        eyes = ('<circle cx="78" cy="108" r="21" fill="#fff"/><circle cx="122" cy="108" r="21" fill="#fff"/>'
                '<circle cx="78" cy="114" r="7" fill="#0E1630"/><circle cx="122" cy="114" r="7" fill="#0E1630"/>'
                '<path d="M60 84 l30 8 M140 84 l-30 8" stroke="#0E1630" stroke-width="5" stroke-linecap="round"/>'
                '<path d="M150 92 q6 10 0 16 q-6 -6 0 -16z" fill="#7CC4FF"/>')
    elif mood == "mid":
        eyes = ('<circle cx="78" cy="108" r="21" fill="#fff"/><circle cx="122" cy="108" r="21" fill="#fff"/>'
                '<circle cx="82" cy="108" r="9" fill="#0E1630"/><circle cx="126" cy="108" r="9" fill="#0E1630"/>'
                '<path d="M60 86 l32 0 M108 82 l32 4" stroke="#0E1630" stroke-width="5" stroke-linecap="round"/>')
    else:
        eyes = ('<circle cx="78" cy="108" r="21" fill="#fff"/><circle cx="122" cy="108" r="21" fill="#fff"/>'
                '<circle cx="81" cy="106" r="9" fill="#0E1630"/><circle cx="125" cy="106" r="9" fill="#0E1630"/>'
                '<circle cx="84" cy="102" r="3" fill="#fff"/><circle cx="128" cy="102" r="3" fill="#fff"/>')
    return f"""<svg class="owl" width="{size}" height="{size * 1.1:.0f}" viewBox="0 0 200 220" xmlns="http://www.w3.org/2000/svg">
<ellipse cx="100" cy="212" rx="58" ry="7" fill="#000" opacity=".12"/>
<path d="M52 70 L60 44 L78 62 Z M148 70 L140 44 L122 62 Z" fill="var(--owl)"/>
<ellipse cx="100" cy="135" rx="64" ry="72" fill="var(--owl)"/>
<path d="M38 128 q-12 40 22 64 q-4 -36 -22 -64z M162 128 q12 40 -22 64 q4 -36 22 -64z" fill="var(--owl2)"/>
<ellipse cx="100" cy="158" rx="40" ry="44" fill="var(--belly)"/>
<path d="M82 146 q6 6 12 0 M106 146 q6 6 12 0 M88 164 q6 6 12 0 M100 164 q6 6 12 0 M94 182 q6 6 12 0" stroke="var(--owl2)" stroke-width="3" fill="none" stroke-linecap="round"/>
<ellipse cx="78" cy="108" rx="28" ry="27" fill="var(--owl2)"/><ellipse cx="122" cy="108" rx="28" ry="27" fill="var(--owl2)"/>
{eyes}
<path d="M92 124 L108 124 L100 138 Z" fill="#F59E0B"/>
<path d="M78 204 l-6 8 M84 205 l0 9 M116 205 l0 9 M122 204 l6 8" stroke="#F59E0B" stroke-width="5" stroke-linecap="round"/>
<path d="M50 52 L100 32 L150 52 L100 72 Z" fill="#0E1630"/>
<rect x="76" y="54" width="48" height="16" rx="4" fill="#0E1630"/>
<path d="M150 52 L152 82" stroke="var(--gold)" stroke-width="3"/><circle cx="152" cy="86" r="5" fill="var(--gold)"/>
</svg>"""


# ---------------------------------------------------------------- app shell: sidebar + one screen at a time
PAGES = ["forecast", "models", "data", "how"]
PAGE_ICON = {"forecast": ":material/school:", "models": ":material/leaderboard:",
             "data": ":material/database:", "how": ":material/info:"}
ss.setdefault("page", "forecast")
ss.setdefault("lang_m", ss.lang)
ss.setdefault("theme_m", ss.theme)


def go(p):
    ss.page = p


def on_lang_m():
    if ss.lang_m is None:
        ss.lang_m = ss.lang
        return
    ss.lang_w = ss.lang_m
    on_lang()


def on_theme_m():
    if ss.theme_m is None:
        ss.theme_m = ss.theme
        return
    ss.theme_w = ss.theme_m
    on_theme()


# keep the phone switches in step with the sidebar ones
if ss.lang_m != ss.lang:
    ss.lang_m = ss.lang
if ss.theme_m != ss.theme:
    ss.theme_m = ss.theme

# highlight the open screen in both menus
html(f"""<style>[data-testid="stSidebar"] .st-key-nav_{ss.page} .stButton button, [data-testid="stSidebar"] .st-key-nav_{ss.page} button, .st-key-mnav .st-key-mnav_{ss.page} button {{ background: var(--accent-soft) !important; border-color: transparent !important; }}
[data-testid="stSidebar"] .st-key-nav_{ss.page} button p, [data-testid="stSidebar"] .st-key-nav_{ss.page} button span, .st-key-mnav .st-key-mnav_{ss.page} button p, .st-key-mnav .st-key-mnav_{ss.page} button span {{ color: var(--accent) !important; font-weight: 700 !important; }}</style>""")

with st.sidebar:
    html(f"""<div class="sb-brand">{owl('idle', 40)}<div><b>Kómek</b><small>grade forecast</small></div></div>
<div class="sb-badge">{t['badge']}</div>""")
    for p in PAGES:
        st.button(t["nav_" + p], key=f"nav_{p}", on_click=go, args=(p,), icon=PAGE_ICON[p], width="stretch")
    html('<div class="sb-gap"></div>')
    st.segmented_control("Language", LANGS, key="lang_w", on_change=on_lang, label_visibility="collapsed")
    st.segmented_control("Theme", ["light", "dark"], key="theme_w", on_change=on_theme, label_visibility="collapsed",
                         format_func=lambda v: ":material/light_mode:" if v == "light" else ":material/dark_mode:")
    html(f"""<div class="sb-team"><span>{t['foot_team']}</span><b>Ayan Zeinetula</b><b>Huseinjon Norzoda</b><b>Nizhat Yussupzhanov</b>
<small>Intro to ML · KBTU 2026</small></div>""")

# phone: small top bar (the sidebar is hidden on phones)
with st.container(key="mtop"):
    m0, m1, m2 = st.columns([2, 2.2, 1.2], vertical_alignment="center")
    m0.markdown(f'<div class="sb-brand small">{owl("idle", 28)}<b>Kómek</b></div>', unsafe_allow_html=True)
    m1.segmented_control("Language ", LANGS, key="lang_m", on_change=on_lang_m, label_visibility="collapsed")
    m2.segmented_control("Theme ", ["light", "dark"], key="theme_m", on_change=on_theme_m, label_visibility="collapsed",
                         format_func=lambda v: ":material/light_mode:" if v == "light" else ":material/dark_mode:")

# phone: bottom tab bar
with st.container(key="mnav"):
    cols = st.columns(4)
    for c, p in zip(cols, PAGES):
        c.button(t["nav_" + p], key=f"mnav_{p}", on_click=go, args=(p,), icon=PAGE_ICON[p], width="stretch")

SUBS = {"forecast": t["hero_sub"], "models": t["m_sub"], "data": t["d_title_2"], "how": t["about_sub"]}
TITLES = {"forecast": f"{t['hero_1']} <em>{t['hero_2']}</em>", "models": f"{t['m_title']} <em>{t['m_title_2']}</em>",
          "data": t["nav_data"], "how": t["nav_how"]}
html(f"""<div class="phead"><div class="crumb">Kómek <i>/</i> {t['nav_' + ss.page]}</div>
<div class="phrow"><div><h1>{TITLES[ss.page]}</h1><p>{SUBS[ss.page]}</p></div>
<div class="kpis"><div class="kpi"><b>634</b><span>{t['chip_students']}</span></div>
<div class="kpi"><b>SVR</b><span>{t['chip_model']}</span></div>
<div class="kpi"><b>±1.9</b><span>{t['chip_error']}</span></div></div></div></div>""")


def gauge(g=None, color="--border"):
    """Half-circle dial 0–20 with coloured zones and an animated needle."""
    import math
    cx, cy, r = 130, 130, 104

    def pt(v, rad):
        a = math.pi * (1 - v / 20)
        return cx + rad * math.cos(a), cy - rad * math.sin(a)

    def arc(v0, v1, var):
        x0, y0 = pt(v0, r); x1, y1 = pt(v1, r)
        return (f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" stroke="var({var})" '
                f'stroke-width="20" fill="none"/>')
    ticks = "".join(f'<text x="{pt(v, r + 22)[0]:.0f}" y="{pt(v, r + 22)[1] + 4:.0f}" text-anchor="middle">{v}</text>'
                    for v in (0, 5, 10, 15, 20))
    needle = ""
    if g is not None:
        deg = (g - 10) / 20 * 180
        needle = (f'<g class="needle" style="transform:rotate({deg:.1f}deg)">'
                  f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - r + 18}" stroke="var({color})" stroke-width="5" stroke-linecap="round"/></g>'
                  f'<circle cx="{cx}" cy="{cy}" r="9" fill="var({color})"/>')
    return (f'<svg class="gauge" viewBox="0 0 260 150" xmlns="http://www.w3.org/2000/svg">'
            f'{arc(0, 9.9, "--bad-soft")}{arc(10.1, 11.9, "--mid-soft")}{arc(12.1, 20, "--good-soft")}{ticks}{needle}</svg>')


# ================================================================ screen: forecast
if ss.page == "forecast":
    left, right = st.columns([1.75, 1], gap="medium")
    with left:
        yn = lambda v: o["yesno"][v]
        # A form: nothing reloads while you change answers, only when you press Predict.
        with st.form("student"):
            html(f"""<div class="fhead"><b>{t['main_title']}</b><span>{t['main_sub']}</span></div>""")

            def row(n, key, draw):
                """One question as a row: number + question on the left, answer on the right."""
                with st.container(key=f"row_{key}"):
                    st.markdown(f'<div class="qlab"><span class="qn">{n}</span>{q[key]}</div>', unsafe_allow_html=True)
                    draw()

            # pairs row by row, so on a phone the order stays 1, 2, 3, 4, 5, 6
            g1, g2 = st.columns(2, gap="small")
            with g1:
                row(1, "failures", lambda: st.segmented_control(q["failures"], [0, 1, 2, 3], key=wk("failures"),
                                                                format_func=lambda v: o["failures"][v], label_visibility="collapsed"))
            with g2:
                row(2, "higher", lambda: st.segmented_control(q["higher"], ["yes", "no"], key=wk("higher"),
                                                              format_func=yn, label_visibility="collapsed"))
            g1, g2 = st.columns(2, gap="small")
            with g1:
                row(3, "studytime", lambda: st.segmented_control(q["studytime"], [1, 2, 3, 4], key=wk("studytime"),
                                                                 format_func=lambda v: {1: "< 2", 2: "2–5", 3: "5–10", 4: "> 10"}[v],
                                                                 label_visibility="collapsed"))
            with g2:
                row(4, "school", lambda: st.segmented_control(q["school"], ["GP", "MS"], key=wk("school"),
                                                              format_func=lambda v: o["school_short"][v], label_visibility="collapsed"))
            g1, g2 = st.columns(2, gap="small")
            with g1:
                row(5, "absences", lambda: st.number_input(q["absences"], 0, 93, key=wk("absences"), label_visibility="collapsed"))
            with g2:
                row(6, "Medu", lambda: st.selectbox(q["Medu"], [0, 1, 2, 3, 4], key=wk("Medu"),
                                                    format_func=lambda v: o["edu"][v], label_visibility="collapsed"))

            with st.expander(t["more"]):
                st.caption(t["more_hint"])
                jobs = ["teacher", "health", "services", "at_home", "other"]
                c = st.columns(3)          # lists
                c[0].selectbox(q["Fedu"], [0, 1, 2, 3, 4], key=wk("Fedu"), format_func=lambda v: o["edu"][v])
                c[1].selectbox(q["Mjob"], jobs, key=wk("Mjob"), format_func=lambda v: o["job"][v])
                c[2].selectbox(q["Fjob"], jobs, key=wk("Fjob"), format_func=lambda v: o["job"][v])
                c[0].selectbox(q["guardian"], ["mother", "father", "other"], key=wk("guardian"),
                               format_func=lambda v: o["guardian"][v])
                c[1].selectbox(q["traveltime"], [1, 2, 3, 4], key=wk("traveltime"),
                               format_func=lambda v: o["traveltime"][v])
                c[2].selectbox(q["reason"], ["course", "home", "reputation", "other"], key=wk("reason"),
                               format_func=lambda v: o["reason"][v])
                c = st.columns(3)          # scales
                c[0].slider(q["age"], 15, 22, key=wk("age"))
                c[1].select_slider(q["famrel"], [1, 2, 3, 4, 5], key=wk("famrel"))
                c[2].select_slider(q["health"], [1, 2, 3, 4, 5], key=wk("health"))
                c[0].select_slider(q["goout"], [1, 2, 3, 4, 5], key=wk("goout"))
                c[1].select_slider(q["freetime"], [1, 2, 3, 4, 5], key=wk("freetime"))
                c[2].select_slider(q["Dalc"], [1, 2, 3, 4, 5], key=wk("Dalc"))
                c[0].select_slider(q["Walc"], [1, 2, 3, 4, 5], key=wk("Walc"))
                c = st.columns(3)          # yes / no and two-way answers: compact switches
                seg = lambda col, k, opts, fmt: col.segmented_control(q[k], opts, key=wk(k), format_func=fmt)
                seg(c[0], "sex", ["F", "M"], lambda v: o["sex"][v])
                seg(c[1], "address", ["U", "R"], lambda v: o["address"][v])
                seg(c[2], "famsize", ["GT3", "LE3"], lambda v: {"GT3": "> 3", "LE3": "≤ 3"}[v])
                seg(c[0], "Pstatus", ["T", "A"], lambda v: o["pst_short"][v])
                seg(c[1], "schoolsup", ["no", "yes"], yn)
                seg(c[2], "famsup", ["yes", "no"], yn)
                seg(c[0], "paid", ["no", "yes"], yn)
                seg(c[1], "activities", ["no", "yes"], yn)
                seg(c[2], "internet", ["yes", "no"], yn)
                seg(c[0], "nursery", ["yes", "no"], yn)
                seg(c[1], "romantic", ["no", "yes"], yn)
            if st.form_submit_button(t["predict"] + " →", type="primary", width="stretch"):
                raw = answers()
                for k, v in raw.items():
                    ss["in_" + k] = v
                ss.result = {"raw": raw, "grade": predict(raw)}
    with right:
        res = ss.get("result")
        if res is None:
            html(f"""<div class="result r2"><div class="glabel">{t['res_label']}</div>{gauge()}
<div class="gnum"><span style="color:var(--muted)">–</span><em>/ 20</em></div><p class="gempty">{t['res_empty']}</p></div>""")
        else:
            g = res["grade"]
            mood, color, soft, status = (("good", "--good", "--good-soft", t["st_good"]) if g >= 12 else
                                         ("mid", "--mid", "--mid-soft", t["st_mid"]) if g >= 10 else
                                         ("bad", "--bad", "--bad-soft", t["st_bad"]))
            lo, hi = max(0, g - 1.9), min(20, g + 1.9)
            html(f"""<div class="result r2"><div class="glabel">{t['res_label']} · SVR</div>{gauge(g, color)}
<div class="gnum"><span style="color:var({color})">{g:.1f}</span><em>/ 20</em></div>
<div class="gstat"><span class="status" style="background:var({soft});color:var({color})">{status}</span></div>
<div class="range">{t['res_range'].format(a=f'{lo:.1f}', b=f'{hi:.1f}')}</div>
<div class="next" style="border-color:var({color})"><b>{t['next_title']}</b>{t['next_' + mood]}</div></div>""")
            raw = res["raw"]
            tries = []
            if raw["failures"] > 0:
                tries.append(("wi_failures", {"failures": 0}))
            if raw["higher"] == "no":
                tries.append(("wi_higher", {"higher": "yes"}))
            if raw["studytime"] < 4:
                tries.append(("wi_study", {"studytime": raw["studytime"] + 1}))
            if raw["absences"] > 0:
                tries.append(("wi_abs", {"absences": 0}))
            if raw["goout"] >= 4:
                tries.append(("wi_goout", {"goout": 2}))
            gains = sorted(((predict({**raw, **ch}) - g, key) for key, ch in tries), reverse=True)
            gains = [(d, k) for d, k in gains if d >= 0.1][:3]
            rows = "".join(f'<div class="row"><span>{t[k]}</span><b>+{d:.1f}</b></div>' for d, k in gains)
            html(f"""<div class="wi"><h4>{icon('bulb', 18)}{t['whatif']}</h4>{rows or '<span style="color:var(--muted)">' + t['whatif_none'] + '</span>'}
<small>{t['wi_note']}</small></div>""")

# ================================================================ screen: models
elif ss.page == "models":
    # ---------------------------------------------------------------- models: a ranked table
    MODELS = [  # name, icon, text key, RMSE, MAE, R2 test, CV mean, CV std (from 18_Week4_FinalNotebook)
        ("SVR (rbf, C = 1)", "svr", "m_svr", 2.389, 1.911, 0.304, 0.302, 0.062),
        ("Linear Regression", "line", "m_lr", 2.447, 1.959, 0.269, 0.287, 0.053),
        ("KNN (k = 11)", "knn", "m_knn", 2.450, 1.972, 0.268, 0.244, 0.055),
        ("Decision Tree (depth 3)", "tree", "m_tree", 2.573, 2.093, 0.192, 0.259, 0.028),
    ]
    rows = ""
    for i, (name, ic, key, rmse, mae, r2, cv, sd) in enumerate(MODELS, 1):
        best = i == 1
        rows += f"""<div class="lb-row {'best' if best else ''}"><div class="lb-rank">{i}</div>
    <div class="lb-name"><div class="ico">{icon(ic, 20)}</div><div><b>{name}</b>{f'<span class="tag">{t["m_best"]}</span>' if best else ''}<small>{t[key]}</small></div></div>
    <div class="lb-r2"><div class="bar"><i style="width:{r2 / 0.35 * 100:.0f}%"></i></div><b>{r2:.3f}</b></div>
    <div class="lb-num" data-l="CV R²">{cv:.3f}<small> ± {sd:.3f}</small></div><div class="lb-num" data-l="RMSE">{rmse:.3f}</div><div class="lb-num" data-l="MAE">{mae:.3f}</div></div>"""
    rows += f"""<div class="lb-row base"><div class="lb-rank">–</div><div class="lb-name"><div><b>{t['m_baseline']}</b></div></div>
    <div class="lb-r2"><div class="bar"><i style="width:0%"></i></div><b>≈ 0</b></div><div class="lb-num" data-l="CV R²">–</div><div class="lb-num" data-l="RMSE">2.860</div><div class="lb-num" data-l="MAE">–</div></div>"""
    html(f"""<div>
    <div class="lb"><div class="lb-head"><div></div><div>{t['m_col_model']}</div><div>{t['m_col_r2']}</div><div>{t['m_cv']}</div><div>RMSE ↓</div><div>MAE ↓</div></div>{rows}</div>
    <div class="why">{icon('svr', 18)}<span>{t['m_why']}</span></div></div>""")
    gl = "".join(f'<div class="gl"><b>{n}</b><span>{t[k]}</span></div>'
                 for n, k in (("RMSE", "gl_rmse"), ("MAE", "gl_mae"), ("R²", "gl_r2"), ("CV R²", "gl_cv")))
    html(f'<div class="gl-title">{t["gl_title"]}</div><div class="glgrid">{gl}</div>')

# ================================================================ screen: data
elif ss.page == "data":
    # ---------------------------------------------------------------- data: fact sheet + chart + what the data says
    HIST = {1: 1, 5: 1, 6: 3, 7: 10, 8: 35, 9: 35, 10: 97, 11: 104, 12: 72, 13: 82, 14: 63,
            15: 49, 16: 36, 17: 29, 18: 15, 19: 2}  # final grades after cleaning
    bars = "".join(f'<div class="{"low" if g < 10 else ""}" style="height:{HIST.get(g, 0) / 104 * 100:.0f}%" '
                   f'title="{g}: {HIST.get(g, 0)}"></div>' for g in range(1, 21))
    facts = "".join(f'<div class="fact"><span>{t[k]}</span><b>{v}</b></div>' for k, v in [
        ("f_source", "UCI Student Performance"), ("f_file", "student-por.csv"), ("f_students", t["f_students_v"]),
        ("f_inputs", t["f_inputs_v"]), ("f_target", t["f_target_v"]), ("f_split", t["f_split_v"]),
        ("f_notused", t["f_notused_v"])])
    says = ""
    for k1, v1, k2, v2 in [("g_fail0", 12.6, "g_fail1", 9.4), ("g_high1", 12.5, "g_high0", 9.5),
                           ("g_study4", 13.2, "g_study1", 11.3)]:
        says += f"""<div class="say"><div class="pair"><span>{t[k1]}</span><b class="hi">{v1}</b></div>
    <div class="pair"><span>{t[k2]}</span><b>{v2}</b></div><div class="delta">−{v1 - v2:.1f}</div></div>"""
    html(f"""<div><div class="dgrid"><div class="panel facts">{facts}</div>
    <div class="panel"><h4>{t['d_hist']}</h4><div class="histwrap"><div class="hist">{bars}</div>
    <div class="vline pass" style="left:{9 / 20 * 100:.1f}%"><span>{t['pass_line']}</span></div>
    <div class="vline mean" style="left:{(12.2 - 0.5) / 20 * 100:.1f}%"><span>{t['d_mean_lbl']}</span></div></div>
    <div class="hx2">{"".join(f'<span>{g if g in (1, 5, 10, 15, 20) else ""}</span>' for g in range(1, 21))}</div></div></div>
    <div class="panel says"><h4>{t['d_says']}</h4><div class="saygrid">{says}</div></div></div>""")

# ================================================================ screen: how it works
else:
    steps = "".join(f'<div class="tl"><div class="tl-dot">{i}</div><div><b>{t[f"h{i}"]}</b><span>{t[f"h{i}d"]}</span></div></div>'
                    for i in range(1, 6))
    html(f"""<div class="howgrid"><div class="panel timeline">{steps}</div>
<div class="howside"><div class="good">{icon('bulb', 20)}<div><b>{t['good_title']}.</b> {t['good_text']}</div></div>
<div class="lim">{icon('alert', 20)}<div><b>{t['lim_title']}.</b> {t['lim']}</div></div>
<div class="panel teamcard"><div class="fh">{t['foot_team']}</div><b>Ayan Zeinetula</b><span>EDA</span>
<b>Huseinjon Norzoda</b><span>Modelling</span><b>Nizhat Yussupzhanov</b><span>Report & presentation</span></div></div></div>""")
