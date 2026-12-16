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
                   initial_sidebar_state="collapsed")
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


# ---------------------------------------------------------------- top bar
with st.container(key="topbar"):
    c0, c1, c2, c3 = st.columns([2.2, 5, 1.7, 1.1], vertical_alignment="center", gap="small")
    with c0:
        html(f"""<div class="brand" id="top">{owl('idle', 30)}<b>Kómek</b></div>""")
    with c1:
        html(f"""<div class="links"><a href="#forecast" target="_self">{t['nav_forecast']}</a>
<a href="#models" target="_self">{t['nav_models']}</a><a href="#data" target="_self">{t['nav_data']}</a>
<a href="#how" target="_self">{t['nav_how']}</a></div>""")
    with c2:
        st.segmented_control("Language", LANGS, key="lang_w", on_change=on_lang, label_visibility="collapsed")
    with c3:
        st.segmented_control("Theme", ["light", "dark"], key="theme_w", on_change=on_theme,
                             label_visibility="collapsed",
                             format_func=lambda v: ":material/light_mode:" if v == "light" else ":material/dark_mode:")

# ---------------------------------------------------------------- hero (two columns: text + real preview)
html(f"""<div class="hero2"><div class="htext"><span class="badge"><i></i><b>{t['badge']}</b></span>
<h1>{t['hero_1']} <em>{t['hero_2']}</em></h1>
<p class="sub">{t['hero_sub']}</p>
<div class="btns"><a class="btn1" href="#forecast" target="_self">{t['btn_forecast']} →</a><a class="btn2" href="#models" target="_self">{t['btn_models']}</a></div>
<div class="chips"><div class="chip"><b>634</b><span>{t['chip_students']}</span></div>
<div class="chip"><b>SVR</b><span>{t['chip_model']}</span></div>
<div class="chip"><b>±1.9</b><span>{t['chip_error']}</span></div></div></div>
<div class="win hcard"><div class="wbar"><i></i><i></i><i></i><b>Kómek</b><span>{t['recent']}</span><code>SVR, C = 1</code></div>
<div class="wmain"><div class="wbubble">{t['owl_good']}</div>{owl('good', 150)}
<div class="wnum"><span>14.4</span><em>/ 20</em><small>{t['res_label']}</small></div></div>
<div class="side"><div class="rec on"><i style="background:var(--good)"></i><span>{t['ex_strong']}</span><b style="color:var(--good)">14.4</b></div>
<div class="rec"><i style="background:var(--mid)"></i><span>{t['ex_avg']}</span><b>13.6</b></div>
<div class="rec"><i style="background:var(--bad)"></i><span>{t['ex_risk']}</span><b style="color:var(--bad)">8.3</b></div></div></div></div>""")

# ---------------------------------------------------------------- forecast
html(f"""<div class="sec" id="forecast"><div class="h2">{t['f_title']} <span>{t['f_title_2']}</span></div></div>""")

left, right = st.columns([1.15, 1], gap="large")
with left:
    st.caption(t["examples"])
    with st.container(key="presets"):
        b1, b2, b3, b4 = st.columns(4)
    b1.button(t["ex_strong"], on_click=apply_preset, args=("ex_strong",), width="stretch")
    b2.button(t["ex_avg"], on_click=apply_preset, args=("ex_avg",), width="stretch")
    b3.button(t["ex_risk"], on_click=apply_preset, args=("ex_risk",), width="stretch")
    b4.button(t["ex_reset"], on_click=apply_preset, args=("ex_avg",), width="stretch")

    yn = lambda v: o["yesno"][v]
    # A form: nothing reloads while you change answers, only when you press Predict.
    with st.form("student"):
        tab1, tab2, tab3 = st.tabs([t["tab_study"], t["tab_family"], t["tab_life"]])
        with tab1:
            st.segmented_control(q["failures"], [0, 1, 2, 3], key=wk("failures"),
                                 format_func=lambda v: o["failures"][v])
            st.segmented_control(q["studytime"], [1, 2, 3, 4], key=wk("studytime"),
                                 format_func=lambda v: o["studytime"][v])
            a, b = st.columns(2)
            a.radio(q["higher"], ["yes", "no"], key=wk("higher"), format_func=yn, horizontal=True)
            b.number_input(q["absences"], 0, 93, key=wk("absences"))
            a.radio(q["schoolsup"], ["no", "yes"], key=wk("schoolsup"), format_func=yn, horizontal=True)
            b.radio(q["paid"], ["no", "yes"], key=wk("paid"), format_func=yn, horizontal=True)
            a.selectbox(q["school"], ["GP", "MS"], key=wk("school"), format_func=lambda v: o["school"][v])
            b.radio(q["activities"], ["no", "yes"], key=wk("activities"), format_func=yn, horizontal=True)
        with tab2:
            a, b = st.columns(2)
            a.selectbox(q["Medu"], [0, 1, 2, 3, 4], key=wk("Medu"), format_func=lambda v: o["edu"][v])
            b.selectbox(q["Fedu"], [0, 1, 2, 3, 4], key=wk("Fedu"), format_func=lambda v: o["edu"][v])
            jobs = ["teacher", "health", "services", "at_home", "other"]
            a.selectbox(q["Mjob"], jobs, key=wk("Mjob"), format_func=lambda v: o["job"][v])
            b.selectbox(q["Fjob"], jobs, key=wk("Fjob"), format_func=lambda v: o["job"][v])
            a.radio(q["famsize"], ["GT3", "LE3"], key=wk("famsize"), format_func=lambda v: o["famsize"][v], horizontal=True)
            b.radio(q["Pstatus"], ["T", "A"], key=wk("Pstatus"), format_func=lambda v: o["Pstatus"][v], horizontal=True)
            a.radio(q["address"], ["U", "R"], key=wk("address"), format_func=lambda v: o["address"][v], horizontal=True)
            b.selectbox(q["guardian"], ["mother", "father", "other"], key=wk("guardian"),
                        format_func=lambda v: o["guardian"][v])
            a.radio(q["famsup"], ["yes", "no"], key=wk("famsup"), format_func=yn, horizontal=True)
            b.radio(q["internet"], ["yes", "no"], key=wk("internet"), format_func=yn, horizontal=True)
            a.radio(q["nursery"], ["yes", "no"], key=wk("nursery"), format_func=yn, horizontal=True)
            b.select_slider(q["famrel"], [1, 2, 3, 4, 5], key=wk("famrel"))
        with tab3:
            a, b = st.columns(2)
            a.slider(q["age"], 15, 22, key=wk("age"))
            b.radio(q["sex"], ["F", "M"], key=wk("sex"), format_func=lambda v: o["sex"][v], horizontal=True)
            a.select_slider(q["goout"], [1, 2, 3, 4, 5], key=wk("goout"))
            b.select_slider(q["freetime"], [1, 2, 3, 4, 5], key=wk("freetime"))
            a.select_slider(q["Dalc"], [1, 2, 3, 4, 5], key=wk("Dalc"))
            b.select_slider(q["Walc"], [1, 2, 3, 4, 5], key=wk("Walc"))
            a.select_slider(q["health"], [1, 2, 3, 4, 5], key=wk("health"))
            b.radio(q["romantic"], ["no", "yes"], key=wk("romantic"), format_func=yn, horizontal=True)
            a.selectbox(q["traveltime"], [1, 2, 3, 4], key=wk("traveltime"),
                        format_func=lambda v: o["traveltime"][v])
            b.selectbox(q["reason"], ["course", "home", "reputation", "other"], key=wk("reason"),
                        format_func=lambda v: o["reason"][v])
        if st.form_submit_button(t["predict"] + " →", type="primary", width="stretch"):
            raw = answers()
            for k, v in raw.items():
                ss["in_" + k] = v
            ss.result = {"raw": raw, "grade": predict(raw)}

with right:
    res = ss.get("result")
    if res is None:
        html(f"""<div class="result"><div class="top"><div class="bubble">{t['owl_idle']}</div>{owl('idle', 140)}
<div class="big"><div class="num" style="color:var(--border)">–</div><div class="lbl">{t['res_empty']}</div></div></div>
<div class="body"><div class="scale"><div class="pass"><span>{t['pass_line']}</span></div></div>
<div class="ticks"><span>0</span><span>5</span><span>10</span><span>15</span><span>20</span></div></div></div>""")
    else:
        g = res["grade"]
        mood, color, soft, status = (("good", "--good", "--good-soft", t["st_good"]) if g >= 12 else
                                     ("mid", "--mid", "--mid-soft", t["st_mid"]) if g >= 10 else
                                     ("bad", "--bad", "--bad-soft", t["st_bad"]))
        lo, hi = max(0, g - 1.9), min(20, g + 1.9)
        html(f"""<div class="result"><div class="top"><div class="bubble">{t['owl_' + mood]}</div>{owl(mood, 140)}
<div class="big"><span class="num" style="color:var({color})">{g:.1f}</span><span class="of"> / 20</span>
<div class="lbl">{t['res_label']} · SVR</div></div></div>
<div class="body"><span class="status" style="background:var({soft});color:var({color})">{status}</span>
<div class="scale"><div class="pass"><span>{t['pass_line']}</span></div>
<div class="dot" style="left:{g / 20 * 100:.1f}%;background:var({color})"></div></div>
<div class="ticks"><span>0</span><span>5</span><span>10</span><span>15</span><span>20</span></div>
<div class="range">{t['res_range'].format(a=f'{lo:.1f}', b=f'{hi:.1f}')}</div></div></div>""")

        # what-if: change one answer and predict again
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

# ---------------------------------------------------------------- models
MODELS = [  # name, icon, text key, RMSE, MAE, R2 test, CV R2 (from 18_Week4_FinalNotebook)
    ("Linear Regression", "line", "m_lr", 2.447, 1.959, 0.269, 0.287),
    ("KNN (k = 11)", "knn", "m_knn", 2.450, 1.972, 0.268, 0.244),
    ("Decision Tree (depth 3)", "tree", "m_tree", 2.573, 2.093, 0.192, 0.259),
    ("SVR (rbf, C = 1)", "svr", "m_svr", 2.389, 1.911, 0.304, 0.302),
]
cards = ""
for name, ic, key, rmse, mae, r2, cv in MODELS:
    best = name.startswith("SVR")
    cards += f"""<div class="card {'best' if best else ''}">{f'<span class="tag">{t["m_best"]}</span>' if best else ''}
<div class="ico">{icon(ic, 22)}</div><h3>{name}</h3><p>{t[key]}</p>
<div class="m"><span>RMSE</span><b>{rmse:.3f}</b></div><div class="m"><span>MAE</span><b>{mae:.3f}</b></div>
<div class="m"><span>R², test</span><b>{r2:.3f}</b></div><div class="bar"><i style="width:{r2 / 0.35 * 100:.0f}%"></i></div>
<div class="m"><span>{t['m_cv']}</span><b>{cv:.3f}</b></div><div class="bar"><i style="width:{cv / 0.35 * 100:.0f}%;opacity:.55"></i></div></div>"""
html(f"""<div class="sec" id="models"><div class="h2">{t['m_title']} <span>{t['m_title_2']}</span></div>
<p class="lead">{t['m_sub']}</p><div class="cards">{cards}</div></div>""")

# ---------------------------------------------------------------- data
HIST = {1: 1, 5: 1, 6: 3, 7: 10, 8: 35, 9: 35, 10: 97, 11: 104, 12: 72, 13: 82, 14: 63,
        15: 49, 16: 36, 17: 29, 18: 15, 19: 2}  # final grades after cleaning
bars = "".join(f'<div class="{"low" if g < 10 else ""}" style="height:{HIST.get(g, 0) / 104 * 100:.0f}%" '
               f'title="{g}: {HIST.get(g, 0)}"></div>' for g in range(1, 21))
GROUPS = [("g_fail0", 12.6, "g_fail1", 9.4), ("g_high1", 12.5, "g_high0", 9.5), ("g_study4", 13.2, "g_study1", 11.3)]
groups = ""
for k1, v1, k2, v2 in GROUPS:
    for k, v, op in ((k1, v1, 1), (k2, v2, .45)):
        groups += (f'<div class="grp"><div class="lab"><span>{t[k]}</span><b>{v}</b></div>'
                   f'<div class="bar"><i style="width:{v / 20 * 100:.0f}%;opacity:{op}"></i></div></div>')
html(f"""<div class="sec" id="data"><div class="h2">{t['d_title']} <span>{t['d_title_2']}</span></div>
<p class="lead">UCI Student Performance · student-por.csv</p>
<div class="tiles"><div class="tile"><b>634</b><span>{t['d_students']}</span></div>
<div class="tile"><b>30</b><span>{t['d_inputs']}</span></div>
<div class="tile"><b>12.2</b><span>{t['d_mean']}</span></div>
<div class="tile"><b>80/20</b><span>{t['d_split']}</span></div></div>
<div class="two"><div class="panel"><h4>{t['d_hist']}</h4><div class="hist">{bars}</div>
<div class="hx"><span>1</span><span>5</span><span>10</span><span>15</span><span>20</span></div></div>
<div class="panel"><h4>{t['d_groups']}</h4>{groups}</div></div>
<p class="note">{t['d_note']}</p></div>""")

# ---------------------------------------------------------------- how it works + footer
steps = "".join(f'<div class="step"><div class="n">{i}</div><b>{t[f"h{i}"]}</b><span>{t[f"h{i}d"]}</span></div>'
                for i in range(1, 6))
html(f"""<div class="sec" id="how"><div class="h2">{t['h_title']} <span>{t['h_title_2']}</span></div>
<p class="lead"></p><div class="steps">{steps}</div>
<div class="lim">{icon('alert', 20)}<div><b>{t['lim_title']}.</b> {t['lim']}</div></div></div>
<div class="ft"><div><div class="brand">{owl('idle', 34)}<b>Kómek</b></div><p>{t['foot_desc']}</p></div>
<div><h5>{t['foot_app']}</h5><a href="#forecast" target="_self">{t['nav_forecast']}</a><a href="#models" target="_self">{t['nav_models']}</a></div>
<div><h5>{t['nav_data']}</h5><a href="#data" target="_self">{t['foot_dataset']}</a><a href="#how" target="_self">{t['nav_how']}</a></div>
<div><h5>{t['foot_team']}</h5><span class="nm">Ayan Zeinetula</span><span class="nm">Huseinjon Norzoda</span><span class="nm">Nizhat Yussupzhanov</span></div></div>
<div class="copy">{t['footer']}</div>""")
