"""Can the Weather Predict Legionnaires' Disease? Forecasting Monthly Cases in New Jersey with Machine Learning.

Science-fair forecasting app. Run from the project folder:   python -m streamlit run app/streamlit_app.py
The app never trains: it loads the models pretrained once by train_app_models.py (app/app_data/pretrained/), each
fitted on the training years only with the tuned settings exported by export_app_models.py, and only predicts.
Forecasts are limited to target months from the start of the test period onward, which no model was trained on.
The previous exploratory app is kept as app/explorer_app_v1.py.
"""
import altair as alt
import pandas as pd
import streamlit as st

import dataset_page
import engine
import models_page
import safety_page

TITLE = "Can the Weather Predict Legionnaires' Disease?"
SUBTITLE = "Forecasting Monthly Cases in New Jersey with Machine Learning"
SOURCE = ("Sources: New Jersey Department of Health monthly reported legionellosis counts (values extracted from an "
          "NJDOH webinar chart, 2025); NOAA NCEI daily weather (GHCN-Daily, LCD).")
INK, MUTED, RULE = "#1b2430", "#5b6577", "#d9dee6"
NAVY, TESTBAND = "#1f3b73", "#e3eaf5"
EXP_TEXT = {"counts_only": "Past case counts", "weather_only": "Past weather",
            "both": "Past case counts and weather", None: "Last reported count"}
ORDER = ["random_forest", "extra_trees", "xgboost", "lightgbm", "prophet", "persistence"]
# Fixed colour and marker per model (colour follows the model, never its position in the selection).
# Categorical slots 1-5 of the validated palette; persistence, the baseline, is neutral grey.
COLOR = {"random_forest": "#257de0", "extra_trees": "#f47230", "xgboost": "#00b894", "lightgbm": "#f2a600",
         "prophet": "#ee7fac", "persistence": "#7b8494"}
SHAPE = {"random_forest": "circle", "extra_trees": "square", "xgboost": "triangle-up", "lightgbm": "diamond",
         "prophet": "triangle-down", "persistence": "cross"}

st.set_page_config(page_title=f"{TITLE} {SUBTITLE}", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
.block-container {{padding-top: 2.4rem; padding-left: 2.5rem; padding-right: 2.5rem; max-width: 1560px;}}
section[data-testid="stSidebar"] {{width: 180px !important; min-width: 180px !important; max-width: 180px !important;}}
section[data-testid="stSidebar"] > div {{width: 180px !important;}}
h1.apptitle {{font-size: 1.95rem; font-weight: 650; color: {INK}; margin: 0; letter-spacing: -0.01em;}}
.appsub {{font-size: 1.05rem; color: {MUTED}; margin: 4px 0 0 0;}}
.titlerule {{border-bottom: 1px solid {RULE}; margin: 14px 0 4px 0;}}
.fbox {{background: #ffffff; border: 1px solid {RULE}; border-top: 4px solid {NAVY}; border-radius: 8px;
        padding: 16px 18px 14px 18px; height: 100%;}}
.fbox .lab {{font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: {MUTED};}}
.fbox .tgt {{font-size: 0.98rem; color: {INK}; margin-top: 2px;}}
.fbox .rep {{font-size: 0.86rem; color: {MUTED}; margin-top: 2px;}}
.fbox .num {{font-size: 2.6rem; font-weight: 650; color: {INK}; line-height: 1.15; margin-top: 8px;}}
.fbox .unit {{font-size: 0.95rem; color: {MUTED}; font-weight: 400; margin-left: 6px;}}
.fbox .meta {{font-size: 0.86rem; color: {MUTED}; margin-top: 8px; line-height: 1.5;}}
.fbox .na {{font-size: 0.95rem; color: {MUTED}; margin-top: 12px; line-height: 1.4;}}
.fbox table {{width: 100%; border-collapse: collapse; margin: 10px 0 0 0; border: none !important;}}
.fbox tr, .fbox tr:nth-child(even) {{background: transparent !important; border: none !important;}}
.fbox td {{padding: 5px 0 !important; border: none !important; border-top: 1px solid #eef1f5 !important;
           vertical-align: baseline; background: transparent !important;}}
.fbox td.m {{font-size: 0.9rem; color: {INK};}}
.fbox td.v {{font-size: 1.45rem; font-weight: 650; color: {INK}; text-align: right; white-space: nowrap;}}
.fbox td.e {{font-size: 0.8rem; color: {MUTED}; text-align: right; white-space: nowrap; padding-left: 8px; width: 3.6em;}}
.fbox td.x {{font-size: 0.85rem; color: {MUTED}; text-align: right;}}
.sw {{display: inline-block; vertical-align: -1px; margin-right: 7px;}}
section[data-testid="stSidebar"] {{background: #ffffff; border-right: 1px solid {RULE};}}
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebarUserContent"] {{padding: 1.6rem 1rem 1rem 1rem;}}
.navhead {{font-size: 0.74rem; font-weight: 650; letter-spacing: 0.07em; text-transform: uppercase; color: {MUTED};
           margin: 0 0 6px 0;}}
div:has(> .st-key-controls) {{position: sticky; top: 3.75rem; z-index: 990; background: #f6f7f9;
                   padding: 10px 0 8px 0; border-bottom: 1px solid {RULE}; margin-bottom: 6px;
                   box-shadow: 0 6px 8px -8px rgba(27,36,48,0.25);}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{padding: 7px 10px; border-radius: 6px; width: 100%;
           margin: 0;}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{background: {TESTBAND};
           font-weight: 600;}}
.legend {{display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 0.9rem; color: {INK}; margin: 2px 0 6px 0;}}
.legend span.item {{white-space: nowrap;}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the pretrained models...")
def setup():
    meta = engine.load_meta()
    return meta, engine.load_frame(meta), engine.load_models(meta)


meta, df, PRETRAINED = setup()
H = meta["horizons"]
MODELS = meta["models"]
known = df[df.y.notna()]
last_case = known.month.max()
TEST0, TEST1 = meta["test_years"]
FIRST_TARGET = pd.Period(f"{TEST0}-01", freq="M")      # earliest month a forecast may target
FIRST_ORIGIN = FIRST_TARGET - min(H)


@st.cache_data(show_spinner=False)
def run(model, origin):
    return [engine.forecast(df, meta, PRETRAINED, model, origin, h) for h in H]


@st.cache_data(show_spinner=False)
def test_predictions():
    """Every pretrained model's forecast for each month of the test period, at every horizon."""
    rows = []
    for m in MODELS:
        for h in H:
            for t in pd.period_range(f"{TEST0}-01", f"{TEST1}-12", freq="M"):
                if t > last_case:
                    continue
                r = engine.forecast(df, meta, PRETRAINED, m, t - h, h)
                rows.append({"model": m, "h": h, "month": str(t), "pred": r["value"],
                             "actual": float(df.loc[df.month == t, "y"].iloc[0])})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def origins_for(model):
    """Start months from which at least one horizon can be forecast, with every target in the test period or later."""
    months = df.month[(df.month >= FIRST_ORIGIN) & (df.month <= df.month.max() - max(H))]
    return [str(o) for o in months
            if any(engine.forecast(df, meta, PRETRAINED, model, o, h, run=False)["ok"] for h in H)]


def fmt_month(p):
    return pd.Period(p, freq="M").strftime("%b %Y")


def hl(h):
    return f"{h} month{'s' if h > 1 else ''} ahead"


def icon(m, size=12):
    """Inline SVG of the model's marker: its colour and shape, as drawn on the chart."""
    c, s, h = COLOR[m], size, size / 2
    shapes = {"circle": f"<circle cx='{h}' cy='{h}' r='{h - 1}'/>",
              "square": f"<rect x='1' y='1' width='{s - 2}' height='{s - 2}'/>",
              "triangle-up": f"<polygon points='{h},1 {s - 1},{s - 1} 1,{s - 1}'/>",
              "triangle-down": f"<polygon points='1,1 {s - 1},1 {h},{s - 1}'/>",
              "diamond": f"<polygon points='{h},0 {s},{h} {h},{s} 0,{h}'/>",
              "cross": (f"<polygon points='{s*.35},0 {s*.65},0 {s*.65},{s*.35} {s},{s*.35} {s},{s*.65} {s*.65},{s*.65} "
                        f"{s*.65},{s} {s*.35},{s} {s*.35},{s*.65} 0,{s*.65} 0,{s*.35} {s*.35},{s*.35}'/>")}
    return (f"<svg class='sw' width='{s}' height='{s}' viewBox='0 0 {s} {s}' fill='{c}'>"
            f"{shapes[SHAPE[m]]}</svg>")


def mae(m, h):
    return MODELS[m]["horizons"][str(h)]["static_test_MAE"]


st.markdown(f"<h1 class='apptitle'>{TITLE}</h1><p class='appsub'>{SUBTITLE}</p><div class='titlerule'></div>",
            unsafe_allow_html=True)

PAGES = ["Forecast", "Dataset", "Models", "Safety"]   # more pages will be added here
with st.sidebar:
    st.markdown("<div class='navhead'>Pages</div>", unsafe_allow_html=True)
    page = st.radio("Pages", PAGES, key="page", label_visibility="collapsed")

if page == "Dataset":
    dataset_page.render(df, meta)
    st.stop()
if page == "Models":
    models_page.render(meta, test_predictions())
    st.stop()
if page == "Safety":
    safety_page.render()
    st.stop()

with st.container():
    # Model picker and start month: a bar that stays pinned to the top of the window while scrolling.
    with st.container(key="controls"):
        c1, c2 = st.columns([1.7, 2])
        sel = c1.multiselect("Models", ORDER, default=["extra_trees", "persistence"],
                             format_func=lambda m: MODELS[m]["label"], key="models",
                             help="Choose one or more models to compare their forecasts.")
        sel = [m for m in ORDER if m in sel]             # keep a fixed order whatever the click order
        if sel:
            opts = sorted(set().union(*[origins_for(m) for m in sel]))
            if st.session_state.get("origin") not in opts:
                st.session_state["origin"] = opts[0]
            origin = c2.select_slider("Forecast start (last month of data the models may use)", options=opts,
                                      format_func=fmt_month, key="origin",
                                      help=f"Forecasts can only target {fmt_month(str(FIRST_TARGET))} or later: "
                                           "months none of the models were trained on.")
    if not sel:
        st.info("Choose at least one model.")
        st.stop()
    res = {m: run(m, origin) for m in sel}
    single = len(sel) == 1

    # ------------------------------------------------------------------ forecast boxes
    cols = st.columns(len(H))
    for i, (col, h) in enumerate(zip(cols, H)):
        target = res[sel[0]][i]["target"]
        act = df.loc[df.month == pd.Period(target, freq="M"), "y"]
        rep = (f"Reported: {int(act.iloc[0])} cases" if act.notna().any() else "Reported count not yet available")
        head = f"<div class='lab'>{hl(h)}</div><div class='tgt'>{fmt_month(target)}</div>"
        if single:
            m, r = sel[0], res[sel[0]][i]
            cfg = MODELS[m]["horizons"][str(h)]
            if r["value"] is None:
                body = f"<div class='na'>Not available: {r['reason']}.</div>"
            else:
                err = f" &middot; error {abs(r['value'] - act.iloc[0]):.1f}" if act.notna().any() else ""
                body = (f"<div class='num'>{r['value']:.1f}<span class='unit'>cases</span></div>"
                        f"<div class='meta'>{rep}{err}<br>Typical error ({TEST0} test): &plusmn;{mae(m, h):.1f}"
                        f"<br>Inputs: {EXP_TEXT[cfg['experiment']]}</div>")
        else:
            rows = []
            for m in sel:
                r = res[m][i]
                name = f"{icon(m)}{MODELS[m]['label']}"
                if r["value"] is None:
                    rows.append(f"<tr><td class='m'>{name}</td><td class='x' colspan='2'>not available</td></tr>")
                else:
                    rows.append(f"<tr><td class='m'>{name}</td><td class='v'>{r['value']:.1f}</td>"
                                f"<td class='e'>&plusmn;{mae(m, h):.1f}</td></tr>")
            body = f"<div class='rep'>{rep}</div><table>{''.join(rows)}</table>"
        col.markdown(f"<div class='fbox'>{head}{body}</div>", unsafe_allow_html=True)
    if not single:
        st.caption(f"Forecast cases for each model, with ± its typical error (mean absolute error) in the "
                   f"{TEST0} test.")

    # ------------------------------------------------------------------ plot
    o = pd.Period(origin, freq="M")
    n = len(sel)
    pts = []
    for k, m in enumerate(sel):
        for r in res[m]:
            if r["value"] is None:
                continue
            t = pd.Period(r["target"], freq="M").to_timestamp()
            pts.append({"model": MODELS[m]["label"], "key": m, "target": t,
                        "date": t + pd.Timedelta(days=round((k - (n - 1) / 2) * 5)),   # small offset per model
                        "forecast": r["value"], "mae": mae(m, r["h"]), "h": hl(r["h"]),
                        "month": fmt_month(r["target"])})
    pts = pd.DataFrame(pts)
    hist = known[["month", "y", "ds"]].rename(columns={"ds": "date", "y": "cases"}).copy()
    hist["label"] = hist.month.map(lambda p: p.strftime("%b %Y"))

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    v1, v2 = st.columns([2, 1])
    view = v1.segmented_control("Plot range", ["Around the start month", "Full record"],
                                default="Around the start month", key="view") or "Around the start month"
    bars = v2.toggle("Show typical-error bars", value=single, key=f"bars_{single}")
    x_end = max(hist.date.max(), pts.target.max()) if len(pts) else hist.date.max()
    if view == "Full record":
        x_dom = [hist.date.min(), pd.Timestamp(x_end) + pd.offsets.MonthBegin(2)]
        tick = alt.Axis(format="%Y", tickCount="year", labelFontSize=12, grid=False)
    else:
        lo_ = max(hist.date.min(), (o - 18).to_timestamp())
        x_dom = [lo_ - pd.offsets.MonthBegin(1),
                 max(pd.Timestamp(x_end), (o + 7).to_timestamp()) + pd.offsets.MonthBegin(1)]
        tick = alt.Axis(format="%b %Y", tickCount={"interval": "month", "step": 3}, labelFontSize=12, grid=False,
                        labelAngle=0)
    band = pd.DataFrame({"start": [pd.Timestamp(f"{TEST0}-01-01")], "end": [pd.Timestamp(f"{TEST1 + 1}-01-01")],
                         "label": [f"Test period ({TEST0})"]})
    xs = alt.Scale(domain=x_dom)
    top = max(hist.cases.max(), ((pts.forecast + pts.mae).max() if bars else pts.forecast.max()) if len(pts) else 0)
    ys = alt.Scale(domain=[0, top * 1.14])
    labels = [MODELS[m]["label"] for m in sel]
    cscale = alt.Scale(domain=labels, range=[COLOR[m] for m in sel])
    color = alt.Color("model:N", scale=cscale, legend=None)
    shape = alt.Shape("model:N", scale=alt.Scale(domain=labels, range=[SHAPE[m] for m in sel]), legend=None)

    layers = [
        alt.Chart(band).mark_rect(color=TESTBAND, opacity=0.8, clip=True).encode(x=alt.X("start:T", scale=xs), x2="end:T"),
        alt.Chart(band.assign(start=band.start.clip(lower=x_dom[0]))).mark_text(
            align="left", baseline="top", dx=8, dy=8, fontSize=12, color=NAVY, fontWeight=600).encode(
            x="start:T", y=alt.value(0), text="label:N"),
        alt.Chart(hist).mark_line(color=INK, strokeWidth=1.8, clip=True).encode(
            x=alt.X("date:T", title=None, scale=xs, axis=tick),
            y=alt.Y("cases:Q", title="Reported cases per month", scale=ys,
                    axis=alt.Axis(labelFontSize=12, titleFontSize=13, titleColor=MUTED, gridColor="#eceff3"))),
        alt.Chart(hist).mark_circle(color=INK, size=26, clip=True).encode(
            x="date:T", y="cases:Q",
            tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("cases:Q", title="Reported cases")]),
        alt.Chart(pd.DataFrame({"date": [o.to_timestamp()]})).mark_rule(color=MUTED, strokeDash=[4, 4],
                                                                        strokeWidth=1.2).encode(x="date:T"),
        alt.Chart(pd.DataFrame({"date": [o.to_timestamp()], "t": [f"Start: {fmt_month(origin)}"]}))
        .mark_text(align="right", baseline="top", dx=-8, dy=8, fontSize=12, color=MUTED).encode(
            x="date:T", y=alt.value(0), text="t:N"),
    ]
    if len(pts):
        start_val = known.loc[known.month == o, "y"]
        if start_val.notna().any():
            paths = pd.concat([pd.DataFrame({"model": labels, "date": o.to_timestamp(),
                                             "forecast": float(start_val.iloc[0])}),
                               pts[["model", "target", "forecast"]].rename(columns={"target": "date"})])
            paths = paths[paths.model.isin(pts.model.unique())]
            layers.append(alt.Chart(paths).mark_line(strokeDash=[5, 4], strokeWidth=1.4, opacity=0.6).encode(
                x="date:T", y="forecast:Q", color=alt.Color("model:N", scale=cscale, legend=None),
                detail="model:N", order="date:T"))
        tgt = pts.drop_duplicates("target").merge(hist[["date", "cases"]], left_on="target", right_on="date",
                                                  suffixes=("", "_h"))
        layers.append(alt.Chart(tgt).mark_point(shape="circle", size=170, filled=False, color=INK, strokeWidth=1.6,
                                                opacity=0.7).encode(
            x="target:T", y="cases:Q", tooltip=[alt.Tooltip("month:N", title="Month"),
                                                alt.Tooltip("cases:Q", title="Reported cases")]))
        if bars:
            eb = pts.assign(lo=(pts.forecast - pts.mae).clip(lower=0), hi=pts.forecast + pts.mae)
            layers.append(alt.Chart(eb).mark_rule(strokeWidth=2, opacity=0.45).encode(
                x="date:T", y="lo:Q", y2="hi:Q", color=alt.Color("model:N", scale=cscale, legend=None)))
        layers.append(alt.Chart(pts).mark_point(size=150, filled=True, opacity=1, stroke="white",
                                                strokeWidth=1.2).encode(
            x="date:T", y="forecast:Q", color=color, shape=shape,
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("h:N", title="Horizon"),
                     alt.Tooltip("month:N", title="Target month"),
                     alt.Tooltip("forecast:Q", title="Forecast (cases)", format=".1f"),
                     alt.Tooltip("mae:Q", title="Typical error (±)", format=".1f")]))
        hz = pts.drop_duplicates("target")[["target", "h"]].copy()
        hz["short"] = "+" + hz.h.str.replace(" months ahead", " mo").str.replace(" month ahead", " mo")
        layers += [   # horizon labels in a row near the top, with a faint guide down to each target month
            alt.Chart(hz).mark_rule(color=RULE, strokeWidth=1).encode(x="target:T", y=alt.value(46)),
            alt.Chart(hz).mark_text(baseline="bottom", fontSize=12, fontWeight=600, color=MUTED).encode(
                x="target:T", y=alt.value(42), text="short:N")]
    chart = (alt.layer(*layers).properties(height=440)
             .configure(font="Source Sans Pro, Helvetica, Arial, sans-serif", background="#ffffff", padding=18)
             .configure_view(strokeWidth=0).configure_axis(domainColor=RULE, tickColor=RULE, labelColor=MUTED)
             .configure_legend(labelColor=INK))
    st.markdown("<div class='legend'>" + "".join(f"<span class='item'>{icon(m)}{MODELS[m]['label']}</span>"
                                                   for m in sel) +
                f"<span class='item'><svg class='sw' width='22' height='12'><line x1='0' y1='6' x2='22' y2='6' "
                f"stroke='{INK}' stroke-width='2'/></svg>Reported cases</span></div>", unsafe_allow_html=True)
    st.altair_chart(chart, width="stretch")
    st.caption("Black line: reported monthly cases; open circles mark the reported count in each target month. "
               "Coloured markers: each model's forecasts 1, 3 and 6 months after the start month"
               + (f"; vertical bars show ± the model's typical error (mean absolute error) in the {TEST0} test"
                  if bars else "") + ". Shaded: test period. " + SOURCE)

    with st.expander("About these forecasts"):
        rows = []
        for m in sel:
            for r in res[m]:
                cfg = MODELS[m]["horizons"][str(r["h"])]
                rows.append({"Model": MODELS[m]["label"], "Horizon": hl(r["h"]), "Target month": fmt_month(r["target"]),
                             "Forecast (cases)": None if r["value"] is None else round(r["value"], 1),
                             "Inputs": EXP_TEXT[cfg["experiment"]],
                             "Trained on": ("no training" if m == "persistence" else
                                            f"{fmt_month(cfg['train_months'][0])} to "
                                            f"{fmt_month(cfg['train_months'][1])} ({cfg['n_train']} months)"),
                             f"Test MAE ({TEST0})": round(cfg["static_test_MAE"], 2),
                             f"Test WAPE ({TEST0})": round(cfg["static_test_WAPE"], 2)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(
            "The app does not train anything. Each model was trained once, in advance, on the training years only "
            f"({meta['train_years'][0]}–{meta['train_years'][1]}) and saved; the app loads it and applies it to the "
            "inputs available at the start month, so a forecast never uses data after the start month. Settings come "
            f"from Bayesian optimisation (Optuna) scored on {meta['validation_year']}, and for each horizon the input "
            f"set with the lowest {meta['validation_year']} error is used. Forecasts can only target "
            f"{fmt_month(str(FIRST_TARGET))} or later, so every forecast is for months the models never saw. "
            f"The typical errors are for these saved models on {TEST0}. Reported counts end in "
            f"{fmt_month(str(last_case))}: models that use past counts cannot start later than that, while "
            "weather-only models can forecast further ahead.")
