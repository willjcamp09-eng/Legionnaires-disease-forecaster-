"""Models page: what each model is, what it uses, how it was trained and tuned, and how accurate it was.

Every number shown is read from app_data/models.json (written by export_app_models.py and train_app_models.py).
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

INK, MUTED, RULE = "#1b2430", "#5b6577", "#d9dee6"
NAVY = "#1f3b73"
FONT = "Source Sans Pro, Helvetica, Arial, sans-serif"
ORDER = ["random_forest", "extra_trees", "xgboost", "lightgbm", "prophet", "persistence"]
COLOR = {"random_forest": "#257de0", "extra_trees": "#f47230", "xgboost": "#00b894", "lightgbm": "#f2a600",
         "prophet": "#ee7fac", "persistence": "#7b8494"}
HCOLOR = ["#84b9f3", "#257de0", "#0f4a96"]           # 1, 3, 6 months: one hue, light to dark
EXP_TEXT = {"counts_only": "Past case counts", "weather_only": "Past weather", "both": "Past case counts and weather"}

ABOUT = {
    "random_forest": ("Machine learning (tree ensemble)",
                      "Builds hundreds of decision trees, each from a random sample of months and inputs, and "
                      "averages their forecasts. Averaging many varied trees makes it steady and hard to overfit."),
    "extra_trees": ("Machine learning (tree ensemble)",
                    "Like a random forest, but each tree picks its split points at random. The extra randomness "
                    "adds variety between trees, which often helps with small data sets like this one."),
    "xgboost": ("Machine learning (gradient boosting)",
                "Builds trees one after another, each one correcting the errors left by the trees before it. "
                "Powerful, but it has many settings and can overfit when data are scarce."),
    "lightgbm": ("Machine learning (gradient boosting)",
                 "Another gradient-boosting method. It grows each tree from its most useful branch first, which "
                 "makes it fast and flexible."),
    "prophet": ("Time-series model",
                "Meta's forecasting model. It splits a series into a long-term trend and a repeating yearly pattern, "
                "and can add weather as extra inputs. It is designed for data with strong seasons."),
    "persistence": ("Baseline (no learning)",
                    "Predicts that a future month will have the same number of cases as the most recent reported "
                    "month. It needs no training and is the benchmark every other model must beat."),
}


def _style(chart, height):
    return (chart.properties(height=height)
            .configure(font=FONT, background="#ffffff", padding=16)
            .configure_view(strokeWidth=0)
            .configure_axis(domainColor=RULE, tickColor=RULE, labelColor=MUTED, titleColor=MUTED,
                            labelFontSize=12, titleFontSize=13, gridColor="#eceff3"))


def _fmt_param(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def render(meta, preds=None):
    M, H = meta["models"], meta["horizons"]
    val, (test0, _t1) = meta["validation_year"], meta["test_years"]
    train0, train1 = meta["train_years"]
    lag = meta["seasonal_lag"]
    hl = lambda h: f"{h} month{'s' if h > 1 else ''}"
    mae = lambda m, h: M[m]["horizons"][str(h)]["static_test_MAE"]
    fm = lambda s: pd.Period(s, freq="M").strftime("%b %Y")

    st.markdown(f"""
<style>
h3.sec {{font-size: 1.2rem; font-weight: 650; color: {INK}; margin: 26px 0 2px 0;}}
p.secsub {{font-size: 0.95rem; color: {MUTED}; margin: 0 0 10px 0;}}
.steps {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;}}
.step {{background: #ffffff; border: 1px solid {RULE}; border-radius: 8px; padding: 14px 16px;}}
.step .n {{font-size: 0.74rem; font-weight: 650; letter-spacing: 0.07em; text-transform: uppercase; color: {MUTED};}}
.step .t {{font-size: 1.0rem; font-weight: 650; color: {INK}; margin: 4px 0 4px 0;}}
.step .d {{font-size: 0.9rem; color: {INK}; line-height: 1.5;}}
.mcards {{display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;}}
.mcard {{background: #ffffff; border: 1px solid {RULE}; border-radius: 8px; padding: 14px 16px 12px 16px;}}
.mcard .hd {{display: flex; align-items: center; gap: 8px;}}
.mcard .sw {{width: 12px; height: 12px; border-radius: 3px; flex: none;}}
.mcard .nm {{font-size: 1.05rem; font-weight: 650; color: {INK};}}
.mcard .ty {{font-size: 0.8rem; color: {MUTED}; margin: 2px 0 8px 0;}}
.mcard .ds {{font-size: 0.9rem; color: {INK}; line-height: 1.5; margin-bottom: 10px;}}
.mcard table {{width: 100%; border-collapse: collapse; border: none !important; font-size: 0.85rem;}}
.mcard tr {{background: transparent !important; border: none !important;}}
.mcard th, .mcard td {{border: none !important; border-top: 1px solid #eef1f5 !important; padding: 5px 0 !important;
                       text-align: left; background: transparent !important; color: {INK};}}
.mcard th {{color: {MUTED}; font-weight: 600;}}
.mcard td.r, .mcard th.r {{text-align: right;}}
.mcard td.best {{font-weight: 700;}}
.terms {{display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;}}
.term {{background: #ffffff; border: 1px solid {RULE}; border-radius: 8px; padding: 14px 16px; font-size: 0.9rem;
        color: {INK}; line-height: 1.5;}}
.term b {{display: block; font-size: 1.0rem; margin-bottom: 4px;}}
</style>""", unsafe_allow_html=True)

    # ------------------------------------------------------------------ how forecasting works
    st.markdown("<h3 class='sec' style='margin-top:6px'>How the forecasts are made</h3><p class='secsub'>Each "
                f"model predicts the number of reported cases {', '.join(hl(h) for h in H[:-1])} and {hl(H[-1])} "
                "ahead, using only information available at the forecast start month.</p>",
                unsafe_allow_html=True)
    hs = ", ".join(str(h) for h in H)
    st.markdown(
        "<div class='steps'>"
        f"<div class='step'><div class='n'>Step 1</div><div class='t'>Inputs</div><div class='d'>Past case counts "
        f"(the last three known months, their average, and the same month a year earlier) and/or past weather "
        f"({len(meta['wx_vars'])} variables from the last three known months).</div></div>"
        f"<div class='step'><div class='n'>Step 2</div><div class='t'>Training</div><div class='d'>Each model learns "
        f"from {train0}–{train1}. A separate model is trained for each horizon ({hs} months), so each one "
        "learns the delay that suits it.</div></div>"
        f"<div class='step'><div class='n'>Step 3</div><div class='t'>Tuning</div><div class='d'>Bayesian "
        f"optimisation (Optuna) tried hundreds of settings for each model, scoring each by forecasting {val}. "
        "The best settings and input set were kept.</div></div>"
        f"<div class='step'><div class='n'>Step 4</div><div class='t'>Testing</div><div class='d'>The final models "
        f"were scored once on {test0}, a year they never saw. Those errors are the “typical error” shown "
        "with every forecast.</div></div>"
        "</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------ accuracy chart
    st.markdown(f"<h3 class='sec'>Accuracy on the {test0} test year</h3><p class='secsub'>Average error in "
                "cases per month (mean absolute error). Lower is better. Persistence, the simple baseline, is the "
                "benchmark to beat.</p>", unsafe_allow_html=True)
    rows = [{"model": M[m]["label"], "key": m, "h": hl(h), "mae": mae(m, h),
             "wape": M[m]["horizons"][str(h)]["static_test_WAPE"]} for m in ORDER for h in H]
    d = pd.DataFrame(rows)
    hdom = [hl(h) for h in H]
    y = alt.Y("model:N", sort=[M[m]["label"] for m in ORDER], title=None,
              axis=alt.Axis(labelFontSize=13, labelColor=INK, ticks=False, domain=False, labelPadding=8))
    yo = alt.YOffset("h:N", sort=hdom, scale=alt.Scale(domain=hdom, paddingInner=0.15))
    bars = alt.Chart(d).mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3, height={"band": 0.95}).encode(
        y=y, yOffset=yo, x=alt.X("mae:Q", title="Average error (cases per month)", scale=alt.Scale(zero=True)),
        color=alt.Color("h:N", sort=hdom, scale=alt.Scale(domain=hdom, range=HCOLOR),
                        legend=alt.Legend(title="Forecast horizon", orient="top", direction="horizontal",
                                          labelFontSize=12, titleFontSize=12, titleColor=MUTED, labelColor=INK)),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("h:N", title="Horizon"),
                 alt.Tooltip("mae:Q", title="Average error (cases/month)", format=".2f"),
                 alt.Tooltip("wape:Q", title="WAPE", format=".2f")])
    labels = alt.Chart(d).mark_text(align="left", dx=4, fontSize=11, color=MUTED).encode(
        y=y, yOffset=yo, x="mae:Q", text=alt.Text("mae:Q", format=".1f"))
    st.altair_chart(_style(bars + labels, 470).configure_legend(symbolType="square"), width="stretch")
    best = {h: min((m for m in ORDER if m != "persistence"), key=lambda m: mae(m, h)) for h in H}
    beat = {h: [M[m]["label"] for m in ORDER if m != "persistence" and mae(m, h) < mae("persistence", h)] for h in H}
    st.caption("Lowest error: " + "; ".join(f"{hl(h)} ahead, {M[best[h]]['label']} ({mae(best[h], h):.1f})"
                                            for h in H)
               + ". Models that beat persistence: " + "; ".join(f"{hl(h)} ahead, {len(beat[h])} of {len(ORDER) - 1}"
                                                               for h in H) + ".")

    # ------------------------------------------------------------------ observed vs predicted
    if preds is not None and len(preds):
        _observed_vs_predicted(meta, preds, test0)



SHAPE = {"random_forest": "circle", "extra_trees": "square", "xgboost": "triangle-up", "lightgbm": "diamond",
         "prophet": "triangle-down", "persistence": "cross"}


def _observed_vs_predicted(meta, preds, test0):
    M, H = meta["models"], meta["horizons"]
    hl = lambda h: f"{h} month{'s' if h > 1 else ''} ahead"
    st.markdown(f"<h3 class='sec'>Observed and predicted cases, {test0}</h3><p class='secsub'>Each model's forecast "
                f"for every month of the test year, next to the reported count. Choose a horizon; click a model in "
                "the legend to highlight it.</p>", unsafe_allow_html=True)
    h = st.segmented_control("Horizon", H, default=H[0], format_func=hl, key="mp_ovp_h",
                             label_visibility="collapsed") or H[0]
    d = preds[preds.h == h].dropna(subset=["pred"]).copy()
    d["date"] = pd.PeriodIndex(d.month, freq="M").to_timestamp()
    d["err"] = (d.pred - d.actual).abs()
    mae = d.groupby("model").err.mean()
    for m in mae.index:                                   # the chart must agree with the accuracy chart above
        ref = M[m]["horizons"][str(h)]["static_test_MAE"]
        assert abs(mae[m] - ref) < 0.01, (m, h, mae[m], ref)
    lab = {m: f"{M[m]['label']} (MAE {mae[m]:.1f})" for m in ORDER if m in mae.index}
    d["series"] = d.model.map(lab)
    obs = d.drop_duplicates("month")[["date", "month", "actual"]]
    dom = [lab[m] for m in ORDER if m in lab]
    sel = alt.selection_point(fields=["series"], bind="legend")
    color = alt.Color("series:N", sort=dom, scale=alt.Scale(domain=dom, range=[COLOR[m] for m in ORDER if m in lab]),
                      legend=alt.Legend(title="Model (average error)", orient="right",
                                        labelFontSize=12, titleFontSize=12, titleColor=MUTED, labelColor=INK,
                                        symbolStrokeWidth=2, labelLimit=320))
    shape = alt.Shape("series:N", sort=dom, scale=alt.Scale(domain=dom, range=[SHAPE[m] for m in ORDER if m in lab]),
                      legend=None)
    x = alt.X("date:T", title=f"Month ({test0})", axis=alt.Axis(format="%b", tickCount="month", labelFontSize=12))
    top = 10 * np.ceil(max(d.pred.max(), d.actual.max()) * 1.05 / 10)
    yv = alt.Y("pred:Q", title="Cases per month", scale=alt.Scale(domain=[0, top], nice=False))
    op = alt.condition(sel, alt.value(1), alt.value(0.12))
    tip = [alt.Tooltip("series:N", title="Model"), alt.Tooltip("month:N", title="Month"),
           alt.Tooltip("pred:Q", title="Predicted", format=".1f"), alt.Tooltip("actual:Q", title="Reported")]
    base = alt.Chart(d).encode(x=x, y=yv, color=color, opacity=op)
    lines = base.mark_line(strokeWidth=2).encode(
        strokeDash=alt.condition("datum.model == 'persistence'", alt.value([6, 4]), alt.value([1, 0])),
        detail="series:N")
    pts = base.mark_point(filled=True, size=70, stroke="white", strokeWidth=1).encode(shape=shape, tooltip=tip)
    ob = alt.Chart(obs).encode(x=x, y=alt.Y("actual:Q"))
    obl = ob.mark_line(color=INK, strokeWidth=3.5)
    obp = ob.mark_point(filled=True, color=INK, size=90).encode(
        tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("actual:Q", title="Reported cases")])
    chart = alt.layer(lines, pts, obl, obp).add_params(sel)
    st.altair_chart(_style(chart, 430), width="stretch")
    st.caption(f"Thick black line: reported cases (NJDOH). Dashed grey: persistence. These are the app's saved "
               f"models, trained on data up to {meta['train_years'][1]} and not refit during {test0}; each model "
               "uses the input set chosen for it on the validation year.")
