"""Dataset page: what the data are, where they come from, and charts of cases and weather.

Every number shown is computed from app_data/monthly_data.csv and models.json at run time.
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

INK, MUTED, RULE = "#1b2430", "#5b6577", "#d9dee6"
NAVY, TESTBAND = "#1f3b73", "#e3eaf5"
SPLIT_COLOR = {"Training": "#257de0", "Validation": "#00b894", "Test": "#f47230"}

WX = {  # column: (name, unit, how the month is built from daily data, source)
    "PRCP_month_mm": ("Precipitation (monthly total)", "mm", "Sum of daily totals", "GHCN-Daily"),
    "PRCP_last14d_mm": ("Precipitation (last 14 days of the month)", "mm", "Sum of the month's last 14 days",
                        "GHCN-Daily"),
    "RH_pct": ("Relative humidity", "%", "Mean of daily values", "LCD"),
    "AH_gm3": ("Absolute humidity", "g/m³", "Mean of daily values", "LCD"),
    "TMAX_C": ("Maximum temperature", "°C", "Mean of daily highs", "GHCN-Daily"),
    "TMIN_C": ("Minimum temperature", "°C", "Mean of daily lows", "GHCN-Daily"),
    "SLP_hPa": ("Sea-level pressure", "hPa", "Mean of daily values", "LCD"),
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FONT = "Source Sans Pro, Helvetica, Arial, sans-serif"


def _style(chart, height):
    return (chart.properties(height=height)
            .configure(font=FONT, background="#ffffff", padding=16)
            .configure_view(strokeWidth=0)
            .configure_axis(domainColor=RULE, tickColor=RULE, labelColor=MUTED, titleColor=MUTED,
                            labelFontSize=12, titleFontSize=13, gridColor="#eceff3")
            .configure_legend(labelColor=INK, labelFontSize=12, title=None, orient="top", direction="horizontal"))


def _tile(label, value, note=""):
    return (f"<div class='tile'><div class='tl'>{label}</div><div class='tv'>{value}</div>"
            f"<div class='tn'>{note}</div></div>")


def render(df, meta):
    st.markdown(f"""
<style>
.tiles {{display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin-bottom: 4px;}}
.tile {{background: #ffffff; border: 1px solid {RULE}; border-radius: 8px; padding: 14px 16px;}}
.tile .tl {{font-size: 0.74rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: {MUTED};}}
.tile .tv {{font-size: 1.9rem; font-weight: 650; color: {INK}; line-height: 1.2; margin-top: 6px;}}
.tile .tn {{font-size: 0.84rem; color: {MUTED}; margin-top: 4px;}}
h3.sec {{font-size: 1.2rem; font-weight: 650; color: {INK}; margin: 26px 0 2px 0;}}
p.secsub {{font-size: 0.95rem; color: {MUTED}; margin: 0 0 10px 0;}}
.legend {{display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 0.9rem; color: {INK}; margin: 2px 0 6px 0;}}
.legend .item {{white-space: nowrap;}}
.legend .sw {{vertical-align: -1px; margin-right: 7px;}}
</style>""", unsafe_allow_html=True)

    train0, train1 = meta["train_years"]
    val, (test0, test1) = meta["validation_year"], meta["test_years"]
    cases = df[df.y.notna()].copy()
    cases["year"] = cases.month.dt.year
    cases["mon"] = cases.month.dt.month
    cases["label"] = cases.month.map(lambda p: p.strftime("%b %Y"))
    cases["split"] = np.where(cases.year >= test0, "Test", np.where(cases.year == val, "Validation", "Training"))
    raw = df[df[list(WX)].notna().any(axis=1)]
    wx_first, wx_last = raw.month.min(), raw.month.max()
    incomplete = raw[raw[list(WX)].isna().any(axis=1)].month
    peak = cases.loc[cases.y.idxmax()]
    low = cases.loc[cases.y.idxmin()]
    fm = lambda p: p.strftime("%b %Y")

    st.markdown(f"<h3 class='sec' style='margin-top:6px'>The data</h3><p class='secsub'>Monthly reported "
                f"Legionnaires' disease cases in New Jersey, matched month by month with statewide weather.</p>",
                unsafe_allow_html=True)
    tiles = [_tile("Case data", f"{len(cases)} months", f"{fm(cases.month.min())} to {fm(cases.month.max())}"),
             _tile("Reported cases", f"{int(cases.y.sum()):,}", f"{cases.y.mean():.1f} per month on average"),
             _tile("Highest month", f"{int(peak.y)}", f"{peak.label}"),
             _tile("Lowest month", f"{int(low.y)}", f"{low.label}"),
             _tile("Weather data", f"{len(raw)} months", f"{fm(wx_first)} to {fm(wx_last)}")]
    st.markdown(f"<div class='tiles'>{''.join(tiles)}</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------ cases over time, coloured by split
    st.markdown("<h3 class='sec'>Monthly cases and how the data were split</h3><p class='secsub'>"
                f"Models learn from the training years, settings are tuned on {val}, and {test0} is held back as "
                "a test the models never see while they are built.</p>", unsafe_allow_html=True)
    split_lab = {"Training": f"Training ({train0}–{val - 1})",
                 "Validation": f"Validation ({val}, for tuning)", "Test": f"Test ({test0})"}
    c = cases.assign(split_label=cases.split.map(split_lab), date=cases.month.dt.to_timestamp())
    order = [split_lab[k] for k in SPLIT_COLOR]
    bars = alt.Chart(c).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=11).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year", grid=False)),
        y=alt.Y("y:Q", title="Reported cases per month"),
        color=alt.Color("split_label:N", scale=alt.Scale(domain=order, range=list(SPLIT_COLOR.values())),
                        sort=order),
        tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("y:Q", title="Reported cases"),
                 alt.Tooltip("split_label:N", title="Used for")])
    st.altair_chart(_style(bars, 320), width="stretch")
    st.caption(f"The pretrained models in this app were fitted on {train0}–{train1} (training plus validation "
               f"years) after tuning, and are scored on {test0}.")

    # ------------------------------------------------------------------ yearly totals and seasonal pattern
    a, b = st.columns([1, 1.5])
    with a:
        st.markdown("<h3 class='sec'>Cases per year</h3><p class='secsub'>Total reported cases each year.</p>",
                    unsafe_allow_html=True)
        yr = cases.groupby("year", as_index=False).y.sum()
        base = alt.Chart(yr).encode(x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y("y:Q", title="Reported cases", scale=alt.Scale(domain=[0, yr.y.max() * 1.15])))
        chart = (base.mark_bar(color=NAVY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=38).encode(
                     tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("y:Q", title="Reported cases")])
                 + base.mark_text(dy=-8, fontSize=12, color=INK, fontWeight=600).encode(text="y:Q"))
        st.altair_chart(_style(chart, 300), width="stretch")
    with b:
        st.markdown("<h3 class='sec'>Seasonal pattern</h3><p class='secsub'>Each grey line is one year; the "
                    "navy line is the average for each calendar month.</p>", unsafe_allow_html=True)
        avg = cases.groupby("mon", as_index=False).y.mean()
        avg["name"] = avg.mon.map(lambda m: MONTHS[m - 1])
        cy = cases.assign(name=cases.mon.map(lambda m: MONTHS[m - 1]))
        x = alt.X("name:O", sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0))
        chart = (alt.Chart(cy).mark_line(color="#a9b1bf", strokeWidth=1.2, opacity=0.9).encode(
                     x=x, y=alt.Y("y:Q", title="Reported cases per month"), detail="year:O",
                     tooltip=[alt.Tooltip("label:N", title="Month"), alt.Tooltip("y:Q", title="Reported cases")])
                 + alt.Chart(avg).mark_line(color=NAVY, strokeWidth=3).encode(x=x, y="y:Q")
                 + alt.Chart(avg).mark_point(color=NAVY, filled=True, size=60).encode(
                     x=x, y="y:Q", tooltip=[alt.Tooltip("name:N", title="Month"),
                                            alt.Tooltip("y:Q", title="Average cases", format=".1f")]))
        st.altair_chart(_style(chart, 300), width="stretch")
    top3 = avg.nlargest(3, "y").sort_values("mon").name.tolist()
    st.caption(f"On average the highest months are {', '.join(top3[:-1])} and {top3[-1]}; the lowest is "
               f"{avg.loc[avg.y.idxmin(), 'name']}.")

    # ------------------------------------------------------------------ cases and weather over time
    c_lo, c_hi = cases.month.min(), cases.month.max()
    st.markdown("<h3 class='sec'>Cases and weather over time</h3><p class='secsub'>Choose one or more series to "
                f"plot together for the {len(cases)} months with case data ({fm(c_lo)} to {fm(c_hi)}).</p>",
                unsafe_allow_html=True)
    SERIES = {"cases": ("Reported cases", "cases")} | {v: (n_, u) for v, (n_, u, *_x) in WX.items()}
    SCOLOR = {"cases": NAVY, "PRCP_month_mm": "#257de0", "PRCP_last14d_mm": "#f47230", "RH_pct": "#00b894",
              "AH_gm3": "#f2a600", "TMAX_C": "#ee7fac", "TMIN_C": "#008a17", "SLP_hPa": "#6a4ce2"}
    w1, _ = st.columns([1.6, 1])
    chosen = w1.multiselect("Series to show", list(SERIES), default=["cases", "TMAX_C"],
                            format_func=lambda v: SERIES[v][0], key="ds_series")
    chosen = [v for v in SERIES if v in chosen]            # fixed order: cases first, then weather
    if not chosen:
        st.info("Choose at least one series.")
    else:
        win = df[(df.month >= c_lo) & (df.month <= c_hi)]
        one = len(chosen) == 1
        long = []
        for v in chosen:
            col = "y" if v == "cases" else v
            d = win[["month", col]].dropna().rename(columns={col: "value"})
            lo_, hi_ = d.value.min(), d.value.max()
            d = d.assign(series=SERIES[v][0], key=v, unit=SERIES[v][1],
                         scaled=(d.value - lo_) / (hi_ - lo_) * 100 if hi_ > lo_ else 50.0)
            long.append(d)
        long = pd.concat(long)
        long["date"] = long.month.dt.to_timestamp()
        long["label"] = long.month.map(fm)
        long["shown"] = long.value.round(1).astype(str) + " " + long.unit
        yfield = "value" if one else "scaled"
        if one:
            ytitle = f"{SERIES[chosen[0]][0]} ({SERIES[chosen[0]][1]})"
            yscale = alt.Scale(zero=chosen[0] in ("cases", "PRCP_month_mm", "PRCP_last14d_mm"))
        else:
            ytitle = "Relative level (0 = lowest month, 100 = highest)"
            yscale = alt.Scale(domain=[0, 100])
        names = [SERIES[v][0] for v in chosen]
        cscale = alt.Scale(domain=names, range=[SCOLOR[v] for v in chosen])
        x = alt.X("date:T", title=None, scale=alt.Scale(domain=[c_lo.to_timestamp(), (c_hi + 1).to_timestamp()]),
                  axis=alt.Axis(format="%b %Y", tickCount={"interval": "month", "step": 6}, labelAngle=0,
                                grid=False))
        y = alt.Y(f"{yfield}:Q", title=ytitle, scale=yscale)
        tip = [alt.Tooltip("series:N", title="Series"), alt.Tooltip("label:N", title="Month"),
               alt.Tooltip("shown:N", title="Value")] + ([] if one else
                                                         [alt.Tooltip("scaled:Q", title="Relative level", format=".0f")])
        layers = []
        if "cases" in chosen:
            layers.append(alt.Chart(long[long.key == "cases"]).mark_bar(
                color=SCOLOR["cases"], opacity=0.28 if not one else 0.9, size=9, cornerRadiusTopLeft=2,
                cornerRadiusTopRight=2).encode(x=x, y=y, tooltip=tip))
        wx_long = long[long.key != "cases"]
        if len(wx_long):
            layers += [alt.Chart(wx_long).mark_line(strokeWidth=2).encode(
                           x=x, y=y, color=alt.Color("series:N", scale=cscale, legend=None), detail="series:N"),
                       alt.Chart(wx_long).mark_circle(size=26).encode(
                           x=x, y=y, color=alt.Color("series:N", scale=cscale, legend=None), tooltip=tip)]
        leg = []
        for v in chosen:
            sw = (f"<span class='sw' style='display:inline-block;width:12px;height:12px;border-radius:2px;"
                  f"background:{SCOLOR[v]};opacity:{0.45 if not one else 0.9}'></span>" if v == "cases" else
                  f"<svg class='sw' width='22' height='12'><line x1='0' y1='6' x2='22' y2='6' stroke='{SCOLOR[v]}' "
                  f"stroke-width='2.5'/></svg>")
            leg.append(f"<span class='item'>{sw}{SERIES[v][0]} ({SERIES[v][1]})</span>")
        st.markdown(f"<div class='legend'>{''.join(leg)}</div>", unsafe_allow_html=True)
        st.altair_chart(_style(alt.layer(*layers), 380), width="stretch")
        if not one:
            rng = "; ".join(f"{SERIES[v][0]} {long[long.key == v].value.min():.1f}–"
                            f"{long[long.key == v].value.max():.1f} {SERIES[v][1]}" for v in chosen)
            st.caption("The series are measured in different units, so each is drawn on the same 0–100 scale: "
                       "0 is its lowest month in this period and 100 its highest. Hover over a point for the real "
                       f"value. Ranges: {rng}.")

    # ------------------------------------------------------------------ data dictionary and sources
    st.markdown("<h3 class='sec'>Variables</h3>", unsafe_allow_html=True)
    rows = [{"Variable": "Reported cases", "Unit": "cases per month", "How the month is built": "Monthly count",
             "Source": "NJDOH", "Months available": f"{len(cases)}"}]
    for v, (n_, u, how, src) in WX.items():
        rows.append({"Variable": n_, "Unit": u, "How the month is built": how, "Source": f"NOAA {src}",
                     "Months available": f"{int(raw[v].notna().sum())}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("<h3 class='sec'>Sources and notes</h3>", unsafe_allow_html=True)
    inc = ", ".join(fm(p) for p in incomplete) if len(incomplete) else "none"
    st.markdown(
        f"- **Cases:** New Jersey Department of Health (NJDOH) monthly reported legionellosis counts, "
        f"{fm(cases.month.min())} to {fm(cases.month.max())}. NJDOH does not publish these as a table; the values "
        "were read from the underlying data of a chart in a 2025 NJDOH webinar presentation.\n"
        "- **Date basis:** the chart labels these as reported cases and does not say whether each case is dated by "
        "illness onset or by report, so some reporting delay may remain.\n"
        "- **Weather:** NOAA NCEI daily records from New Jersey airport stations (GHCN-Daily for precipitation and "
        "temperature; Local Climatological Data for humidity and pressure), averaged across stations each day and "
        "then combined into calendar months.\n"
        f"- **Missing values:** months with an incomplete weather variable are left blank rather than filled in "
        f"({inc}).\n"
        "- **Why not the CDC weekly data:** the CDC's provisional weekly counts record when reports reached the CDC "
        "and capture far fewer cases, so this project uses the NJDOH counts for forecasting.")
    st.download_button("Download the monthly data (CSV)", df.loc[df.month <= wx_last,
                       ["month", "y"] + list(WX)].rename(columns={"y": "cases"}).astype({"month": str})
                       .to_csv(index=False), file_name="nj_legionellosis_monthly_with_weather.csv", mime="text/csv")
