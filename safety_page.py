"""Safety page: disclaimers, where to get examined, facts about the disease, and responsible use.

Health facts follow the CDC's "About Legionnaires' Disease" and NJDOH's Legionnaires' disease pages (linked on the
page).
"""

import streamlit as st

INK, MUTED, RULE = "#1b2430", "#5b6577", "#d9dee6"
NAVY, TESTBAND = "#1f3b73", "#e3eaf5"
RED, RED_BG = "#b42318", "#fef3f2"
AMBER, AMBER_BG = "#93370d", "#fffaeb"
GREEN, GREEN_BG = "#05603a", "#ecfdf3"

LINKS = {
    "health_center": "https://findahealthcenter.hrsa.gov/",
    "local_health": "https://nj.gov/health/lh/community/index.shtml",
    "nj211": "https://www.nj211.org/",
    "njdoh": "https://www.nj.gov/health/legionnaires/",
    "cdc": "https://www.cdc.gov/legionella/about/index.html",
    "cdc_clinical": "https://www.cdc.gov/legionella/hcp/clinical-overview/index.html",
}

def _btn(label, href, kind="primary", note=""):
    tgt = "" if href.startswith("tel:") else " target='_blank' rel='noopener noreferrer'"
    return (f"<a class='cbtn {kind}' href='{href}'{tgt}>"
            f"<span class='bl'>{label}</span><span class='bn'>{note}</span></a>")


def render():
    st.markdown(f"""
<style>
h3.sec {{font-size: 1.2rem; font-weight: 650; color: {INK}; margin: 26px 0 2px 0;}}
p.secsub {{font-size: 0.95rem; color: {MUTED}; margin: 0 0 10px 0;}}
.notice {{border-radius: 8px; padding: 14px 18px; font-size: 0.95rem; line-height: 1.5; margin: 4px 0 6px 0;}}
.notice b {{font-weight: 650;}}
.notice.red {{background: {RED_BG}; border: 1px solid #fecdca; border-left: 5px solid {RED}; color: #55160c;}}
.notice.amber {{background: {AMBER_BG}; border: 1px solid #fedf89; border-left: 5px solid {AMBER}; color: #4e1d09;}}
.notice.green {{background: {GREEN_BG}; border: 1px solid #abefc6; border-left: 5px solid {GREEN}; color: #053321;}}
.notice.navy {{background: #ffffff; border: 1px solid {RULE}; border-left: 5px solid {NAVY}; color: {INK};}}
.cgrid {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 6px 0 4px 0;}}
a.cbtn {{display: flex; flex-direction: column; gap: 4px; text-decoration: none !important; border-radius: 8px;
         padding: 14px 16px; border: 1px solid {RULE}; background: #ffffff; color: {INK} !important;}}
a.cbtn:hover {{border-color: {NAVY}; box-shadow: 0 2px 8px rgba(27,36,48,0.10);}}
a.cbtn .bl {{font-size: 1.0rem; font-weight: 650;}}
a.cbtn .bn {{font-size: 0.84rem; color: {MUTED}; line-height: 1.4;}}
a.cbtn.primary {{background: {NAVY}; border-color: {NAVY}; color: #ffffff !important;}}
a.cbtn.primary .bn {{color: #d6def0;}}
a.cbtn.danger {{background: {RED}; border-color: {RED}; color: #ffffff !important;}}
a.cbtn.danger .bn {{color: #fde2df;}}
.card {{background: #ffffff; border: 1px solid {RULE}; border-radius: 8px; padding: 14px 18px; height: 100%;}}
.card h4 {{font-size: 1.0rem; font-weight: 650; color: {INK}; margin: 0 0 6px 0;}}
.card ul {{margin: 0; padding-left: 1.1rem; font-size: 0.93rem; color: {INK}; line-height: 1.55;}}
.card p {{font-size: 0.93rem; color: {INK}; line-height: 1.55; margin: 0;}}
.cards {{display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;}}
.cards2 {{display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px;}}
.src {{font-size: 0.84rem; color: {MUTED}; margin-top: 8px;}}
</style>""", unsafe_allow_html=True)

    # ------------------------------------------------------------------ disclaimer first
    st.markdown("<div class='notice red'><b>This app is not medical advice and cannot tell you whether you are sick."
                "</b> It is a student research project that forecasts statewide case counts. If you have trouble "
                "breathing, chest pain or confusion, <b>call 911</b> now. For any other symptoms, contact a doctor "
                "or other healthcare provider.</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------ get examined
    st.markdown("<h3 class='sec'>Get examined</h3><p class='secsub'>Legionnaires' disease is a serious "
                "pneumonia that needs testing and treatment by a healthcare provider. These buttons connect you "
                "with someone who can help.</p>", unsafe_allow_html=True)
    st.markdown("<div class='cgrid'>"
                + _btn("Call 911", "tel:911", "danger", "Emergencies: trouble breathing, chest pain, confusion")
                + _btn("Find a health center", LINKS["health_center"], "primary",
                       "Search by address for a nearby community health center, including low-cost care")
                + _btn("Call NJ 2-1-1", "tel:211", "", "Free, 24/7 help finding health services in New Jersey. "
                       "Or visit nj211.org")
                + _btn("Find your local health department", LINKS["local_health"], "",
                       "NJDOH map and directory of local health departments")
                + "</div>", unsafe_allow_html=True)
    st.caption("Phone buttons dial on a phone; on a computer, call the number shown. Website buttons open in a new "
               "tab. If you already have a doctor, contact them first.")

    # ------------------------------------------------------------------ facts
    st.markdown("<h3 class='sec'>About Legionnaires' disease</h3>", unsafe_allow_html=True)
    st.markdown(
        "<div class='cards'>"
        "<div class='card'><h4>How people get it</h4><p>By breathing in tiny water droplets that contain "
        "<i>Legionella</i> bacteria, for example from hot tubs, showers, cooling towers or decorative fountains in "
        "buildings where the water system is not well maintained. It does not usually spread from person to "
        "person.</p></div>"
        "<div class='card'><h4>Symptoms</h4><ul><li>Cough and shortness of breath</li><li>Fever</li>"
        "<li>Muscle aches and headache</li><li>Sometimes diarrhea, nausea or confusion</li></ul>"
        "<p style='margin-top:6px'>Usually 2 to 14 days after exposure.</p></div>"
        "<div class='card'><h4>Who is at higher risk</h4><ul><li>People 50 or older</li>"
        "<li>Current or former smokers</li><li>People with chronic lung disease</li>"
        "<li>People with weakened immune systems, diabetes, kidney disease or cancer</li></ul></div>"
        "</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='src'>Health information from the "
                f"<a href='{LINKS['cdc']}' target='_blank'>CDC: About Legionnaires' disease</a> and "
                f"<a href='{LINKS['njdoh']}' target='_blank'>New Jersey Department of Health: Legionnaires' "
                f"disease</a>. Always follow a healthcare provider's advice over anything in this app.</div>",
                unsafe_allow_html=True)

    # ------------------------------------------------------------------ responsible use
    st.markdown("<h3 class='sec'>Responsible use of this app</h3><p class='secsub'>How the forecasts should and "
                "should not be used.</p>", unsafe_allow_html=True)
    st.markdown(
        "<div class='cards2'>"
        "<div class='card'><h4>Appropriate uses</h4><ul>"
        "<li>Exploring how Legionnaires' disease cases rise and fall with the seasons and the weather.</li>"
        "<li>Helping trained public health staff think about when cases may rise, alongside their own "
        "surveillance data and expert judgement.</li>"
        "<li>Learning how machine-learning forecasts are built, tested and compared.</li></ul></div>"
        "<div class='card'><h4>Do not use it to</h4><ul>"
        "<li>Decide whether you or anyone else is sick, or whether to seek care.</li>"
        "<li>Judge the risk of a particular building, town or water system: forecasts are statewide totals.</li>"
        "<li>Replace official NJDOH or CDC surveillance, alerts or guidance.</li>"
        "<li>Make high-stakes decisions without checking with public health officials.</li></ul></div>"
        "<div class='card'><h4>Limits of the forecasts</h4><ul>"
        "<li>Forecasts are typically off by several cases a month; each forecast shows its typical error.</li>"
        "<li>The models learned from only five years of monthly data (2020–2024).</li>"
        "<li>The case counts are reported cases; their date basis (illness onset or report) is not stated, and "
        "some cases are never reported.</li>"
        "<li>Weather does not cause the disease by itself; the bacteria must be present in a water system.</li>"
        "</ul></div>"
        "<div class='card'><h4>Privacy, transparency and AI</h4><ul>"
        "<li>The app uses only statewide monthly totals: no names, addresses or other personal information.</li>"
        "<li>Nothing you enter on this page is stored, sent anywhere or used by the models.</li>"
        "<li>The models were trained once in advance and are shown with their test errors, so their accuracy can "
        "be checked.</li>"
        "<li>An AI assistant helped write the code; the team checked its outputs by reproducing results and "
        "testing every forecast against real data.</li></ul></div>"
        "</div>", unsafe_allow_html=True)

    st.markdown("<h3 class='sec'>Disclaimers</h3>", unsafe_allow_html=True)
    st.markdown(
        "- **Not medical advice.** Nothing in this app is a diagnosis, treatment recommendation or substitute for "
        "a healthcare provider. In an emergency, call 911.\n"
        "- **Not an official source.** This is an independent student project. It is not affiliated with, "
        "reviewed by or endorsed by the New Jersey Department of Health, the CDC or NOAA.\n"
        "- **No guarantee of accuracy.** Forecasts are estimates with known errors and may be wrong, especially "
        "for unusual months or outbreaks.\n"
        "- **External links.** Contact buttons open outside websites and phone numbers that this project does not "
        "control; check their information directly.\n"
        "- **Data.** Case counts were read from an NJDOH presentation chart and weather comes from NOAA; both may "
        "contain errors or later revisions.")
