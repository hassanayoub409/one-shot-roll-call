"""Roll Call: take class attendance from a photo with one-shot face recognition.

Run with:  streamlit run app.py
"""
import streamlit as st

from ui import about_page, attendance_page, common, insights_page, roster_page, verify_page

st.set_page_config(page_title="Roll Call · one-shot face attendance", page_icon="🎓", layout="wide")
common.style()
common.prepare_models()
with st.spinner("Loading the face recognition network..."):
    common.load_model()

pages = {
    "roster": st.Page(roster_page.render, title="Roster", icon=":material/group:", url_path="roster", default=True),
    "attendance": st.Page(attendance_page.render, title="Take attendance", icon=":material/how_to_reg:",
                          url_path="attendance"),
    "verify": st.Page(verify_page.render, title="ID check", icon=":material/badge:", url_path="id-check"),
    "insights": st.Page(insights_page.render, title="How reliable is it?", icon=":material/insights:",
                        url_path="reliability"),
    "about": st.Page(about_page.render, title="About", icon=":material/info:", url_path="about"),
}
st.session_state["pages"] = pages

# ?demo=1 in the URL starts with the demo class enrolled (handy for sharing a link that works right away)
if st.query_params.get("demo") == "1" and not len(common.roster()) and common.load_demo():
    with st.spinner("Enrolling the demo class..."):
        roster_page.load_demo_roster()

with st.sidebar:
    st.markdown("### Decision threshold")
    presets = common.presets()
    options = list(presets) + ["Custom"]
    preset = st.segmented_control("How strict?", options, default="Balanced", key="preset")
    if preset == "Custom":
        st.session_state.setdefault("custom_threshold", round(float(common.threshold()), 2))
        st.session_state.threshold = st.slider("Distance threshold", 0.3, 1.6, step=0.01, key="custom_threshold")
    elif preset:
        st.session_state.threshold = presets[preset]
        st.caption(common.PRESET_HELP[preset])
    st.metric("Current threshold", f"{common.threshold():.2f}",
              help="Two faces closer than this distance are taken to be the same person")
    if common.load_calibration() is None:
        st.warning("Provisional threshold: LFW calibration has not been run yet (see the README).")
    st.divider()
    roster = common.roster()
    st.markdown(f"**Roster:** {len(roster)} student{'s' if len(roster) != 1 else ''}")
    st.caption("Photos are processed in memory and never stored. The roster lives only in this browser session.")

st.navigation(list(pages.values()), position="top").run()
