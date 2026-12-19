"""Page 3: one-to-one identity check (exam hall, lab entry)."""
import plotly.graph_objects as go
import streamlit as st

from rollcall.draw import AMBER, GREEN, RED, YELLOW
from rollcall.matching import verify, who_is_it
from rollcall.paths import DEMO_DIR

from . import common as c


def gauge(dist, thr):
    top = max(1.6, dist + 0.1)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=dist, number={"valueformat": ".2f", "font": {"size": 34}},
        gauge={"shape": "bullet", "axis": {"range": [0, top]},
               "bar": {"color": "#2b2b2b", "thickness": 0.35},
               "steps": [{"range": [0, max(thr - 0.05, 0)], "color": GREEN},
                         {"range": [max(thr - 0.05, 0), thr], "color": YELLOW},
                         {"range": [thr, top], "color": RED}],
               "threshold": {"line": {"color": AMBER, "width": 4}, "thickness": 0.9, "value": thr}}))
    fig.update_layout(height=100, margin=dict(l=10, r=30, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render():
    c.hero("Identity check", "Is this person who they say they are? Useful at an exam hall door or a lab entrance: "
           "the candidate states a name (or shows a card) and the camera confirms it.", chip="1 : 1 verification")
    roster = c.roster()
    if not len(roster):
        st.info("The roster is empty. Enroll students first, or load the demo class.", icon=":material/group:")
        st.page_link(st.session_state["pages"]["roster"], label="Go to the roster", icon=":material/arrow_back:")
        return

    demo = c.load_demo()
    demo_ok = demo is not None and all(ch["claimed"] in roster for ch in demo["checks"])
    options = ["Camera", "Upload"] + (["Demo cases"] if demo_ok else [])
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        source = st.segmented_control("Photo", options, default=options[-1], key="ver_source")
        truth = None
        if source == "Demo cases":
            k = st.radio("Case", range(len(demo["checks"])), horizontal=True, key="ver_case",
                         format_func=lambda i: f"Candidate {i + 1}")
            case = demo["checks"][k]
            claimed = case["claimed"]
            st.markdown(f"Candidate {k + 1} says: **“I am {claimed}.”**")
            photo_bytes, truth = c.file_bytes(DEMO_DIR / case["file"]), case
        else:
            claimed = st.selectbox("The candidate says they are", roster.names, key="ver_claimed")
            photo = (st.camera_input("Photo of the candidate", key="ver_cam") if source == "Camera"
                     else st.file_uploader("Photo of the candidate", type=["jpg", "jpeg", "png", "webp"],
                                           key="ver_upload"))
            photo_bytes = photo.getvalue() if photo else None

    with right:
        if photo_bytes is None:
            st.markdown('<div class="rc-card"><b>How the decision is made</b><br>Both faces are turned into 128-number '
                        'encodings. If the distance between them is below the threshold, they are taken to be the '
                        'same person. The app also checks the rest of the roster: an impostor using a friend\'s '
                        'name often looks more like <i>themselves</i> (if enrolled) than like the friend.</div>',
                        unsafe_allow_html=True)
            return
        face, enc, n, _ = c.face_of(photo_bytes)
        if face is None:
            st.error("No face found in this photo.", icon=":material/error:")
            return
        thr = c.threshold()
        dist, accepted = verify(enc, claimed, roster.encodings, thr)
        best_dist, best_who = who_is_it(enc, roster.encodings, thr)
        if accepted and dist > thr - 0.05:
            c.verdict("warn", "Probably " + claimed, "The faces match, but only just. Check the ID card by hand.")
        elif accepted:
            c.verdict("ok", f"Confirmed: {claimed}", "The face matches the enrolled photo.")
        else:
            c.verdict("bad", f"Not {claimed}", "The face does not match the enrolled photo. Check the ID by hand.")
        st.plotly_chart(gauge(dist, thr), width="stretch", config={"displayModeBar": False})
        st.caption(f"Distance between the two faces: {dist:.2f}. The amber line is the threshold ({thr:.2f}); "
                   "green = same person, red = different people.")

        a, b = st.columns(2)
        a.image(roster.thumbnails[claimed][0], caption=f"Enrolled: {claimed}", width="stretch")
        b.image(face.crop, caption="Candidate (aligned crop)", width="stretch")
        if best_who and best_who != claimed:
            st.warning(f"This face is closest to **{best_who}** (distance {best_dist:.2f}), not {claimed}.",
                       icon=":material/person_search:")
        elif not accepted and best_who is None:
            st.caption("The face does not match anyone else on the roster either.")
        for note in c.quality_notes(face, n):
            st.caption("⚠️ " + note)
        if truth is not None:
            correct = accepted == truth["genuine"]
            who = "really is" if truth["genuine"] else f"is actually {truth['truth']}, not"
            (st.success if correct else st.error)(
                f"Demo answer: the candidate {who} {claimed}. The check was {'right' if correct else 'wrong'}.",
                icon=":material/fact_check:")
