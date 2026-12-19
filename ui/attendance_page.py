"""Page 2: attendance from one or more photos of the class."""
import datetime as dt
import hashlib
import io

import pandas as pd
import streamlit as st
from PIL import Image

from rollcall.draw import STATUS_COLORS, annotate, thumbnail
from rollcall.matching import match_group
from rollcall.paths import DEMO_DIR

from . import common as c


def collect_photos():
    demo = c.load_demo()
    options = ["Upload photos", "Camera"] + (["Demo class photo"] if demo else [])
    source = st.segmented_control("Class photo", options, default=options[-1] if demo else options[0],
                                  key="att_source")
    if source == "Camera":
        shot = st.camera_input("Point the camera at the class", key="att_cam")
        return [("Camera", shot.getvalue())] if shot else [], False
    if source == "Demo class photo":
        st.caption("A collage of LFW pictures that are **different** from the enrolment photos. "
                   "Three enrolled people are absent and two strangers are in the photo.")
        return [("Demo class photo", c.file_bytes(DEMO_DIR / demo["group_photo"]["file"]))], True
    files = st.file_uploader("One or more photos of the class (large rooms: one photo per half of the room)",
                             type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="att_upload")
    return [(f.name, f.getvalue()) for f in files or []], False


def merge(results, names):
    """Best evidence per student over all photos."""
    best = {}
    for k, (_, a, matches) in enumerate(results):
        for face, m in zip(a.faces, matches):
            if m.name and (m.name not in best or m.dist < best[m.name]["dist"]):
                best[m.name] = {"dist": m.dist, "status": m.status, "crop": face.crop, "photo": k}
    return {n: best.get(n) for n in names}


def unknown_faces(results, roster):
    unknowns = [(k, face, m) for k, (_, a, matches) in enumerate(results)
                for face, m in zip(a.faces, matches) if m.name is None]
    if not unknowns:
        return
    st.subheader(f"Faces not on the roster · {len(unknowns)}")
    st.caption("A visitor, a student from another section, or an enrolled student whose photo is too different. "
               "You can enroll a face directly from here.")
    cols = st.columns(6)
    for i, (k, face, m) in enumerate(unknowns):
        with cols[i % 6]:
            st.image(face.crop, width="stretch")
            st.markdown(f'<div class="rc-sub">closest: {m.closest or "—"}<br>distance {m.dist:.2f}</div>',
                        unsafe_allow_html=True)
            with st.popover("Enroll", icon=":material/person_add:", width="stretch"):
                name = st.text_input("Name", key=f"unk_name_{k}_{i}")
                if st.button("Add to roster", key=f"unk_add_{k}_{i}", disabled=not name.strip(), type="primary"):
                    a = results[k][1]
                    j = next(j for j, f in enumerate(a.faces) if f is face)
                    roster.add(c.pretty_name(name.strip()), a.encodings[j], thumbnail(face.crop))
                    st.rerun()


def demo_score(results, demo):
    """Scores the demo photo against the known answer: students named, strangers and background faces rejected."""
    truth = demo["group_photo"]
    _, a, matches = results[0]
    who = c.demo_truth(a.faces, demo)
    expected = {p["name"] for p in truth["people"]}
    seen = {w for w in who if w and w != "background"}
    n_background = who.count("background")
    right = sum((m.name == w) if w in truth["present"] else (m.name is None) for m, w in zip(matches, who) if w)
    total = len(expected) + n_background
    if seen != expected:
        st.info(f"Demo check: {len(seen)} of the {len(expected)} people in the photo were detected.")
    extra = f", {n_background} face{'s' if n_background > 1 else ''} in the background to ignore" if n_background else ""
    getattr(st, "success" if right == total else "warning")(
        f"**Demo check:** {right} of {total} faces handled correctly "
        f"({len(truth['present'])} students to recognize, {len(truth['strangers'])} strangers to reject{extra}; "
        f"{len(truth['absent'])} enrolled students are absent).", icon=":material/fact_check:")


def render():
    c.hero("Take attendance", "Photograph the class. Every face is compared with the roster at once, each student "
           "can be matched only once, and faces that match nobody are flagged instead of guessed.",
           chip="Step 2 of 2")
    roster = c.roster()
    if not len(roster):
        st.info("The roster is empty. Enroll students first, or load the demo class.", icon=":material/group:")
        st.page_link(st.session_state["pages"]["roster"], label="Go to the roster", icon=":material/arrow_back:")
        return

    left, right = st.columns([2, 1])
    with right:
        session = st.text_input("Class / session", value="Lecture", key="att_session")
        date = st.date_input("Date", value=dt.date.today(), key="att_date")
    with left:
        photos, is_demo = collect_photos()
    with st.expander("Tips for photographing a whole classroom", icon=":material/lightbulb:"):
        st.markdown("- Stand at the front and ask everyone to look up for a second.\n"
                    "- Faces should be at least about **60 pixels wide** in the photo. In a large room, take one photo "
                    "of each half; all photos are combined.\n"
                    "- Avoid strong light behind the students (windows).")
    if not photos:
        return

    thr = c.threshold()
    with st.spinner("Finding and recognizing faces..."):
        results = []
        for label, data in photos:
            a = c.analyze_photo(data)
            results.append((label, a, match_group(a.encodings, roster.encodings, thr)))

    st.divider()
    c.legend()
    tabs = st.tabs([f"{label} · {len(a.faces)} faces" for label, a, _ in results]) if len(results) > 1 else [st.container()]
    for tab, (label, a, matches) in zip(tabs, results):
        with tab:
            names = [m.name if m.name else "?" for m in matches]
            colors = [STATUS_COLORS[m.status] for m in matches]
            st.image(annotate(a.rgb, a.faces, names, colors), width="stretch")
            if not a.faces:
                st.warning("No faces found in this photo.")
            small = [f for f in a.faces if f.size < 60]
            if small:
                st.caption(f"{len(small)} face(s) are smaller than 60 px; their results are less reliable.")
    if is_demo:
        demo_score(results, c.load_demo())

    best = merge(results, roster.names)
    n_unknown = sum(m.name is None for _, _, ms in results for m in ms)
    n_check = sum(1 for v in best.values() if v and v["status"] == "check")
    rows = []
    for name, ev in best.items():
        if ev is None:
            evidence = "Not seen in the photo(s)"
        elif ev["status"] == "check":
            evidence = f"Recognized, close to the threshold (distance {ev['dist']:.2f}): please check"
        else:
            evidence = f"Recognized (distance {ev['dist']:.2f})"
        rows.append({"Enrolled": c.data_uri(roster.thumbnails[name][0], 64),
                     "In the photo": c.data_uri(ev["crop"], 64) if ev else None,
                     "Student": name, "Present": ev is not None, "Evidence": evidence,
                     "_order": 0 if ev and ev["status"] == "check" else 1 if ev else 2})
    df = pd.DataFrame(rows).sort_values(["_order", "Student"]).drop(columns="_order").reset_index(drop=True)

    st.subheader("Attendance")
    key = "att_editor_" + hashlib.md5(b"".join(d for _, d in photos) + f"{thr}{len(roster)}".encode()).hexdigest()
    m1, m2, m3, m4 = st.columns(4)
    edited = st.data_editor(
        df, key=key, hide_index=True, width="stretch", disabled=["Enrolled", "In the photo", "Student", "Evidence"],
        column_config={
            "Enrolled": st.column_config.ImageColumn("Enrolled", width="small"),
            "In the photo": st.column_config.ImageColumn("In the photo", width="small"),
            "Present": st.column_config.CheckboxColumn("Present", help="Tick or untick to correct the result"),
            "Evidence": st.column_config.TextColumn("Evidence", width="large"),
        })
    present = int(edited["Present"].sum())
    manual = int((edited["Present"] != df["Present"]).sum())
    m1.metric("Present", f"{present} / {len(edited)}")
    m2.metric("Absent", len(edited) - present)
    m3.metric("Faces not on the roster", n_unknown)
    m4.metric("To double-check", n_check, help="Recognized, but the distance is close to the threshold")
    if manual:
        st.caption(f"{manual} result(s) corrected by hand.")

    out = edited[["Student", "Present"]].copy()
    out["Status"] = out["Present"].map({True: "Present", False: "Absent"})
    out["Marked by"] = ["teacher" if a != b else "camera" for a, b in zip(edited["Present"], df["Present"])]
    out["Evidence"] = edited["Evidence"]
    out.insert(0, "Date", date.isoformat())
    out.insert(0, "Session", session)
    csv = out.drop(columns="Present").to_csv(index=False).encode()
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download attendance (CSV)", csv, file_name=f"attendance_{session}_{date}.csv".replace(" ", "_"),
                       mime="text/csv", icon=":material/download:", type="primary", width="stretch")
    buf = io.BytesIO()
    label, a, matches = results[0]
    Image.fromarray(annotate(a.rgb, a.faces, [m.name or "?" for m in matches],
                             [STATUS_COLORS[m.status] for m in matches])).save(buf, format="JPEG", quality=90)
    d2.download_button("Download marked photo", buf.getvalue(), file_name="marked_photo.jpg", mime="image/jpeg",
                       icon=":material/image:", width="stretch")

    st.divider()
    unknown_faces(results, roster)
