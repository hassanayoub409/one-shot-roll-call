"""Page 1: enrolling students, one photo each."""
from pathlib import Path

import streamlit as st

from rollcall.draw import thumbnail
from rollcall.matching import Roster, who_is_it
from rollcall.paths import DEMO_DIR

from . import common as c


def load_demo_roster():
    demo = c.load_demo()
    r = Roster()
    for name, info in demo["roster"].items():
        face, enc, _, _ = c.face_of(c.file_bytes(DEMO_DIR / info["file"]))
        if face is not None:
            r.add(name, enc, thumbnail(face.crop))
    st.session_state.roster = r
    st.session_state.pop("attendance_overrides", None)


def enroll_form(roster):
    st.subheader("Add a student")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        name = st.text_input("Full name", placeholder="e.g. Ayesha Khan", key="enroll_name")
        source = st.segmented_control("Photo", ["Upload", "Camera"], default="Upload", key="enroll_source")
        if source == "Camera":
            photo = st.camera_input("Take a photo: face the camera, good light", key="enroll_cam")
        else:
            photo = st.file_uploader("A clear photo of the student's face", type=["jpg", "jpeg", "png", "webp"],
                                     key="enroll_upload")
    with right:
        if photo is None:
            st.markdown('<div class="rc-card"><b>One photo is enough.</b><br>The network turns a face into 128 numbers '
                        '(an <i>encoding</i>). Recognizing someone later means finding the closest encoding, so a '
                        'single good photo per student works: this is <b>one-shot learning</b>.<br><br>'
                        'Adding a second photo (different day, light or glasses) makes recognition more robust.'
                        '</div>', unsafe_allow_html=True)
            return
        face, enc, n, _ = c.face_of(photo.getvalue())
        if face is None:
            st.error("No face found in this photo. Try a brighter, front-facing picture.", icon=":material/error:")
            return
        a, b = st.columns([1, 1.3])
        a.image(face.crop, caption="What the network sees: 160×160, eyes level", width=170)
        with b:
            for note in c.quality_notes(face, n):
                st.warning(note, icon=":material/warning:")
            if len(roster):
                dist, who = who_is_it(enc, roster.encodings, c.threshold())
                if who and c.pretty_name(name or "") != who:
                    st.warning(f"This face is very close to **{who}** (distance {dist:.2f}), who is already enrolled. "
                               "Same person, or a look-alike?", icon=":material/group:")
            clean = c.pretty_name(name.strip()) if name else ""
            label = f"Add another photo of {clean}" if clean in roster else "Add to roster"
            if st.button(label, type="primary", disabled=not clean, icon=":material/person_add:"):
                roster.add(clean, enc, thumbnail(face.crop))
                st.toast(f"{clean} enrolled ({len(roster.thumbnails[clean])} photo(s))", icon="✅")
            if not clean:
                st.caption("Type the student's name to enable the button.")


def bulk_form(roster):
    with st.expander("Enroll a whole class at once (photos named after each student)", icon=":material/folder:"):
        st.markdown("Upload one photo per student, named like `Ayesha_Khan.jpg`. The file name becomes the name. "
                    "Several photos of one person can be named `Ayesha_Khan_1.jpg`, `Ayesha_Khan_2.jpg`.")
        files = st.file_uploader("Student photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                 key="bulk_upload")
        if files and st.button(f"Enroll {len(files)} photo(s)", icon=":material/group_add:"):
            added, failed = 0, []
            bar = st.progress(0.0)
            for k, f in enumerate(files):
                stem = Path(f.name).stem
                parts = stem.rsplit("_", 1)
                stem = parts[0] if len(parts) == 2 and parts[1].isdigit() else stem
                face, enc, _, _ = c.face_of(f.getvalue())
                if face is None:
                    failed.append(f.name)
                else:
                    roster.add(c.pretty_name(stem), enc, thumbnail(face.crop))
                    added += 1
                bar.progress((k + 1) / len(files))
            bar.empty()
            st.success(f"Enrolled {added} photo(s).")
            if failed:
                st.warning("No face found in: " + ", ".join(failed))


def gallery(roster):
    st.subheader(f"Class roster · {len(roster)} student{'s' if len(roster) != 1 else ''}")
    if not len(roster):
        st.caption("Nobody enrolled yet. Add students above, or load the demo class.")
        return
    cols_per_row = 6
    names = roster.names
    for start in range(0, len(names), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, name in zip(cols, names[start:start + cols_per_row]):
            with col:
                thumbs = roster.thumbnails[name]
                st.image(thumbs[0], width="stretch")
                st.markdown(f'<div class="rc-name">{name}</div><div class="rc-sub">{len(thumbs)} photo'
                            f'{"s" if len(thumbs) > 1 else ""}</div>', unsafe_allow_html=True)
                if st.button("Remove", key=f"rm_{name}", icon=":material/delete:", width="stretch",
                             type="tertiary"):
                    roster.remove(name)
                    st.rerun()


def render():
    c.hero("Class roster", "Enroll each student once with a single photo. Only a 128-number encoding and a small "
           "thumbnail are kept, in this browser session.", chip="Step 1 of 2")
    roster = c.roster()
    demo = c.load_demo()

    a, b, d, e = st.columns(4)
    if a.button("Load the demo class", icon=":material/school:", width="stretch", disabled=demo is None,
                help="12 public figures from the LFW dataset, one photo each"):
        with st.spinner("Encoding the demo class..."):
            load_demo_roster()
        st.rerun()
    b.download_button("Save roster file", data=roster.to_bytes() if len(roster) else b"", file_name="roster.npz",
                      icon=":material/download:", width="stretch", disabled=not len(roster),
                      help="Encodings and thumbnails only. Load it next time instead of enrolling again.")
    with d.popover("Open roster file", icon=":material/upload:", width="stretch"):
        up = st.file_uploader("roster.npz", type=["npz"], key="roster_file")
        if up is not None and st.button("Load this roster", type="primary"):
            try:
                st.session_state.roster = Roster.from_bytes(up.getvalue())
                st.rerun()
            except Exception:
                st.error("This file is not a roster saved by this app.")
    if e.button("Clear roster", icon=":material/restart_alt:", width="stretch", disabled=not len(roster)):
        st.session_state.roster = Roster()
        st.rerun()

    st.divider()
    enroll_form(roster)
    bulk_form(roster)
    st.divider()
    gallery(roster)
    if len(roster):
        st.page_link(st.session_state["pages"]["attendance"], label="Next: take attendance",
                     icon=":material/arrow_forward:")
