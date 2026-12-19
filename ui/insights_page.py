"""Page 4: how the system works and how far it can be trusted."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rollcall.draw import AMBER, GREEN, RED
from rollcall.paths import DEMO_DIR

from . import common as c

INK, MUTED, GRID = "#2b2b2b", "#8a8a80", "rgba(0,0,0,0.08)"
VARIANT_LABELS = {
    "lab": "Course lab: whole picture, pixels / 255",
    "lab_prewhiten": "Whole picture, per-image standardization",
    "crop": "Detected face crop, no rotation",
}


def variant_label(v):
    return VARIANT_LABELS[v] if v in VARIANT_LABELS else f"Aligned face crop, margin {v.split('_m')[1]}"


def layout(fig, height=340, **kw):
    fig.update_layout(**{"height": height, "margin": dict(l=10, r=10, t=30, b=10), "paper_bgcolor": "rgba(0,0,0,0)",
                         "plot_bgcolor": "rgba(0,0,0,0)", "font": dict(color=INK), "hovermode": "x unified",
                         "legend": dict(orientation="h", y=1.12, x=0), **kw})
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def pipeline_steps():
    steps = [("1 · Find", "YuNet detector finds every face and 5 landmarks"),
             ("2 · Align", "Rotate so the eyes are level; square crop with a margin"),
             ("3 · Encode", "FaceNet (Inception-ResNet-v1, 22.8 M parameters) → 128 numbers"),
             ("4 · Compare", "Distance between encodings; below the threshold = same person"),
             ("5 · Decide", "Whole photo solved at once: each student matched at most once")]
    for col, (t, s) in zip(st.columns(len(steps)), steps):
        col.markdown(f'<div class="rc-step"><b>{t}</b><span>{s}</span></div>', unsafe_allow_html=True)


def lfw_section(cal):
    best = cal["pipeline"]["variant"]
    v = cal["variants"]
    st.subheader("Measured on a public benchmark: LFW")
    st.markdown(f"The pipeline was run on the **{cal['n_pairs']:,} official test pairs** of *Labeled Faces in the "
                "Wild* (half the pairs show the same person twice, half show two different people). "
                "Accuracy uses the standard 10-fold protocol: the threshold is picked on 9 folds and tested on the 10th.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy, this app", f"{v[best]['accuracy']:.1%}",
              delta=f"{(v[best]['accuracy'] - v['lab']['accuracy']) * 100:+.1f} points vs the lab pipeline")
    m2.metric("Accuracy, course lab pipeline", f"{v['lab']['accuracy']:.1%}")
    m3.metric("Balanced threshold", f"{cal['threshold']:.2f}", help="The lab used a fixed 0.7")
    lab = cal["lab_reference"]
    m4.metric("Lab's 0.7 threshold rejects", f"{lab['frr']:.0%}", help="Share of genuine pairs refused by the lab "
              "pipeline at its fixed threshold of 0.7: too strict for faces from the wild")

    order = sorted(v, key=lambda k: v[k]["accuracy"])
    fig = go.Figure(go.Bar(
        y=[variant_label(k) for k in order], x=[v[k]["accuracy"] * 100 for k in order], orientation="h",
        marker=dict(color=[GREEN if k == best else "#c9c9bf" for k in order], cornerradius=4),
        text=[f"{v[k]['accuracy']:.1%}" for k in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>accuracy %{x:.2f}%<extra></extra>"))
    lo = min(v[k]["accuracy"] for k in v) * 100
    layout(fig, height=300, hovermode="closest", showlegend=False)
    fig.update_layout(margin=dict(l=10, r=60, t=30, b=10))  # room for the labels right of the bars
    fig.update_xaxes(range=[max(lo - 5, 0), 100.5], title="10-fold accuracy on LFW (%)")
    st.markdown("**What each improvement is worth** (green = the pipeline this app uses)")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame([{"Pipeline": variant_label(k), "Accuracy": f"{v[k]['accuracy']:.2%}",
                                    "± (folds)": f"{v[k]['accuracy_std']:.2%}", "Best threshold": v[k]["threshold"]}
                                   for k in reversed(order)]), hide_index=True, width="stretch")
    if cal.get("detector_missed"):
        st.caption(f"The detector found no face in {cal['detector_missed']} of {cal['n_pictures']:,} LFW pictures; "
                   "for those the central region was used.")


def threshold_explorer(cal):
    st.subheader("Choosing the threshold is a trade-off")
    h, curve = cal["histogram"], cal["curve"]
    grid = np.array(curve["threshold"])
    current = float(round(c.threshold(), 2))
    if st.session_state.get("explore_for") != current:  # follow the app's threshold when it changes elsewhere
        st.session_state.explore_thr = current
        st.session_state.explore_for = current
    thr = st.slider("Threshold", float(grid[0]), float(grid[-1]), step=0.01, key="explore_thr")
    i = int(np.argmin(np.abs(grid - thr)))
    far, frr = curve["far"][i], curve["frr"][i]

    left, right = st.columns(2)
    with left:
        centers = (np.array(h["bins"][:-1]) + np.array(h["bins"][1:])) / 2
        fig = go.Figure()
        fig.add_bar(x=centers, y=h["same"], name="Same person", marker=dict(color=GREEN, line=dict(width=0)),
                    hovertemplate="distance %{x:.2f}: %{y} pairs<extra>Same person</extra>")
        fig.add_bar(x=centers, y=h["different"], name="Different people",
                    marker=dict(color=RED, pattern=dict(shape="/", fgcolor="white", size=6, fillmode="overlay"), line=dict(width=0)),
                    hovertemplate="distance %{x:.2f}: %{y} pairs<extra>Different people</extra>")
        fig.add_vline(x=thr, line=dict(color=AMBER, width=3))
        fig.add_annotation(x=thr, y=1.02, yref="paper", text=f"threshold {thr:.2f}", showarrow=False,
                           font=dict(color=INK), bgcolor="rgba(255,209,106,.9)")
        layout(fig, barmode="overlay", bargap=0.06, hovermode="closest")
        fig.update_traces(opacity=0.85)
        fig.update_xaxes(title="Distance between the two encodings")
        fig.update_yaxes(title="LFW pairs")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Pairs left of the line are accepted as the same person.")
    with right:
        fig = go.Figure()
        fig.add_scatter(x=grid, y=np.array(curve["far"]) * 100, name="Strangers accepted (FAR)",
                        line=dict(color=RED, width=2))
        fig.add_scatter(x=grid, y=np.array(curve["frr"]) * 100, name="Genuine people refused (FRR)",
                        line=dict(color=GREEN, width=2, dash="dash"))
        fig.add_vline(x=thr, line=dict(color=AMBER, width=3))
        layout(fig)
        fig.update_xaxes(title="Threshold")
        fig.update_yaxes(title="% of pairs", range=[0, 100])
        fig.update_traces(hovertemplate="%{y:.1f}%")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Raising the threshold lets more strangers in; lowering it refuses more genuine people.")

    a, b = st.columns(2)
    a.metric("Strangers accepted", f"{far * 1000:.0f} in 1,000", help="False accept rate on LFW pairs of different people")
    b.metric("Genuine people refused", f"{frr * 1000:.0f} in 1,000", help="False reject rate on LFW same-person pairs")
    def use(value=thr):
        st.session_state.update(threshold=value, custom_threshold=value, preset="Custom")

    if abs(thr - c.threshold()) > 1e-6:
        st.button(f"Use {thr:.2f} in the app", icon=":material/tune:", on_click=use)


def roster_map(roster):
    st.subheader("Your roster as the network sees it")
    if len(roster) < 3:
        st.caption("Enroll at least three people to see the map.")
        return
    names, X = [], []
    for n in roster.names:
        for e in roster.encodings[n]:
            names.append(n)
            X.append(e)
    X = np.array(X)
    Xc = X - X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ vt[:2].T
    fig = go.Figure(go.Scatter(x=P[:, 0], y=P[:, 1], mode="markers+text", text=names, textposition="top center",
                               marker=dict(size=12, color=GREEN, line=dict(color="white", width=2)),
                               hovertemplate="%{text}<extra></extra>"))
    layout(fig, height=380, hovermode="closest", showlegend=False)
    fig.update_xaxes(showticklabels=False, title="")
    fig.update_yaxes(showticklabels=False, title="", scaleanchor="x")
    left, right = st.columns([1.6, 1])
    left.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("Each dot is one enrolment photo: its 128 numbers squeezed onto 2 axes (PCA), so distances are "
                    "only approximate. **The closer two people are, the easier they are to confuse.**")
        people = roster.names
        pairs = []
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                A, B = roster.encodings[people[i]], roster.encodings[people[j]]
                pairs.append((float(np.linalg.norm(A[:, None] - B[None], axis=-1).min()), people[i], people[j]))
        pairs.sort()
        st.markdown("**Most similar pairs on your roster**")
        for d, a, b in pairs[:3]:
            flag = " ⚠️ below the threshold" if d < c.threshold() else ""
            st.markdown(f"- {a} & {b}: distance **{d:.2f}**{flag}")
        if pairs and pairs[0][0] < c.threshold():
            st.warning("Two enrolled people are closer than the threshold. Twins or look-alikes? Add more photos of "
                       "both, or check them by hand.", icon=":material/group:")


def face_pool(roster):
    """Every face the app can offer for the triplet playground, with who it really is."""
    pool = []
    for n in roster.names:
        for k, (e, t) in enumerate(zip(roster.encodings[n], roster.thumbnails[n])):
            pool.append((f"{n} · enrolment photo {k + 1}", n, e, t))
    demo = c.load_demo()
    if demo:
        a = c.analyze_photo(c.file_bytes(DEMO_DIR / demo["group_photo"]["file"]))
        for f, e, who in zip(a.faces, a.encodings, c.demo_truth(a.faces, demo)):
            if who and who != "background":
                pool.append((f"{who} · class photo", who, e, f.crop))
    return pool


def triplet_playground(roster):
    from rollcall.losses import triplet_loss  # imported here: TensorFlow is already loaded by the model

    st.subheader("Where the encodings come from: the triplet loss")
    st.markdown("FaceNet was trained on millions of faces with the **triplet loss**: for an *anchor* face, a "
                "*positive* (same person) must end up closer than a *negative* (someone else) by at least a margin α:")
    st.latex(r"\mathcal{L} = \max\big(\lVert f(A)-f(P)\rVert^2 - \lVert f(A)-f(N)\rVert^2 + \alpha,\; 0\big)")
    pool = face_pool(roster)
    if len({p[1] for p in pool}) < 2 or len(pool) < 3:
        st.caption("Enroll a few people (two photos of one of them), or load the demo class, to try it on real faces.")
        return
    labels = [p[0] for p in pool]
    by_label = {p[0]: p for p in pool}
    # default: an anchor with a second photo of the same person, and the hardest negative
    anchor_i = next((i for i, p in enumerate(pool) if sum(q[1] == p[1] for q in pool) > 1), 0)
    pos_i = next((i for i, p in enumerate(pool) if p[1] == pool[anchor_i][1] and i != anchor_i), 1)
    negs = [i for i, p in enumerate(pool) if p[1] != pool[anchor_i][1]]
    neg_i = min(negs, key=lambda i: np.linalg.norm(pool[i][2] - pool[anchor_i][2]))

    cols = st.columns([1, 1, 1, 1.3])
    picks = []
    for col, role, default in zip(cols, ["Anchor", "Positive", "Negative"], [anchor_i, pos_i, neg_i]):
        with col:
            lab = st.selectbox(role, labels, index=default, key=f"tri_{role}")
            picks.append(by_label[lab])
            st.image(picks[-1][3], width=120)
    with cols[3]:
        alpha = st.slider("Margin α", 0.0, 1.0, 0.2, 0.05, key="tri_alpha")
        A, P, N = (np.array(p[2], np.float32)[None] for p in picks)
        loss = float(triplet_loss(None, (A, P, N), alpha))
        dap, dan = float(np.sum((A - P) ** 2)), float(np.sum((A - N) ** 2))
        st.metric("‖f(A) − f(P)‖²", f"{dap:.2f}")
        st.metric("‖f(A) − f(N)‖²", f"{dan:.2f}")
        st.metric("Triplet loss", f"{loss:.3f}")
    if picks[0][1] != picks[1][1] or picks[0][1] == picks[2][1]:
        st.caption("For a proper triplet, the positive must be the anchor's person and the negative someone else.")
    elif loss == 0:
        st.success("Loss 0: the negative is already further away than the positive by more than α. Training would "
                   "learn nothing from this *easy* triplet, which is why FaceNet searches for hard ones.")
    else:
        st.warning(f"Loss {loss:.3f}: this is a *hard* triplet. During training, the gradient would pull the positive "
                   "closer and push the negative away.")
    st.caption("Computed with the lab's `triplet_loss` on the real encodings (squared distances between unit-length "
               "encodings range from 0 to 4).")


def render():
    c.hero("How reliable is it?", "What happens between the photo and the answer, how accurate it is on a public "
           "benchmark, and how to choose the threshold.")
    pipeline_steps()
    st.divider()
    cal = c.load_calibration()
    if cal:
        lfw_section(cal)
        st.divider()
        threshold_explorer(cal)
    else:
        st.warning("The LFW measurements have not been run yet, so the app uses a provisional threshold. Run "
                   "`notebooks/prepare_on_colab.ipynb` and copy `calibration.json` into `models/`.",
                   icon=":material/science:")
    st.divider()
    roster_map(c.roster())
    st.divider()
    triplet_playground(c.roster())
