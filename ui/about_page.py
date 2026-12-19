"""Page 5: privacy, limitations and credits."""
import streamlit as st

from . import common as c


def render():
    c.hero("About Roll Call", "One-shot face recognition for taking attendance, built on a pretrained FaceNet.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("The problem")
        st.markdown(
            "Calling names in a class of 60 takes five minutes of every lecture, and signing a sheet invites "
            "*proxy* attendance (signing for an absent friend). Roll Call takes attendance from a photo of the room: "
            "each student is enrolled once with **one photo**, and nobody has to queue in front of a scanner.\n\n"
            "Two problems from the course meet here:\n"
            "- **Face verification (1:1)**: *is this person who they claim to be?* (the ID check page)\n"
            "- **Face recognition (1:K)**: *who is this?* (attendance), with the important extra answer "
            "*nobody on the roster*."
        )
        st.subheader("Privacy")
        st.markdown(
            "- Photos are processed in memory and never saved. The roster keeps only 128 numbers and a 96×96 "
            "thumbnail per photo, in this browser session; it disappears when you close the tab unless you save "
            "the roster file yourself.\n"
            "- An encoding cannot be turned back into a photo, but it is still biometric data: get students' consent "
            "before enrolling them and follow your institution's rules.\n"
            "- Use it as an assistant, not a judge: the teacher can correct every result."
        )
    with right:
        st.subheader("Limitations")
        st.markdown(
            "- The network was trained in 2017 on MS-Celeb-1M (mostly celebrities). Accuracy is not equal across "
            "ages, skin tones and genders, and it is lower for children.\n"
            "- Small faces at the back of a big room carry little detail: take several photos.\n"
            "- Masks, sunglasses, strong profile views and heavy shadows reduce accuracy.\n"
            "- It cannot detect a printed photo held up to the camera (no liveness check), so the ID check should "
            "not be the only safeguard in a high-stakes exam.\n"
            "- The threshold is calibrated on LFW (news photos of adults), not on your classroom."
        )
        st.subheader("Credits")
        st.markdown(
            "- Concepts from the *Convolutional Neural Networks* course of the **Deep Learning Specialization** by "
            "DeepLearning.AI on Coursera (face recognition lab). This project is not affiliated with or endorsed by "
            "Coursera or DeepLearning.AI, and contains no course materials or datasets.\n"
            "- FaceNet: F. Schroff, D. Kalenichenko, J. Philbin (2015). Inception-ResNet-v1: C. Szegedy et al. (2016).\n"
            "- Pretrained weights: D. Sandberg's [facenet](https://github.com/davidsandberg/facenet) (MIT), Keras "
            "conversion by [keras-facenet](https://github.com/faustomorales/keras-facenet) (MIT).\n"
            "- Face detector: YuNet, [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT).\n"
            "- Benchmark and demo pictures: *Labeled Faces in the Wild*, G. B. Huang et al. (2007)."
        )
