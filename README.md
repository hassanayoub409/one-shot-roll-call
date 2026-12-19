# Roll Call: one-shot face attendance

Take class attendance from a single photo of the room. Each student is enrolled once with **one photo** (one-shot learning); afterwards a pretrained **FaceNet** recognizes everyone in a class photo, flags faces that are not on the roster instead of guessing a name, and exports the attendance as CSV. An **ID check** mode confirms that a candidate at an exam-hall door is who they claim to be.

<!-- After running the Colab notebook, add a screenshot: assets/screenshot.png -->

## The problem

Calling names in a class of 60 takes about five minutes of every lecture, and sign-in sheets invite *proxy attendance* (signing for an absent friend). Face recognition can fix both, but only if it behaves sensibly in the real world:

- there is **one photo per student**, not hundreds, so a classifier cannot be trained per class;
- a class photo contains **many faces at once**, some of them small, tilted or partly turned;
- **visitors and unregistered students** are in the room, so "who is this?" must be allowed to answer *nobody*;
- a wrong match has a cost, so the **decision threshold** has to be chosen from evidence and the teacher must be able to correct the result.

## What's in the app

| Page | What it does |
|---|---|
| **Roster** | Enroll students from an upload, the webcam, or a whole folder of `Firstname_Lastname.jpg` photos. Shows the aligned 160×160 crop the network sees, warns about small or blurry faces and about a new face that looks like someone already enrolled. Save / reopen the roster as a small file (encodings + thumbnails, no photos). |
| **Take attendance** | One or more photos of the class (one per half of a large room). Every face is boxed: green = recognized, amber = recognized but close to the threshold, red = not on the roster. Review table with enrolled vs. captured faces, tick boxes to correct mistakes, CSV and marked-photo download, enroll an unknown face straight from the photo. |
| **ID check** | 1:1 verification: the candidate states a name, the camera confirms or rejects it with a distance gauge. It also checks the rest of the roster, so an impostor using a friend's name is often shown to look more like *themselves*. |
| **How reliable is it?** | The pipeline, measured accuracy on the public LFW benchmark (the course-lab pipeline vs. each improvement), an interactive threshold explorer with false-accept / false-reject rates, a map of your roster's encodings with a look-alike warning, and a triplet-loss playground on real faces. |

A demo class (12 public figures from LFW, a class photo with three of them absent and two strangers present, and four ID-check cases) lets anyone try everything without photos of their own. Opening the app with `?demo=1` in the URL enrolls the demo class automatically.

## How it works

```
photo ─► YuNet face detector ─► rotate so the eyes are level ─► square crop, 160×160
      ─► FaceNet (Inception-ResNet-v1, 22.8 M parameters) ─► 128-number encoding (unit length)
      ─► L2 distance to every enrolled encoding ─► Hungarian assignment, refuse pairs above the threshold
```

## Results on LFW

<!-- Filled from models/calibration.json after running notebooks/prepare_on_colab.ipynb -->
The *How reliable is it?* page shows the full numbers. Summary (10-fold accuracy on the 6,000 official LFW test pairs):

| Pipeline | Accuracy |
|---|---|
| Course lab: whole picture, pixels / 255 | *run the notebook* |
| Whole picture, per-image standardization | |
| Detected face crop | |
| Detected, aligned face crop (this app) | |

## Get it running

Requires Python 3.10 to 3.12.

```bash
git clone https://github.com/hassanayoub409/one-shot-roll-call.git
cd one-shot-roll-call
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py                   # optional: the app also downloads on first start (~90 MB)
streamlit run app.py
```

The app works right away with your own photos. Two extras come from a one-off run on Google Colab (no training, about 15 minutes):

1. Open `notebooks/prepare_on_colab.ipynb` in Colab (a T4 GPU makes it faster) and run the cells. It measures the pipeline on LFW and builds the demo class.
2. Unzip the downloaded `roll_call_outputs.zip` in the project folder. It adds `models/calibration.json` (thresholds and the reliability page) and `assets/demo/` (the demo class).

Without `calibration.json` the app uses a provisional threshold and says so.

**Deploy on Streamlit Community Cloud:** commit `models/calibration.json` and `assets/demo/`, pick Python 3.12 in the advanced settings, and set `app.py` as the entry point. The FaceNet weights are downloaded when the app first starts.

**Tests:** `pip install -r requirements-dev.txt && python -m pytest -q`

### Version notes

- TensorFlow 2.16.2 is pinned because it is the last release with wheels for Intel Macs; OpenCV 4.10 likewise is the newest with wheels for macOS 12 (Intel).
- `starlette<1` is pinned: with Starlette 1.x, Streamlit 1.60's server fails to serve images.

## Optional: fine-tuning with the triplet loss

`scripts/finetune_triplet.py` adapts the last Inception-ResNet block to your own faces (one folder per person) with the triplet loss and online semi-hard mining from the FaceNet paper, and reports verification accuracy on held-out *people* before and after. It is not needed for the app and was only checked on synthetic data (`--fake-data`). Use the result with `ROLLCALL_WEIGHTS=models/facenet_finetuned.h5 streamlit run app.py`.

## Project structure

```
app.py                          # Streamlit entry point: theme, threshold setting, navigation
ui/                             # One module per page + shared helpers (common.py)
rollcall/
  facenet.py                    # Inception-ResNet-v1, weight loading, preprocessing, encodings
  faces.py                      # YuNet detection, eye alignment, cropping
  matching.py                   # verify, who_is_it, one-to-one group matching, Roster
  losses.py                     # Triplet loss (lab) and batch semi-hard triplet loss
  calibration.py                # FAR / FRR, 10-fold accuracy, operating points
  lfw.py, models.py, draw.py, paths.py
scripts/
  download_models.py            # Fetch weights + detector, verify checksums
  calibrate_lfw.py              # LFW measurement -> models/calibration.json
  build_demo.py                 # LFW demo class -> assets/demo/
  finetune_triplet.py           # Optional fine-tuning
notebooks/prepare_on_colab.ipynb
models/                         # Downloaded weights (git-ignored), YuNet detector, calibration.json
assets/demo/                    # Demo class (from the notebook)
tests/                          # python -m pytest -q
```

## Privacy and responsible use

- Photos are processed in memory and never written to disk. The roster keeps only 128 numbers and a 96×96 thumbnail per photo, in the browser session, until you save it yourself.
- Encodings are still biometric data. Get students' consent and follow your institution's rules; never commit real students' photos or roster files (`data/` and `*.npz` are git-ignored).
- The teacher can correct every result; the app is an assistant, not a judge.

## Limitations

- The network was trained in 2017 on MS-Celeb-1M (mostly adult celebrities). Accuracy is not equal across ages, skin tones and genders, and is lower for children.
- Faces narrower than about 60 pixels, masks, sunglasses, profile views and strong backlight reduce accuracy.
- No liveness detection: a printed photo can fool the ID check, so it should not be the only safeguard in a high-stakes exam.
- Thresholds are calibrated on LFW (news photos), not on your classroom; the demo "class photo" is a collage, not a real room.

## Data and acknowledgments

- The concepts were learned in the *Convolutional Neural Networks* course of the **Deep Learning Specialization** by DeepLearning.AI on Coursera (face recognition programming assignment). All rights to the course materials remain with DeepLearning.AI and Coursera. This repository contains no course materials or datasets, and is not affiliated with or endorsed by Coursera or DeepLearning.AI.
- F. Schroff, D. Kalenichenko, J. Philbin (2015), *FaceNet: A Unified Embedding for Face Recognition and Clustering*.
- C. Szegedy, S. Ioffe, V. Vanhoucke, A. Alemi (2016), *Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning*.
- Pretrained weights: D. Sandberg, [facenet](https://github.com/davidsandberg/facenet) (MIT); Keras conversion: F. Morales, [keras-facenet](https://github.com/faustomorales/keras-facenet) (MIT).
- Face detector: YuNet, [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT), W. Wu, H. Peng, S. Yu (2023).
- G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller (2007), *Labeled Faces in the Wild*. Used for the benchmark and the demo pictures; copyright of the pictures remains with their photographers.

## License

Code: MIT, see [LICENSE](LICENSE). Third-party models and pictures keep their own licenses (listed in the LICENSE file).
