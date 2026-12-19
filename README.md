# Roll Call: one-shot face attendance

Take class attendance from a single photo of the room. Each student is enrolled once with **one photo** (one-shot learning); afterwards a pretrained **FaceNet** recognizes everyone in a class photo, flags faces that are not on the roster instead of guessing a name, and exports the attendance as CSV. An **ID check** mode confirms that a candidate at an exam-hall door is who they claim to be.

![Walkthrough: enroll a class from one photo each, take attendance from a class photo, check an ID, explore the threshold](assets/demo.gif)

*30-second walkthrough on the built-in demo class (pictures from LFW).*

## The problem

Calling names in a class of 60 takes about five minutes of every lecture, and sign-in sheets invite *proxy attendance* (signing for an absent friend). Face recognition can fix both, but only if it behaves sensibly in the real world:

- there is **one photo per student**, not hundreds, so a classifier cannot be trained per class;
- a class photo contains **many faces at once**, some of them small, tilted or partly turned;
- **visitors and unregistered students** are in the room, so "who is this?" must be allowed to answer *nobody*;
- a wrong match has a cost, so the **decision threshold** has to be chosen from evidence and the teacher must be able to correct the result.

## How it works

```
photo ─► YuNet face detector ─► rotate so the eyes are level ─► square crop, 160×160
      ─► FaceNet (Inception-ResNet-v1, 22.8 M parameters) ─► 128-number encoding (unit length)
      ─► L2 distance to every enrolled encoding ─► Hungarian assignment, refuse pairs above the threshold
```

## Results on LFW

Same pretrained network, different ways of feeding it. 10-fold accuracy on the 6,000 official LFW test pairs (the threshold is chosen on 9 folds and tested on the 10th):

| Pipeline | Accuracy |
|---|---|
| Course lab: whole picture, pixels / 255 | 69.8% ± 1.9 |
| Whole picture, per-image standardization | 78.2% ± 1.5 |
| Detected face crop, no rotation | 99.3% ± 0.4 |
| **Detected, aligned face crop, margin 0.2 (this app)** | **99.4% ± 0.4** |

- Cropping the face is the improvement that matters; rotating it upright adds little on LFW, whose faces are mostly upright. The 99.4% is in line with the ~99.2% published for this checkpoint.
- At the lab's fixed threshold of 0.7, its pipeline would refuse **79%** of genuine pairs. This app's Balanced threshold (1.09) accepts 4 strangers and refuses 10 genuine people in 1,000; Strict (1.01) accepts 1 stranger in 1,000.
- The crop margin was chosen among four values on the same LFW pairs, so the top line is very slightly optimistic.
- On the demo class photo, all 9 present students are recognized and both strangers rejected. One stranger (Naomi Watts) is within the threshold of Nicole Kidman, so the lab's `who_is_it`, which labels each face on its own, names her Nicole Kidman too; had Nicole Kidman been absent, she would have been marked present. Matching the whole photo at once gives that name to the real Nicole Kidman and flags the stranger.

The *How reliable is it?* page shows the distributions and an interactive threshold explorer.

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

`models/calibration.json` (the LFW measurements and thresholds) and `assets/demo/` (the demo class) are included. To reproduce them, run `python scripts/calibrate_lfw.py` and `python scripts/build_demo.py` (no training; about 40 minutes on a laptop CPU, LFW is downloaded and checksum-verified), or `notebooks/prepare_on_colab.ipynb` on Colab.

**Deploy on Streamlit Community Cloud:** pick Python 3.12 in the advanced settings, and set `app.py` as the entry point. The FaceNet weights are downloaded when the app first starts.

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
