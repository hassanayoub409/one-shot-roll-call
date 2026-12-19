"""Builds the app's demo class from LFW pictures and writes it to assets/demo/.

  roster/<Name>.jpg     one enrolment picture per person (one-shot)
  group_photo.jpg       a "class photo" collage made from *other* pictures: some people absent, two strangers
  checks/*.jpg          ID-check cases: a genuine person, an impostor using someone else's name
  manifest.json         who is who, so the app can score itself

  python scripts/build_demo.py                        # downloads LFW (checksum verified)
  python scripts/build_demo.py --lfw-dir path/to/lfw  # use a folder you already have
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rollcall import lfw  # noqa: E402
from rollcall.faces import detect, load_rgb  # noqa: E402
from rollcall.paths import DEMO_DIR  # noqa: E402

# Varied public figures with many LFW pictures each (a different enrolment and group-photo picture is needed).
CLASS = ["Serena_Williams", "Junichiro_Koizumi", "Gloria_Macapagal_Arroyo", "Luiz_Inacio_Lula_da_Silva",
         "Kofi_Annan", "Nicole_Kidman", "Hugo_Chavez", "Megawati_Sukarnoputri", "Lleyton_Hewitt",
         "Jennifer_Lopez", "Atal_Bihari_Vajpayee", "Amelie_Mauresmo"]
ABSENT = ["Hugo_Chavez", "Jennifer_Lopez", "Atal_Bihari_Vajpayee"]
STRANGERS = ["Naomi_Watts", "Pervez_Musharraf"]
YELLOW, AMBER = (255, 209, 106), (245, 181, 46)


def pretty(name):
    return name.replace("_", " ")


def tile(path, size, rng):
    """Central part of an LFW picture (the face and shoulders), slightly varied in size."""
    img = Image.open(path).convert("RGB")
    c = int(rng.integers(150, 185))
    o = (250 - c) // 2
    return img.crop((o, o - 10, o + c, o - 10 + c)).resize((size, size), Image.LANCZOS)


def group_photo(paths, rng, cols=6, size=210, gap=26):
    """A two-row photo-wall collage on a warm background. Returns the image and each tile's box."""
    rows = int(np.ceil(len(paths) / cols))
    W, H = cols * (size + gap) + gap, rows * (size + gap) + gap + 30
    canvas = Image.new("RGB", (W, H), YELLOW)
    draw = ImageDraw.Draw(canvas)
    boxes = []
    for y in range(H):  # soft vertical gradient
        t = y / H
        draw.line([(0, y), (W, y)], fill=tuple(int(a * (1 - t) + b * t) for a, b in zip(YELLOW, AMBER)))
    for k, p in enumerate(paths):
        r, c = divmod(k, cols)
        offset = (cols - (len(paths) - r * cols)) * (size + gap) // 2 if r == rows - 1 else 0
        x = gap + c * (size + gap) + offset + int(rng.integers(-8, 9))
        y = gap + r * (size + gap) + 15 + int(rng.integers(-8, 9))
        t = tile(p, size + int(rng.integers(-20, 12)), rng)
        shadow = Image.new("RGBA", (t.width + 12, t.height + 12), (0, 0, 0, 0))
        ImageDraw.Draw(shadow).rectangle([6, 6, t.width + 6, t.height + 6], fill=(0, 0, 0, 70))
        canvas.paste(shadow.filter(ImageFilter.GaussianBlur(5)), (x - 3, y - 1), shadow.filter(ImageFilter.GaussianBlur(5)))
        canvas.paste(t, (x, y))
        boxes.append([x, y, t.width, t.height])
    return canvas, boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lfw-dir", type=Path)
    ap.add_argument("--out", type=Path, default=DEMO_DIR)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.lfw_dir is None:
        args.lfw_dir, _ = lfw.download()
    everyone = lfw.people(args.lfw_dir)
    rng = np.random.default_rng(args.seed)

    names = [n for n in CLASS if len(everyone.get(n, [])) >= 4]
    strangers = [n for n in STRANGERS if n in everyone and n not in names]
    if len(names) < len(CLASS) or len(strangers) < len(STRANGERS):  # a different LFW copy: fill in at random
        pool = [n for n, ps in everyone.items() if len(ps) >= 4 and n not in names + strangers]
        rng.shuffle(pool)
        names += pool[:len(CLASS) - len(names)]
        strangers += [n for n in pool[len(CLASS):] if n not in names][:len(STRANGERS) - len(strangers)]
    absent = [n for n in ABSENT if n in names] or names[-3:]
    if len(names) < 8 or not strangers:
        sys.exit("Not enough people with 4+ pictures in this LFW folder to build the demo class.")

    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "roster").mkdir(parents=True)
    (args.out / "checks").mkdir()

    # Only pictures with exactly one detectable face: someone in the background (often another LFW person,
    # e.g. a tennis opponent) would make the demo's answer ambiguous.
    def one_face(path):
        return len(detect(load_rgb(path), score_threshold=0.6)) == 1

    picks = {}
    for n in names + strangers:
        shuffled = list(rng.permutation(everyone[n]))
        clean = [q for q in shuffled if one_face(q)]
        picks[n] = clean + [q for q in shuffled if q not in clean]
    manifest = {"source": "Labeled Faces in the Wild (LFW), http://vis-www.cs.umass.edu/lfw/",
                "roster": {}, "group_photo": {}, "checks": []}
    for n in names:
        shutil.copy(picks[n][0], args.out / "roster" / f"{n}.jpg")
        manifest["roster"][pretty(n)] = {"file": f"roster/{n}.jpg", "lfw": picks[n][0].name}

    present = [n for n in names if n not in absent]
    in_photo = present + strangers
    order = list(rng.permutation(in_photo))
    photo, boxes = group_photo([picks[n][1] for n in order], rng)
    photo.save(args.out / "group_photo.jpg", quality=90)
    manifest["group_photo"] = {"file": "group_photo.jpg",
                               "people": [{"name": pretty(n), "box": b, "lfw": picks[n][1].name,
                                           "role": "stranger" if n in strangers else "student"}
                                          for n, b in zip(order, boxes)],
                               "present": [pretty(n) for n in present], "absent": [pretty(n) for n in absent],
                               "strangers": [pretty(n) for n in strangers]}

    cases = [(present[0], present[0]), (present[1], present[1]), (strangers[0], present[2]), (present[3], present[4])]
    for k, (truth, claimed) in enumerate(cases):
        src = picks[truth][2]
        name = f"check_{k + 1}.jpg"
        shutil.copy(src, args.out / "checks" / name)
        manifest["checks"].append({"file": f"checks/{name}", "claimed": pretty(claimed), "truth": pretty(truth),
                                   "genuine": truth == claimed, "lfw": src.name})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"Demo class written to {args.out}: {len(names)} enrolled, {len(present)} present, "
          f"{len(absent)} absent, {len(strangers)} strangers, {len(cases)} ID checks")


if __name__ == "__main__":
    main()
