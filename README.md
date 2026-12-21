# sky-mask-fusion

Put a new sky behind a photo of a house, with a mask that keeps the branches and leaves the windows alone.

![A grey-sky photo of a castellated house, its sky mask as a red tint, and the same photo with a blue sky; then a house under a dark sky where the colour model alone tints windows red, the joined mask does not, and a close view of a roof window that is partly tinted](media/clip.gif)

Made by [`tools/clip.py`](tools/clip.py) from the package's own masks and replaced skies on the photos of the pictures below (`grey-b`, and the house of the rule picture), with the frozen settings. Red is the sky mask. The last view is a fixed close window on a roof window, picked by hand for the clip. The pace is set for reading, not the speed of the tool.

![Two grey-sky photos of a castellated house, the sky mask of each, and the same photos with a blue sky](media/replaced.jpg)

A sky network sees the whole photo but answers at 320 x 320 pixels, so thin things are lost. A colour model fitted to
the one photo works at full size and finds every twig, but it also calls a window sky when the window reflects the
sky. This repo joins the two with one rule: **the colour model is trusted only where the network agrees that there may
be sky.** Then it takes the old sky's colour out of the edges, so branches do not keep a pale outline.

## Results

All figures come from one held-out run on 15 December 2026, made after the settings were frozen. The marks were
written first, in [PROTOCOL.md](PROTOCOL.md). Four of the six were met and two were missed.

**The rule keeps windows out.** 845 test pictures of LabelMeFacade, 828 of them with labelled windows:

| Mask | Window called sky | Pictures with a visible window error | Sky IoU | Building called sky | Tree outline called sky |
|---|---|---|---|---|---|
| Network alone | 0.04% | 1 of 828 | 0.8884 | 0.48% | 5.82% |
| With the colour model, trusted everywhere | 0.96% | 76 of 828 | 0.8503 | 1.47% | 6.34% |
| With the colour model, trusted only where the network agrees | 0.07% | 5 of 828 | 0.8826 | 0.65% | 6.03% |

"Visible" means more than 2 per cent of the picture's window pixels. The rule cuts those pictures from 76 to 5. The
network alone has 1, so the fine detail below is paid for with a little window: 7,250 pixels called sky in place of
3,725, out of 10.5 million.

![A house under a dark sky; the colour model alone marks windows and car trim as sky, the joined mask does not, apart from part of a roof window](media/rule.jpg)

Of the photos used here, this is the one where the rule stops the most. Part of the roof window still gets through,
because it is close to the real sky.

**The colour model brings back fine detail, on two photos of three.** Branches drawn over real skies, so the right
answer is known for every pixel. Five drawings per photo, scored near the branches. The mask error runs from 0 to 1,
the picture error is in 8-bit levels against the exact picture:

| Photo | Mask error, network alone | Mask error, joined | Picture error, network alone | Picture error, joined, plain blend | Picture error, joined, old sky taken out |
|---|---|---|---|---|---|
| `grey-b` | 0.197 | 0.011 | 20.7 | 6.2 | 0.8 |
| `plate-a` | 0.233 | 0.016 | 15.5 | 6.1 | 0.8 |
| `plate-b` | 0.262 | 0.229 | 32.9 | 28.8 | 28.9 |
| All 15 | 0.230 | 0.085 | 23.0 | 13.7 | 10.2 |

![A close view of drawn branches: the network's blurred mask, the joined mask, the exact mask, and the new sky with each](media/branches.jpg)

**Half precision costs nothing that matters.** The model goes from 176.0 MB to 88.1 MB. Of the pixels in its masks on
the test pictures, 99.9996 per cent stay on the same side of one half. It is not faster on a processor: 0.11 s against
0.10 s.

| Mark, set before the run | Result |
|---|---|
| 1. Windows called sky: at most 0.1 points above the network alone | met, 0.03 points |
| 2. Without the rule, at least twice as much window called sky | met, 14 times |
| 3. Sky IoU at most 0.005 below the network alone | **missed, 0.0058** |
| 4. Mask error near branches at most half the network's, and lower in each of 15 | met, 0.085 against 0.230 |
| 5. Picture error lower with the old sky taken out, in each of 15 | **missed, worse in 3 of 15** |
| 6. Half precision at most 55% of the size, 99.9% of pixels unmoved | met |

## The two misses

**Mark 5, `plate-b`.** Its storm sky is as dark as the branches drawn over it, and the network calls nearly the whole
branch sky. The colour model learns what sky looks like from the network's confident pixels, so it learns that mistake
too. A branch the network misses completely is not recovered. All three drawings that got worse are of this photo.

**Mark 3.** Against the hand-drawn outlines the joined mask calls more building sky than the network does, 0.65 per
cent against 0.48. The tuning picked the setting with the best branches, and it already sat close to this limit on the
tuning pictures (0.0039 below the network there). It is also at the edge of what was tried for three of the five
settings, so a wider search might have chosen differently. I have not changed it after the run.

## Use

```
pip install -e .
python tools/fetch_model.py --out weights

skyfusion mask    photo.jpg --model weights/skyseg.onnx --out mask.png
skyfusion replace photo.jpg --model weights/skyseg.onnx --sky sky.jpg --out new.png
```

`sky.jpg` has to be a picture of nothing but sky, because its lower edge is put at the horizon. The pictures here use the top 28 per cent of
`sky-a`. `replace` stops with exit code 1 when less than 0.5 per cent of the photo is sky. For the half-precision model:

```
pip install -e ".[convert]"
skyfusion convert weights/skyseg.onnx weights/skyseg-fp16.onnx
```

```python
from skyfusion import sky_mask, replace_sky
from skyfusion.frozen import SETTINGS
from skyfusion.model import SkyModel

masks = sky_mask(photo, SkyModel("weights/skyseg.onnx"), SETTINGS)     # RGB, uint8
new = replace_sky(photo, masks.alpha, sky)
```

`SETTINGS` are the frozen ones the results were made with; the command line uses them too. The steps after the network take 1.4 to 2.2 s for photos of 12 to 19 megapixels on an ordinary PC processor.

## How it works

1. **Network** (`model.py`). A public U-2-Net trained on sky, 320 x 320. The example script published with it
   stretches every answer to fill 0 to 1. That is left out, because in a photo with no sky it makes some.
2. **Colour model** (`refine.py`). Logistic regression on CIELAB colour and height in the photo, fitted to the
   network's confident pixels. It needs no second network and no training data.
3. **The rule** (`fuse.py`). Where the network gives sky at least a 2 per cent chance, and a small margin around that,
   the two are mixed by how sure the colour model is. Everywhere else the network's answer stands.
4. **Guided filter** (`guided.py`). A light one, so the mask follows the photo's edges.
5. **New sky** (`replace.py`). The old sky's colour is worked out around each mixed pixel and taken out before the new
   one goes in. The new sky's lower edge is put at the lowest row with sky.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 41 ways and checks that the tests notice each one
```

The tests use a drawn house with a known mask and a stand-in network, so they need no download.

The clip is made with `python tools/clip.py --model weights/skyseg.onnx --photos photos --out media/clip.gif` (needs Pillow and ffmpeg).

To repeat the measurements: `tools/fetch_model.py`, `tools/fetch_photos.py`, then `tools/tune.py`, `tools/evaluate.py`
and `tools/tables.py`. LabelMeFacade has to be fetched from its authors; it is for research use and none of its
pictures are here.

## What was run, December 2026

- 59 tests, and 41 of 41 deliberate mistakes caught, on Windows with Python 3.12 and on
  GitHub's Linux machines with Python 3.11 and 3.13.
- Tuning: 162 settings on 100 labelled pictures and 6 drawings (`results/tuning.json`).
- The held-out run, once (`results/heldout.json`).
- `tools/fetch_model.py`, a clean install, and `skyfusion replace` with the half-precision model on one photo with real
  trees, checked by eye. The sky changed in the open and in the larger gaps between leaves. The thinnest dark twigs and
  an overhead wire in front of the sky were partly lost.

Not measured: where the new sky is placed, real trees beyond that one look (the labelled set outlines a tree as one solid
shape), and
whether the new sky's light suits the photo. What the network was trained on is not documented, so the test pictures
are held out from my settings, not necessarily from its training.

## Where this comes from

I worked on sky replacement for a property-media platform. This is a rebuild written from scratch on public data. It
has no code, pictures or figures from that work, and its colour model is this repo's own design.

## Credits

- Network: [xiongzhu666/Sky-Segmentation-and-Post-processing](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing), MIT, fetched from a [copy on Hugging Face](https://huggingface.co/JianyuanWang/skyseg).
- Labelled pictures: [LabelMeFacade](https://github.com/cvjena/labelmefacade), Fröhlich, Rodner and Denzler.
- Guided filter: He, Sun and Tang, "Guided Image Filtering".
- Photos, from Wikimedia Commons, full list in [tools/photos.json](tools/photos.json):
  [Arbury Hall, one](https://commons.wikimedia.org/wiki/File%3AArbury_Hall_%2834337212276%29.jpg) (`grey-b`) and
  [two](https://commons.wikimedia.org/wiki/File%3AArbury_Hall_%2834378442995%29.jpg) (`grey-a`) by Elliott Brown, CC BY-SA 2.0;
  [Vintage House in a City](https://commons.wikimedia.org/wiki/File%3AVintage_House_in_a_City_%28Unsplash%29.jpg) (`plate-b`) by Jamie Whiffen, CC0;
  the new sky from [A dip in the road in Färlev](https://commons.wikimedia.org/wiki/File%3AA_dip_in_the_road_in_F%C3%A4rlev.jpg) (`sky-a`) by W.carter, CC0.
  `media/replaced.jpg` and `media/branches.jpg` are changed from the Arbury Hall photos and are under CC BY-SA 2.0.
  `media/clip.gif` is made from the Arbury Hall photo `grey-b` (changes: scaled, recompressed as GIF, mask tint, new sky and captions added),
  under CC BY-SA 2.0, and from `plate-b` by Jamie Whiffen, CC0, with the same changes.

The code is under the [MIT licence](LICENSE).
