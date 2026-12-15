"""Break the code on purpose, one line at a time, and check that the tests notice.

Each mutant is a small wrong edit to a copy of the package. The test suite is run against that copy. A mutant
is caught when at least one test fails. A mutant that survives is a hole in the tests.

    python tools/mutants.py            # exit code 0 when every mutant is caught
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, text to find, text to put in its place, what the mistake is)
MUTANTS = [
    ('fuse.py', 'joined = np.where(agreement(coarse, settings), joined, coarse)',
     'pass',
     'the rule is gone: the refinement is trusted everywhere'),
    ('fuse.py', 'joined = np.where(agreement(coarse, settings), joined, coarse)',
     'joined = np.where(agreement(coarse, settings), joined, 0)',
     'outside the agreement area the coarse mask is thrown away'),
    ('fuse.py', 'area = coarse >= settings.agree',
     'area = coarse >= 0.5',
     'the chosen chance is ignored'),
    ('fuse.py', 'area = far <= px',
     'area = far <= 3 * px',
     'the area grows three times too far'),
    ('fuse.py', 'px = round(settings.grow * min(coarse.shape))',
     'px = round(settings.grow * max(coarse.shape))',
     'growth follows the longer side'),
    ('fuse.py', 'sure = np.abs(2.0 * refined - 1.0)',
     'sure = 1.0',
     'a guess counts as much as a certain answer'),
    ('fuse.py', 'if settings.levels > 0:',
     'if False:',
     'levels are ignored'),
    ('fuse.py', '(1.0 - 2.0 * levels)',
     '(1.0 - levels)',
     'levels push the middle off one half'),
    ('refine.py', 'np.flatnonzero(coarse.ravel() < SURE_NOT)',
     'np.flatnonzero(coarse.ravel() < 0.7)',
     'unsure pixels are used as examples of not-sky'),
    ('refine.py', 'if min(len(sky), len(rest)) < MIN_SAMPLES:',
     'if len(sky) < MIN_SAMPLES:',
     'a photo of nothing but sky is let through'),
    ('refine.py', 'if min(len(sky), len(rest)) < MIN_SAMPLES:',
     'if len(rest) < MIN_SAMPLES:',
     'a photo without sky is let through'),
    ('refine.py', 'f = features(rows, y, h, self.position)',
     'f = features(rows, 0, h, self.position)',
     'every block of rows thinks it is at the top'),
    ('refine.py', 'cv2.COLOR_RGB2LAB',
     'cv2.COLOR_BGR2LAB',
     'red and blue are swapped'),
    ('refine.py', '+ first_row + 0.5) / height',
     '+ first_row) / height',
     'the height feature is half a row off'),
    ('guided.py', 'a = (mean(g * m) - mg * mm) / (mean(g * g) - mg * mg + eps)',
     'a = 0 * mg',
     'the guided filter is only a blur'),
    ('guided.py', 'b = mm - a * mg',
     'b = mm',
     "the guided filter shifts the mask's level"),
    ('guided.py', 'return np.clip(a * guide + b, 0.0, 1.0)',
     'return a * guide + b',
     'the filtered mask can leave 0 to 1'),
    ('mask.py', 'return Masks(coarse, None, coarse)',
     'return Masks(coarse, None, np.ones_like(coarse))',
     'a photo without sky becomes all sky'),
    ('mask.py', 'if radius > 0:',
     'if False:',
     'the guided setting is ignored'),
    ('mask.py', '(shape[1], shape[0])',
     '(shape[0], shape[1])',
     'height and width are swapped'),
    ('mask.py', 'return float(self.alpha.mean())',
     'return float(self.coarse.mean())',
     'the share of sky is read from the coarse mask'),
    ('replace.py', 'front = np.clip(photo - a * old, 0.0, 255.0 * (1.0 - a))',
     'front = (1.0 - a) * photo',
     'the old sky stays in the edges'),
    ('replace.py', 'front = np.where(known[..., None], front, (1.0 - a) * photo)',
     'pass',
     'no fallback where the old sky is unknown'),
    ('replace.py', 'return np.where(alpha[..., None] > 0, out, rgb)',
     'return np.where(alpha[..., None] >= 0, out[:, ::-1], rgb)',
     'the picture is mirrored and pixels outside the mask are touched'),
    ('replace.py', '>= share)',
     '>= 0)',
     'the horizon is always the last row'),
    ('replace.py', 'return int(rows[-1]) + 1 if',
     'return int(rows[0]) + 1 if',
     'the horizon is the first row with sky'),
    ('replace.py', 'top = big[h - horizon:h, left:left + width]',
     'top = big[:horizon, left:left + width]',
     'the sky is cut at its lower edge instead of its top'),
    ('replace.py', 'left = (w - width) // 2',
     'left = 0',
     'the sky is not centred'),
    ('replace.py', 'scale = max(width / sky.shape[1], horizon / sky.shape[0])',
     'scale = width / sky.shape[1]',
     'a wide, low sky picture does not reach the horizon'),
    ('replace.py', 'sure = (alpha > 0.98)',
     'sure = (alpha > 0.3)',
     'mixed pixels count as certain sky'),
    ('replace.py', 'if rgb.shape[:2] != alpha.shape:',
     'if False:',
     'a mask of the wrong size is let through'),
    ('model.py', 'return np.clip(out[0, 0].astype(np.float32), 0.0, 1.0)',
     'o = out[0, 0].astype(np.float32); return (o - o.min()) / (o.max() - o.min() + 1e-6)',
     'a weak answer is stretched into certain sky'),
    ('model.py', 'x = (small.astype(np.float32) / 255.0 - MEAN) / SPREAD',
     'x = small.astype(np.float32) / 255.0',
     'the input is not normalised'),
    ('model.py', 'x.transpose(2, 0, 1)',
     'x.transpose(2, 1, 0)',
     'rows and columns are swapped'),
    ('score.py', '"either": int(((m | sky) & known).sum())',
     '"either": int((m | sky).sum())',
     'unlabelled pixels are counted against the mask'),
    ('score.py', 'c["window_as_sky"] / c["window"] > VISIBLE',
     'c["window_as_sky"] > 0',
     'any window pixel counts as a visible error'),
    ('score.py', 'm = alpha > 0.5',
     'm = alpha >= 0.5',
     'exactly one half counts as sky'),
    ('cli.py', 'ImageOps.exif_transpose(im)',
     'im',
     'a photo stored on its side stays there'),
    ('cli.py', 'if masks.sky_share < args.min_sky / 100:',
     'if False:',
     'a photo without sky is written out as if it had been replaced'),
    ('cli.py', 'return 2 if e.code not in (0, None) else 0',
     'return 0',
     'a bad command line looks like success'),
    ('convert.py', 'keep_io_types=True',
     'keep_io_types=False',
     'the half-precision model no longer takes ordinary input'),
]


def run_tests(package_parent: Path) -> bool:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(package_parent), str(ROOT / "tests"), str(ROOT / "tools")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(ROOT / "tests"),
                           "--rootdir", str(package_parent), "-c", os.devnull],
                          cwd=package_parent, env=env, capture_output=True, text=True)
    return done.returncode == 0


def main() -> int:
    survivors = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean = tmp / "clean"
        shutil.copytree(ROOT / "skyfusion", clean / "skyfusion", ignore=shutil.ignore_patterns("__pycache__"))
        if not run_tests(clean):
            print("the tests fail on the unbroken copy; nothing can be concluded")
            return 2
        for n, (name, find, put, what) in enumerate(MUTANTS, start=1):
            work = tmp / f"m{n}"
            shutil.copytree(clean / "skyfusion", work / "skyfusion", ignore=shutil.ignore_patterns("__pycache__"))
            path = work / "skyfusion" / name
            text = path.read_text(encoding="utf-8")
            if text.count(find) != 1:
                print(f"{n:2d}. NOT APPLIED ({name}): the text to change was found {text.count(find)} times: {what}")
                survivors.append(what)
                continue
            path.write_text(text.replace(find, put), encoding="utf-8")
            caught = not run_tests(work)
            print(f"{n:2d}. {'caught  ' if caught else 'SURVIVED'} {name}: {what}", flush=True)
            if not caught:
                survivors.append(what)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
