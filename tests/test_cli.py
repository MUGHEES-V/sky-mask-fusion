import json
from dataclasses import fields

import numpy as np
import pytest
from PIL import Image

from scene import scene
from skyfusion import Settings, cli
from skyfusion.frozen import _FILE, SETTINGS


@pytest.fixture
def files(tmp_path, monkeypatch):
    s = scene()
    Image.fromarray(s.rgb).save(tmp_path / "photo.png")
    Image.fromarray(np.full((50, 80, 3), [240, 160, 90], np.uint8)).save(tmp_path / "sky.png")
    monkeypatch.setattr(cli, "build_model", lambda path, threads: (lambda rgb: s.coarse))
    return tmp_path, s


def read(path):
    with Image.open(path) as im:
        return np.array(im)


def test_mask(files):
    d, s = files
    assert cli.main(["mask", str(d / "photo.png"), "--model", "m", "--out", str(d / "new" / "mask.png")]) == 0
    mask = read(d / "new" / "mask.png")
    assert mask.shape == s.rgb.shape[:2] and mask.dtype == np.uint8
    assert np.abs(mask / 255 - s.sky).mean() < 0.03


def test_replace_writes_the_picture_and_the_mask(files):
    d, s = files
    code = cli.main(["replace", str(d / "photo.png"), "--model", "m", "--sky", str(d / "sky.png"),
                     "--out", str(d / "out.png"), "--mask-out", str(d / "m.png")])
    out = read(d / "out.png")
    assert code == 0 and (d / "m.png").exists()
    assert np.abs(out[:20].astype(int) - [240, 160, 90]).max() <= 2
    assert np.abs(out[-60:].astype(int) - s.rgb[-60:]).max() <= 1


def test_no_sky_is_exit_code_1_and_writes_nothing(files, monkeypatch, capsys):
    d, _ = files
    monkeypatch.setattr(cli, "build_model", lambda path, threads: (lambda rgb: np.zeros((48, 64), np.float32)))
    assert cli.main(["replace", str(d / "photo.png"), "--model", "m", "--sky", str(d / "sky.png"), "--out", str(d / "out.png")]) == 1
    assert "nothing to replace" in capsys.readouterr().err
    assert not (d / "out.png").exists()


def test_a_missing_file_or_option_is_exit_code_2(files, capsys):
    d, _ = files
    assert cli.main(["mask", str(d / "none.png"), "--model", "m", "--out", str(d / "o.png")]) == 2
    assert "could not run" in capsys.readouterr().err
    assert cli.main(["mask", str(d / "photo.png")]) == 2
    assert cli.main([]) == 2


def test_a_photo_stored_on_its_side_is_turned_upright(tmp_path):
    im = Image.fromarray(np.zeros((20, 30, 3), np.uint8))
    exif = im.getexif()
    exif[274] = 6
    im.save(tmp_path / "side.jpg", exif=exif)
    assert cli.load(str(tmp_path / "side.jpg")).shape == (30, 20, 3)


def test_the_command_line_uses_the_frozen_settings():
    assert _FILE.exists()
    stored = json.loads(_FILE.read_text(encoding="utf-8"))["settings"]
    assert set(stored) == {f.name for f in fields(Settings)}
    assert SETTINGS == Settings(**stored) and SETTINGS.rule
