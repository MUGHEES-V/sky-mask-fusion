# Protocol

Written on 15 December 2026, before any test picture was run through the model. The git history shows the order:
this file and the code first, then the tuning result, then the held-out run.

## What had been seen before this was written

- The network, without any tuning, on the 100 LabelMeFacade training pictures. A version that ran it on tiles was
  worse there (sky IoU 0.782 against 0.896) and was dropped. The colour refinement was designed on the same pictures.
- 12 of those training pictures, by eye, with their labels.
- The three tuning photos with one set of drawn branches each.
- The three test photos with the rest of the Commons photos, as small pictures on one sheet, to pick by eye the
  piece of each that is nothing but sky. The refinement has not been run on them. The network has not
  been run on them for this repo, but my website already shows `grey-b` with a mask from it, so on that photo its
  answer without branches was known.
- No LabelMeFacade test picture has been opened.

What the network itself was trained on is not documented. So "held out" here means held out from the choice of the
fusion settings, not from the training of the network.

## Data

| Side | Labelled pictures | Photos with drawn branches |
|---|---|---|
| Tuning | LabelMeFacade `train.txt`, 100 | `grey-a`, `house-d`, `sky-a`; seeds 1 and 2 |
| Test | LabelMeFacade `test.txt`, 845 | `grey-b`, `plate-a`, `plate-b`; seeds 101 to 105 |

The LabelMeFacade labels are hand-drawn outlines. A tree is one solid shape, so the sky seen through its branches
counts as a mistake there. Those labels can say whether windows become sky. They cannot say whether fine detail is
right. The drawn branches can: their cover is known for every pixel. They are drawings, not trees.

`grey-a` and `grey-b` are photos of the same estate by the same photographer, on different sides of the split.

## Choosing the settings

162 settings (`tools/tune.py`): `agree` 0.02, 0.1, 0.3; `grow` 0, 0.005, 0.015; `position` off, on; `levels` 0, 0.05,
0.1; `guided` 0, 0.001, 0.003. Chosen: the lowest mask error near the drawn branches among those that, on the 100
training pictures, call at most 0.1 percentage points more window sky than the coarse mask alone and lose at most
0.005 of its sky IoU.

## Pass marks for the one held-out run

1. Window-labelled pixels called sky: the joined mask is at most 0.1 points above the coarse mask.
2. The rule earns its place: without it, with everything else the same, at least twice as much window is called sky.
3. Sky IoU of the joined mask is at most 0.005 below the coarse mask.
4. Mask error near the drawn branches is at most half that of the coarse mask, over all 15 pictures together, and
   lower than the coarse mask in each of them.
5. In the replaced picture, the error near the branches is lower with the old sky taken out of the edges than with
   plain blending, in each of the 15.
6. The half-precision model is at most 55 per cent of the size of the original, and at least 99.9 per cent of the
   pixels of its 320 x 320 masks fall on the same side of one half.

By its construction the rule cannot do better than the coarse mask at windows the coarse mask already calls sky.
Mark 1 checks that the refinement adds no harm there, not that it repairs anything.

All figures are pooled over pixels. A picture has a visible window error when more than 2 per cent of its
window-labelled pixels are called sky; that count is reported without a pass mark. Where the new sky is placed is
not measured at all.

The run is made once. Whatever it shows is reported, and no setting is changed afterwards.

## After the held-out run

Nothing was changed. The run was made once, on 15 December 2026. Marks 3 and 5 were missed; the README says why.

One sentence above was wrong: that the rule cannot do better than the network at windows the network already calls
sky. There the colour model is allowed to speak, and it can take sky away. Mark 1 is judged as it was written.
