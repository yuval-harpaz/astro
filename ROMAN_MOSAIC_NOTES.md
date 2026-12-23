# Roman mosaics: what we learned (Antennae, program 1089, F062, December 2026)

Code: `roman_plot.py` (mosaics; `match='gradient'` is the seam correction), `roman_seams/` (its parts, and the scripts of the Antennae).
Data: `/media/yuval/PNY/Roman/antennae`, 12 tiles (180m18 x43-45, y35-38), 21 files per filter in two visits.

## The files
- Level-3 ASDF: 5000 x 5000 float32, lz4; tiles overlap by 200 pixels. In pipeline 1.2.0 x runs west, in 1.0.3 east.
- Arrays: `data`, `weight`, `err`, `var_rnoise`, `var_poisson`, `context`. **`context` tells which detector images are averaged in
  every pixel (bit i = image i), so it gives the seams exactly.** Weight and the noise arrays show the same lines, but not the size of a step.
- `individual_image_meta` lists the detector images, the sky level the pipeline took off each, and their corners on the sky (`s_region`).
- The pipeline finds the sky levels **separately for each tile**, so neighbour tiles of one visit differ by up to 0.012.
  Adding the levels back makes them agree almost exactly (to about 0.0002 or better): no fit is needed between tiles of a visit.
- The sky is about 0.21; the visible steps are only 0.002-0.012, but the stretch shows them.

## Other filters
Each filter has its own visits, so replacing only the filter in a file name gives 404. For this field:
F062 v06043001001001/2, F158 v06043001002001/2, F184 v06043001003001/2, F087 v06043001004001/2.
Find them in MAST's Roman search (`roman_news.MAST`) with `dataset_category: skycell`, `program: 1089`.

## What was tried for the steps
| method | result |
|---|---|
| one level per file (`match='file'`) | steps between detectors stay |
| plane per detector image (`match=True`, default) | steps about halved, but the lower right became brighter (0.218, files 0.208) |
| lowest file at each pixel (`match='min'`) | cleaner lower right, new steps at tile borders; the minimum also follows the noise (0.002 darker where two visits overlap) |
| matched, lowest visit, sky surface subtracted (`match='clean'`) | flat, but the long edge at the lower right stays; not for measuring faint light |
| free smooth correction per exposure | seams gone, but the lower right corner became too dark (a level took the place of the rim) |
| **one gradient per detector, in the detector's frame** | **best: long edge gone, no dark corner** |

Averaging the two visits hurts: visit 002 brightens strongly towards its lower-right edge and ends inside the picture.

## Best method so far (`roman_seams/`, four tiles of visit 001)
1. `seamload.py`: put the pipeline's levels back, join the tiles.
2. `sf3.py`: seams from `context` (specks of rejected pixels removed); along every seam, pieces of 256 pixels; in each, a robust fit of
   a step + a common slope within 80 pixels on both sides. The slope matters: the tail is steep.
3. One pattern per detector (WFI number), the same in all its exposures: quadratic in detector coordinates + a rim at each edge,
   exp(-distance / 0.1 of the half width). Plus a level per exposure, held within ~0.0005 of STScI's.
4. `show.py`: before / subtracted / after pictures, and the pattern of each detector.

Jumps x1000, median / 90th percentile: before 2.3 / 8.1, after 0.7 / 2.1, on pieces left out of the fit 0.8 / 2.2
(plane 1.8 / 5.0, quadratic without rims 1.1 / 2.8, cubic 1.0 / 2.5). The error of one piece is about 0.8.

## Cautions
- Detectors seen only in part (WFI02 19%, WFI11 2%, WFI13 4% in the four tiles) have a poorly known pattern, and so has the corner next to the galaxy.
- Slightly over-cleaned right of the bright star at the lower left; cause not checked yet.
- An overall slope or a broad glow makes no jumps, so the seams cannot measure it.
- Compare sides with medians after rejecting stars; low percentiles of single pixels are biased where the number of exposures differs.

## Whole field, four filters (`prep.py`, `gradients.py`, `build.py`, `color.py`; `run_all.sh` runs the first three for all filters)
- All 21 files, both visits. **The same detector patterns fit both visits** (separate sets are no better); each filter needs its own.
- Where the visits overlap, their difference is a strong extra constraint over whole detectors, not only at the seams.
- Model: cubic + two rims per edge (0.05 and 0.2 of the half width) per detector, a level per exposure, an offset per visit.
- Seams leave one broad slope undetermined. A weak "empty sky is flat" term (galaxy, tails, bright stars left out) settles it; no plane is subtracted afterwards.
- x1000, median before -> after: between visits F062 15.1 -> 0.6, F087 5.5 -> 0.6, F158 14.2 -> 0.6, F184 7.8 -> 0.8.
  Seams: F062 2.5 / 1.7 -> 0.9 / 1.0, F158 1.7 -> 1.4, F184 2.5 / 1.7 -> 1.7 (one piece is uncertain by 1.2-1.5 in F158 and F184).
- The rise at a detector edge is followed by a small dip 60-120 pixels in (0.0005-0.0012): thin dark lines beside the star at the lower left.
  In F087 they are visible in the files already. Narrower rims did not help on left-out pieces.
- Color: filt05 with Color Lab's colors, log1, factor 2, all mosaics on one grid (block 6).
- Very faint, broad light is not reliable: the flat-sky term can remove it.

## Next
Make this an option of `roman_plot.py`; look at the blue glow around the star at the top; maybe JWST.

## Helix Nebula (NGC 7293), 2026-12-23: `roman_helix/`
`python roman_helix/helix.py` runs all steps: 30 tiles (about 5 x 5, 0.37 degrees) in F184, F106, F062, one visit each.
- Two projection regions meet in the field (336m21, 339m21): everything goes on one common grid; a sixth column of tiles bridges them.
- Only the tree, data, weight and context of each file are fetched (a third of its size). The files in `helix/partial` have holes instead of the
  other arrays.
- STScI's sky levels, put back, make the tiles agree to 0.00006 or better. That alone was nearly enough for F184; F106 and F062 needed the detector gradients.
- One visit and a nebula all over: the fit uses only the jumps along seams, no visit differences and no "empty sky is flat". Left-out pieces,
  x1000 median: F062 6.6 -> 1.4, F106 3.9 -> 1.6, F184 3.9 -> 2.1.
- Seams cannot tell a slope over the whole field: a plane through the faint outskirts is taken off each filter before the colors (up to 0.021
  across), so very faint light that changes slowly across the field is not reliable.
- Left as is: dark marks at the lower right (a detector flaw, worst in F106). Filled from the neighbors: about 1600 empty pixels a filter.
- The PNY disk can write as slowly as 2-6 MB/s and then holds up downloads; `HELIX_TMP=/dev/shm/helix/` fetches into memory.

`roman_seams/core.py` (after `build.py <filt> x44y37`): the Antennae cores from one tile at full resolution.

## In roman_plot: `match='gradient'` (M51, 23 December 2026)
- The same method for any folder; on the Antennae (F062) it gives the mosaic of `build.py` exactly. Own pkl (`_detgrad`), and `subtracted_<filter>.jpg`.
- Objects larger than 6' (openngc.csv) are masked by their size when looking for empty sky: M51 is wider than the 3.5' window, which took it for sky.
- One visit (M51): quadratic + one rim, `2r0.1`. On pieces left out it is as good as the Antennae's `3r0.05,0.2`: F062 0.94 / 0.98,
  F158 1.83 / 1.76, F213 2.55 / 2.63 (median, x1000).
- M51, typical step x1000: F062 1.7 -> 0.8, F158 2.6 -> 1.5, F213 4.2 -> 2.1 (F213 had too little empty sky: overall slope as in the files).
- Not solved: a slope over the whole field differs between filters, so the sky goes from reddish (left) to bluish (right) when strongly brightened.
