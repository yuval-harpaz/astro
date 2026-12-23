"""Helix Nebula (NGC 7293) from Roman level-3 tiles, program 1089, all steps: python roman_helix/helix.py [block, 4 = 0.22" per pixel]

1 fetch.py    the needed parts of 30 tiles for each filter, from MAST (about 14 GB)
2 seamfit.py  every detector has its own level and smooth gradient (quadratic + edges, in the detector's frame, the same in all its
              exposures): fitted to the brightness jumps along the seams between detectors
3 build.py    mosaic: STScI's sky levels, found separately for each tile, put back; levels and gradients of step 2 taken off
4 color.py    red F184, green F184 + F106, blue F062

Folders are set in fetch.py, look.py and color.py (D). Needs numpy, scipy, astropy, pandas, pillow, matplotlib."""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
FILTERS = 'f184', 'f106', 'f062'


def run(script, *args):
    subprocess.run([sys.executable, os.path.join(H, script), *args], check=True)


if __name__ == '__main__':
    block = sys.argv[1] if len(sys.argv) > 1 else '4'
    run('fetch.py', *FILTERS)
    for f in FILTERS:
        run('seamfit.py', f)
        run('build.py', f, block)
    run('color.py', block)
