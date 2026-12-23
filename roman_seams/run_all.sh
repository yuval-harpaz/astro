#!/bin/bash
# prep, measure and build every filter once its 21 files are there
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4; P=../.venv/bin/python; A=/media/yuval/PNY/Roman/antennae; L=/media/yuval/PNY/Roman/work
$P -u build.py f062 > $L/log_f062.txt 2>&1 && echo done f062 || echo FAILED f062
for f in f158 f184 f087; do
  until [ "$(ls $A/*_${f}_coadd.asdf 2>/dev/null | wc -l)" -ge 21 ]; do
    pgrep -f roman_download_more.sh >/dev/null || { sleep 5; [ "$(ls $A/*_${f}_coadd.asdf 2>/dev/null | wc -l)" -ge 21 ] || { echo "download ended, $f incomplete"; continue 2; }; }
    sleep 20
  done
  { $P -u prep.py $f && $P -u gradients.py $f measure && $P -u build.py $f; } > $L/log_$f.txt 2>&1 && echo done $f || echo FAILED $f
done
