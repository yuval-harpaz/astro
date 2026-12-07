#!/bin/bash
# cron: 2,22,42 * * * *  (see roman_watch.py)
. "$HOME/.profile" >/dev/null 2>&1
cd /home/yuval/astro || exit 1
mkdir -p data
.venv/bin/python roman_watch.py "$@" >> data/roman_watch.log 2>&1
