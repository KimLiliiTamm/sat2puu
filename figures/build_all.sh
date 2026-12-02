#!/bin/bash
# rebuild every chart, the contact sheets and the gallery; run from the repository root
set -e
for script in figures/fig_*.py; do
    .venv/bin/python "$script"
done
.venv/bin/python figures/contact_sheets.py
.venv/bin/python figures/build_gallery.py
