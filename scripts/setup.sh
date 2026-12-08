#!/bin/bash
# One-time setup: environment, pretrained models, sample clips, reference data.
set -e
cd "$(dirname "$0")/.."

python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e ".[video,dev]"

mkdir -p models data/clips
fetch() { [ -f "$1" ] || gdown -O "$1" "https://drive.google.com/uc?id=$2"; }

# detection models from the roboflow/sports soccer example
fetch models/football-ball-detection.pt   1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V
fetch models/football-player-detection.pt 17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q
fetch models/football-pitch-detection.pt  1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf

# 30-second broadcast sample clips
fetch data/clips/0bfacc_0.mp4 12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF
fetch data/clips/2e57b9_0.mp4 19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf
fetch data/clips/08fd33_0.mp4 1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-
fetch data/clips/573e61_0.mp4 1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU
fetch data/clips/121364_0.mp4 1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu

# hand-labelled games used for validation
[ -d data/metrica ] || git clone --depth 1 https://github.com/metrica-sports/sample-data.git data/metrica
