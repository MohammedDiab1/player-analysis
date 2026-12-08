#!/bin/bash
# One-time setup: third-party code, pretrained models, sample clips, reference data.
set -e
cd "$(dirname "$0")"
[ -d sports ] || git clone --depth 1 https://github.com/roboflow/sports.git
[ -d metrica-sample-data ] || git clone --depth 1 https://github.com/metrica-sports/sample-data.git metrica-sample-data
python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -e sports
pip install -r requirements.txt
bash sports/examples/soccer/setup.sh
