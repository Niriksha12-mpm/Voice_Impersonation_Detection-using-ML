#!/usr/bin/env bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m pip install --upgrade torch --quiet || true
echo Setup complete
