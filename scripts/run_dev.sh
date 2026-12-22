#!/usr/bin/env bash
set -e
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
streamlit run app.py
