#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if command -v conda >/dev/null 2>&1 && conda env list | grep -qE '^data_mining[[:space:]]'; then
  conda run --no-capture-output -n data_mining python app.py
else
  python3 app.py
fi
