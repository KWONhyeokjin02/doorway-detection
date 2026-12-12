#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
app_dir=$PWD
if [[ -n ${DOORWAY_PYTHON:-} ]]; then
    python_path=$DOORWAY_PYTHON
elif [[ -n ${VIRTUAL_ENV:-} && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python_path="$VIRTUAL_ENV/bin/python"
elif [[ -x "$app_dir/.venv/bin/python" ]]; then
    python_path="$app_dir/.venv/bin/python"
elif [[ -x "$HOME/doorway-detection/.venv/bin/python" ]]; then
    python_path="$HOME/doorway-detection/.venv/bin/python"
else
    python_path=python3
fi

model_path="$app_dir/runs/v12/doorway_model.pth"
if [[ ! -s "$model_path" && -s "$HOME/doorway-detection/runs/v12/doorway_model.pth" ]]; then
    model_path="$HOME/doorway-detection/runs/v12/doorway_model.pth"
fi

if [[ -d "$app_dir/torch-cache/hub/checkpoints" ]]; then
    export TORCH_HOME="$app_dir/torch-cache"
fi
exec "$python_path" "$app_dir/doorway_clearance.py" \
    --weights "$model_path" --required-width-cm 50 "$@"
