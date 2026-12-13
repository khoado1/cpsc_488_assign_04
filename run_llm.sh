#!/bin/zsh
# Run the Nautilus connection test without storing the API key in source.
set -eu

project_dir="${0:A:h}"

if [[ -z "${NRP_KEY:-}" ]]; then
    read -rs 'NRP_KEY?Nautilus API key (hidden): '
    print
fi

if [[ -z "$NRP_KEY" ]]; then
    print -u2 'No API key entered.'
    exit 1
fi

export NRP_KEY
cd "$project_dir"
exec "$project_dir/.venv/bin/python" "$project_dir/llm_classifier.py"
