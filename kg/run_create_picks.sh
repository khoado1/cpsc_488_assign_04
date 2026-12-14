#!/bin/zsh
set -eu

project_dir="${0:A:h:h}"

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
# Run as a module from the project folder so `import common` / `import utils` work.
exec "$project_dir/.venv/bin/python" -m kg.create_picks "$@"
