#!/usr/bin/env bash
set -euo pipefail

# "sk-" must start a word: web addresses hold "risk-and-return-...".
key_pattern='AIza[0-9A-Za-z_-]{35}|gsk_[A-Za-z0-9]{40,}|(^|[^A-Za-z0-9])sk-or-[A-Za-z0-9_-]{20,}|csk-[A-Za-z0-9]{20,}|(^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}|nvapi-[A-Za-z0-9_-]{20,}'
git diff --cached --no-renames --name-only --diff-filter=AMT -z |
    while IFS= read -r -d '' path; do
        case "${path##*/}" in
            .env.example) ;;
            .env|.env.*)
                echo 'Private environment file staged.' >&2
                exit 1 ;;
        esac

        # Consume the entire blob so a match cannot trigger a broken pipe.
        if git cat-file blob ":$path" | LC_ALL=C grep -aE "$key_pattern" >/dev/null; then
            echo 'Staged content matches a provider key pattern.' >&2
            exit 1
        else
            status=("${PIPESTATUS[@]}")
            (( status[0] == 0 && status[1] == 1 )) || exit 2
        fi
    done
