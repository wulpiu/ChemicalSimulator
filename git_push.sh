#!/usr/bin/env bash
# Залить проект на git-хостинг. Использование:
#   ./git_push.sh https://github.com/USER/ChemicalSimulator.git
# (перед первым push потребуется аутентификация: gh auth login,
#  SSH-ключ или PAT в https://USER:TOKEN@github.com/...)
set -euo pipefail
cd "$(dirname "$0")"

REMOTE_URL="${1:-}"
if [ -z "$REMOTE_URL" ]; then
    echo "Укажите URL репозитория: $0 <git-url>" >&2
    echo "Пример: $0 https://github.com/alba/ChemicalSimulator.git" >&2
    exit 1
fi

if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin "$REMOTE_URL"
else
    git remote set-url origin "$REMOTE_URL"
fi
git push -u origin main --tags
echo "Готово: $REMOTE_URL (ветка main)"
