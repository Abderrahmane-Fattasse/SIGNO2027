#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x "venv/bin/python" ]; then
    echo "لم أجد بيئة التشغيل venv. أنشئها وثبّت requirements.txt أولاً."
    exit 1
fi

export HOST="127.0.0.1"
export PORT="${PORT:-7860}"
export TUNNEL=""
echo "تشغيل SIGNO محلياً على http://127.0.0.1:${PORT}"
exec ./venv/bin/python app.py
