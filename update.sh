#!/bin/bash
# Fetch Kobo, olah, commit, push dengan tanda progres. Mode: ./update.sh (status turlap) atau ./update.sh analisis
cd "$(dirname "$0")" || exit 1
MODE=${1:-status}
mkdir -p logs
LOG=logs/update.log
: > "$LOG"

langkah() {  # langkah <nomor> <judul> <perintah...>
  local no=$1 judul=$2; shift 2
  local t0=$SECONDS i=0 putar='|/-\'
  "$@" >> "$LOG" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    printf "\r[%s/4] %s %s %ss " "$no" "$judul" "${putar:i++%4:1}" $((SECONDS - t0))
    sleep 0.2
  done
  if wait "$pid"; then
    printf "\r[%s/4] %s OK (%ss)   \n" "$no" "$judul" $((SECONDS - t0))
  else
    printf "\r[%s/4] %s GAGAL      \n" "$no" "$judul"
    tail -n 5 "$LOG"
    echo "Log lengkap: $PWD/$LOG"
    exit 1
  fi
}

commit() {
  git add -A && { git diff --cached --quiet || git commit -qm "Update $(date '+%-d %b %Y')"; }
}

langkah 1 "Tarik data Kobo" .venv/bin/python run.py fetch
langkah 2 "Olah data ($MODE)" .venv/bin/python run.py "$MODE"
langkah 3 "Commit" commit
langkah 4 "Push ke GitHub" git push -q -u origin main
echo "Selesai: $(git log -1 --format='%s') sudah di GitHub."
