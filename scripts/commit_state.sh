#!/usr/bin/env bash
# Commit the agent's runtime state (runtime/ worktree) to the trading-data branch.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE_DIR="${PAPERTRADER_HOME:-$ROOT/runtime}"
# One JSON file with everything the results dashboard shows; it reads it live from this branch.
mkdir -p "$STATE_DIR/reports"
python "$ROOT/tools/dashboard_export.py" "$STATE_DIR" "$STATE_DIR/reports/dashboard.json" >/dev/null \
  || echo "::warning::dashboard export failed"
cd "$STATE_DIR"
git config user.name "paper-trading-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A
if git diff --cached --quiet; then
  echo "no changes"
  exit 0
fi
# The commit message carries a compact copy of the dashboard data (latest 60 orders and
# trades): the dashboard reads it with the GitHub connector's list_commits, whose answer it can parse.
MSG="$(mktemp)"
echo "trading state $(date '+%Y-%m-%d %H:%M IST')" > "$MSG"
if [ -f reports/dashboard.json ]; then
  echo >> "$MSG"
  python -c 'import json,sys; d=json.load(open(sys.argv[1])); d["orders"]=d["orders"][:60]; d["closed_trades"]=d["closed_trades"][:60]; print(json.dumps(d,separators=(",",":")))' \
    reports/dashboard.json >> "$MSG" || true
fi
git commit -q -F "$MSG"
rm -f "$MSG"
for i in 1 2 3 4; do
  git push -q origin HEAD:refs/heads/trading-data && exit 0
  sleep $((i * 5))
done
exit 1
