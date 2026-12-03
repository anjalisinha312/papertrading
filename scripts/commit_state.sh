#!/usr/bin/env bash
# Commit the agent's runtime state (runtime/ worktree) to the trading-data branch.
set -u
cd "${PAPERTRADER_HOME:-runtime}"
git config user.name "paper-trading-bot"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -A
if git diff --cached --quiet; then
  echo "no changes"
  exit 0
fi
git commit -qm "trading state $(date '+%Y-%m-%d %H:%M IST')"
for i in 1 2 3 4; do
  git push -q origin HEAD:refs/heads/trading-data && exit 0
  sleep $((i * 5))
done
exit 1
