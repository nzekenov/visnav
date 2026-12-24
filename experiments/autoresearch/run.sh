#!/bin/bash
# One experiment: commit navigator.py, score it, keep it if better, otherwise revert.
#   experiments/autoresearch/run.sh "what changed"
# Method after github.com/karpathy/autoresearch: one editable file, fixed evaluator, one number.
set -e
cd "$(dirname "$0")/../.."
log=experiments/autoresearch/results.tsv
[ -f $log ] || printf 'commit\tscore\tworst\tstatus\tdescription\n' > $log
if [ -n "$(git status --porcelain -- src tests | grep -v src/visnav/navigator.py)" ]; then
  echo "only navigator.py may change during an experiment"; exit 1
fi
best=$(awk -F'\t' '$4=="keep"{b=$2} END{print b}' $log)
git add src/visnav/navigator.py
git commit -q --allow-empty -m "Experiment: $1" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
id=$(git rev-parse --short HEAD)
if ! out=$(.venv/bin/python -m visnav.replay --workers ${WORKERS:-3} 2>runs/experiment.err); then
  tail -3 runs/experiment.err
  git reset -q --soft HEAD~1  # not a result: fix the cause and run it again
  echo "crashed, nothing logged"; exit 1
fi
echo "$out"
score=$(echo "$out" | awk '/^score:/{print $2}'); worst=$(echo "$out" | awk '/^worst:/{print $2}')
if [ -z "$best" ] || awk "BEGIN{exit !($score < $best)}"; then
  status=keep
else
  status=discard
  git revert --no-edit HEAD >/dev/null
fi
printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$score" "$worst" "$status" "$1" >> $log
git add $log && git commit -q -m "Log experiment $id: $status" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
echo "$status (best before: ${best:-none})"
