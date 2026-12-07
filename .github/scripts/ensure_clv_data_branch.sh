#!/usr/bin/env bash
# Creates the empty orphan branch `clv-data` on origin if it does not exist yet.
# Market snapshots and the CLV ledger live there so `main` stays free of generated data.
set -euo pipefail

if git ls-remote --exit-code --heads origin clv-data >/dev/null 2>&1; then
  echo "clv-data already exists"
  exit 0
fi

export GIT_AUTHOR_NAME="clv-bot" GIT_AUTHOR_EMAIL="clv-bot@users.noreply.github.com"
export GIT_COMMITTER_NAME="clv-bot" GIT_COMMITTER_EMAIL="clv-bot@users.noreply.github.com"
empty_tree="$(git hash-object -t tree -w /dev/null)"
commit="$(git commit-tree "$empty_tree" -m "init clv-data")"
git push origin "$commit:refs/heads/clv-data"
echo "created clv-data"
