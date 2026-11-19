#!/usr/bin/env bash
# Rebuild a registered model version from its lineage tags: deploy the exact
# commit that trained it, retrain on the same Delta table versions, compare.
set -euo pipefail

VERSION=${1:?usage: scripts/reproduce.sh MODEL_VERSION}
COMMIT=$(uv run --quiet python scripts/model_info.py commit "$VERSION")
echo "model version $VERSION was built by commit $COMMIT"

WORKTREE=$(mktemp -d)/reproduce
git worktree add --detach "$WORKTREE" "$COMMIT" >/dev/null
cp -r .databricks/bundle "$WORKTREE/.databricks/" 2>/dev/null || {
  mkdir -p "$WORKTREE/.databricks" && cp -r .databricks/bundle "$WORKTREE/.databricks/"
}
trap 'git worktree remove --force "$WORKTREE"; databricks bundle deploy >/dev/null' EXIT

(cd "$WORKTREE" && databricks bundle deploy && \
  databricks bundle run reproduce --params "model_version=$VERSION")
