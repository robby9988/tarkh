#!/bin/sh
# Publish the static page to the Hugging Face Space in HF_SPACE_REPO.
set -eu
if [ -z "${HF_SPACE_REPO:-}" ]; then
  printf '%s\n' 'Error: set HF_SPACE_REPO explicitly, e.g. HF_SPACE_REPO=your-user/your-space ./bin/publish-hf.sh' >&2
  exit 2
fi
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
STAGE=$(mktemp -d)
cp "$ROOT/public/index.html" "$ROOT/public/app.js" "$ROOT/public/styles.css" "$STAGE/"
mkdir -p "$STAGE/lib"
cp "$ROOT/lib/"*.js "$STAGE/lib/"
cat > "$STAGE/README.md" << 'EOF'
---
title: Tarkh
emoji: "💬"
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
---

Page de chat mobile pour un `llama-server` local. Le modèle reste sur le téléphone.
EOF
HF=${HF:-hf}
"$HF" repos create "$HF_SPACE_REPO" --type space --space-sdk static --exist-ok
"$HF" upload "$HF_SPACE_REPO" "$STAGE" . --repo-type space --commit-message "Publish Tarkh chat page"
rm -rf "$STAGE"
echo "https://huggingface.co/spaces/$HF_SPACE_REPO"
