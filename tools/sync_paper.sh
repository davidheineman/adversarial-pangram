#!/usr/bin/env bash
# Sync paper/ with the Overleaf project through a git-ignored clone in .overleaf/.
#   tools/sync_paper.sh pull   Overleaf -> paper/
#   tools/sync_paper.sh push   paper/ -> Overleaf (pulls first, refuses to clobber unpulled Overleaf edits)
# Auth: Overleaf git token as the password for user "git". If $OVERLEAF_TOKEN is set it is used without a prompt.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=https://git.overleaf.com/${OVERLEAF_PROJECT:-6b36ad6c75e6ed117c31a51d}
CLONE=.overleaf
if [ -n "${OVERLEAF_TOKEN:-}" ]; then
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.helper
  export GIT_CONFIG_VALUE_0='!f() { echo username=git; echo "password=$OVERLEAF_TOKEN"; }; f'
fi
# Build outputs stay local; Overleaf compiles its own PDF.
EXCLUDE=(--exclude .git --exclude '*.aux' --exclude '*.bbl' --exclude '*.bcf' --exclude '*.blg' --exclude '*.fdb_latexmk'
         --exclude '*.fls' --exclude '*.log' --exclude '*.out' --exclude '*.run.xml' --exclude '*.synctex.gz'
         --exclude '*-SAVE-ERROR' --exclude 'main.pdf' --exclude '.DS_Store')

[ -d "$CLONE/.git" ] || git clone -q "$REMOTE" "$CLONE"
git -C "$CLONE" pull -q --ff-only

case "${1:-}" in
  pull)
    rsync -a --delete "${EXCLUDE[@]}" "$CLONE"/ paper/
    echo "paper/ updated from Overleaf ($(git -C "$CLONE" log -1 --format='%h %cd' --date=short))"
    ;;
  push)
    stamp="$CLONE/.git/last-sync"
    if [ -f "$stamp" ] && [ "$(git -C "$CLONE" rev-parse HEAD)" != "$(cat "$stamp")" ]; then
      echo "Overleaf has edits that paper/ hasn't pulled yet. Run '$0 pull' first (it overwrites paper/)." >&2
      exit 1
    fi
    rsync -a --delete "${EXCLUDE[@]}" paper/ "$CLONE"/
    git -C "$CLONE" add -A
    if git -C "$CLONE" diff --cached --quiet; then
      echo "Overleaf already matches paper/"
    else
      git -C "$CLONE" commit -q -m "${2:-Sync from blog paper/}"
      git -C "$CLONE" push -q
      echo "Pushed to Overleaf ($(git -C "$CLONE" rev-parse --short HEAD))"
    fi
    ;;
  *) echo "usage: $0 pull|push [message]" >&2; exit 2 ;;
esac
git -C "$CLONE" rev-parse HEAD > "$CLONE/.git/last-sync"
