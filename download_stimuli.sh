#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
CACHE_DIR="${CACHE_DIR:-$ROOT/.cache/stimuli}"
FORCE=0

usage() {
  cat <<'USAGE'
Usage: ./download_stimuli.sh [--force]

Downloads all local stimuli needed by the canonical pipeline:
  - Fedorenko language localizer CSVs
  - BigToM condition CSVs
  - Tak et al. enVENT / crowd-enVENT appraisal emotion CSVs

Environment overrides:
  DATA_DIR=/path/to/data
  CACHE_DIR=/path/to/cache
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

need_cmd git
need_cmd python
need_cmd rsync
need_cmd wget

mkdir -p "$CACHE_DIR" "$DATA_DIR/stimuli/language" "$DATA_DIR/stimuli/emotion_appraisal" "$DATA_DIR/bigtom"

download_language() {
  local out_dir="$DATA_DIR/stimuli/language"
  if [[ "$FORCE" -eq 0 ]] && compgen -G "$out_dir/langloc_fmri_*.csv" >/dev/null; then
    echo "Language stimuli already present: $out_dir"
    return
  fi

  local repo="$CACHE_DIR/llm-localization"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 https://github.com/BKHMSI/llm-localization.git "$repo"
  else
    git -C "$repo" pull --ff-only
  fi

  if ! find "$repo/stimuli" -type f -name 'langloc_fmri_*.csv' -print -quit | grep -q .; then
    mkdir -p "$repo/stimuli/language"
    wget "https://www.dropbox.com/sh/c9jhmsy4l9ly2xx/AACQ41zipSZFj9mFbDfJJ9c4a?dl=1" \
      -O "$repo/stimuli/language/data.zip"
    python - "$repo/stimuli/language/data.zip" "$repo/stimuli/language" <<'PY'
import sys
import zipfile
from pathlib import Path, PurePosixPath

zip_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
written = 0
with zipfile.ZipFile(zip_path) as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = PurePosixPath(info.filename).name
        if not name.startswith("langloc_fmri_") or not name.endswith(".csv"):
            continue
        with zf.open(info) as src, (out_dir / name).open("wb") as dst:
            dst.write(src.read())
        written += 1
if written == 0:
    raise SystemExit(f"No langloc_fmri_*.csv files found in {zip_path}")
PY
  fi

  mapfile -t language_files < <(find "$repo/stimuli" -type f -name 'langloc_fmri_*.csv' | sort)
  if [[ "${#language_files[@]}" -eq 0 ]]; then
    echo "Could not find langloc_fmri_*.csv after downloading language stimuli." >&2
    exit 1
  fi
  for path in "${language_files[@]}"; do
    rsync -a "$path" "$out_dir/"
  done
  echo "Language stimuli ready: $out_dir"
}

download_bigtom() {
  local out_dir="$DATA_DIR/bigtom"
  local sentinel="$out_dir/conditions/0_forward_belief_false_belief/stories.csv"
  if [[ "$FORCE" -eq 0 ]] && [[ -f "$sentinel" ]]; then
    echo "BigToM stimuli already present: $out_dir/conditions"
    return
  fi

  local repo="$CACHE_DIR/procedural-evals-tom"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 https://github.com/cicl-stanford/procedural-evals-tom.git "$repo"
  else
    git -C "$repo" pull --ff-only
  fi

  if [[ ! -d "$repo/data/conditions" ]] || ! find "$repo/data/conditions" -path '*/stories.csv' -print -quit | grep -q .; then
    if [[ -f "$repo/code/src/generate_conditions.py" ]]; then
      (cd "$repo/code/src" && python generate_conditions.py)
    elif [[ -f "$repo/generate_conditions.py" ]]; then
      (cd "$repo" && python generate_conditions.py)
    fi
  fi

  local sentinel_found
  sentinel_found="$(find "$repo" -path '*/conditions/0_forward_belief_false_belief/stories.csv' -print -quit)"
  if [[ -z "$sentinel_found" ]]; then
    echo "Could not locate generated BigToM condition CSVs in $repo." >&2
    echo "Expected a path ending in conditions/0_forward_belief_false_belief/stories.csv." >&2
    exit 1
  fi

  local conditions_dir
  conditions_dir="$(cd "$(dirname "$sentinel_found")/.." && pwd)"
  mkdir -p "$out_dir/conditions"
  rsync -a "$conditions_dir/" "$out_dir/conditions/"
  if [[ -f "$repo/bigtom.csv" ]]; then
    rsync -a "$repo/bigtom.csv" "$out_dir/bigtom.csv"
  fi
  echo "BigToM stimuli ready: $out_dir/conditions"
}

download_envent() {
  local out_dir="$DATA_DIR/stimuli/emotion_appraisal"
  if [[ "$FORCE" -eq 0 ]] && [[ -f "$out_dir/enVent_gen_Data.csv" ]] && [[ -f "$out_dir/enVent_val_Data.csv" ]]; then
    echo "enVENT emotion stimuli already present: $out_dir"
    return
  fi

  local repo="$CACHE_DIR/emo-llm"
  if [[ ! -d "$repo/.git" ]]; then
    git clone --depth 1 https://github.com/aminbana/emo-llm.git "$repo"
  else
    git -C "$repo" pull --ff-only
  fi

  for filename in enVent_gen_Data.csv enVent_val_Data.csv; do
    if [[ ! -f "$repo/data/$filename" ]]; then
      echo "Could not find $filename in $repo/data" >&2
      exit 1
    fi
    rsync -a "$repo/data/$filename" "$out_dir/$filename"
  done
  echo "enVENT emotion stimuli ready: $out_dir"
}

download_language
download_bigtom
download_envent

echo "All stimuli are ready under $DATA_DIR"
