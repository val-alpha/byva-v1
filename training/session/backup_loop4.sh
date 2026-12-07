#!/usr/bin/env bash
# Checkpoint backup loop for the phase-4 d192 run (Colab).
#
# Reconstructed 2026-12-02 after the Colab runtime that held the original
# `backup_loop4.sh` was lost. Every LOOP seconds it copies the live training
# checkpoint to the shared Drive folder as the rolling backup, and every time
# the embedded step counter crosses a multiple of 1000 it also writes a
# tagged copy (ckpt-phase4-d192-stepNNNN.pt) that survives runtime resets.
#
# The step is read from the checkpoint payload ("step" key, v2 format) with
# the same torch the training driver uses; if reading fails (mid-write) the
# loop keeps the previous step for the next tick instead of dying.
#
# Drive mount expected at /content/drive; the official backup location is
# the SHARED folder mounted at "/content/drive/MyDrive/byva (1)" (the
# "byva" shortcut). /content/drive/MyDrive/byva was deleted by the user.
#
# Usage (after mounting Drive and starting pretrain_d192.py):
#   nohup bash training/session/backup_loop4.sh \
#     /content/byva-work/ckpt/ckpt-phase4-d192.pt \
#     "/content/drive/MyDrive/byva (1)" > /content/byva-work/backup.log 2>&1 &
#
# Optional env overrides: LOOP (default 120 seconds), PREFIX
# (default ckpt-phase4-d192), TAG_EVERY (default 1000).
set -u

CKPT="${1:?usage: backup_loop4.sh <checkpoint.pt> <drive-dir>}"
DEST="${2:?usage: backup_loop4.sh <checkpoint.pt> <drive-dir>}"
LOOP="${LOOP:-120}"
PREFIX="${PREFIX:-ckpt-phase4-d192}"
TAG_EVERY="${TAG_EVERY:-1000}"

if [ ! -f "$CKPT" ]; then
  echo "[backup4] checkpoint not found yet: $CKPT (waiting for the run to create it)"
fi
mkdir -p "$DEST"
if [ ! -d "$DEST" ]; then
  echo "[backup4] FATAL: cannot create destination dir: $DEST" >&2
  exit 1
fi
echo "[backup4] watching $CKPT -> $DEST every ${LOOP}s (tags every ${TAG_EVERY} steps)"

LAST_TAGGED=0
LAST_MTIME=0

step_of() {
  # Prints the checkpoint's step counter, or nothing on failure.
  python3 - "$CKPT" <<'PYEOF'
import sys
try:
    import torch
    payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    step = payload.get("step") if isinstance(payload, dict) else None
    if step is not None:
        print(int(step))
except Exception:
    pass
PYEOF
}

while true; do
  sleep "$LOOP"
  if [ ! -f "$CKPT" ]; then
    echo "[backup4] $(date -u +%H:%M:%S) ckpt not present yet"
    continue
  fi
  MTIME=$(stat -c %Y "$CKPT" 2>/dev/null || echo 0)
  if [ "$MTIME" = "$LAST_MTIME" ]; then
    continue  # unchanged since the last copy
  fi
  STEP=$(step_of "$CKPT")
  if [ -z "$STEP" ]; then
    echo "[backup4] $(date -u +%H:%M:%S) ckpt mid-write (step unreadable); retrying next tick"
    continue
  fi
  cp "$CKPT" "$DEST/${PREFIX}-latest.pt.tmp" \
    && mv "$DEST/${PREFIX}-latest.pt.tmp" "$DEST/${PREFIX}-latest.pt"
  RC=$?
  LAST_MTIME=$MTIME
  if [ $RC -ne 0 ]; then
    echo "[backup4] $(date -u +%H:%M:%S) rolling copy FAILED (drive flake?)"
    continue
  fi
  echo "[backup4] $(date -u +%H:%M:%S) rolling ok (step $STEP)"
  TAG=$(( STEP / TAG_EVERY * TAG_EVERY ))
  if [ "$TAG" -gt 0 ] && [ "$TAG" -ne "$LAST_TAGGED" ]; then
    TAGGED="$DEST/${PREFIX}-step${TAG}.pt"
    if [ ! -f "$TAGGED" ]; then
      cp "$CKPT" "$TAGGED" \
        && echo "[backup4] $(date -u +%H:%M:%S) tagged $TAGGED" \
        || echo "[backup4] $(date -u +%H:%M:%S) tagged copy FAILED"
    fi
    LAST_TAGGED=$TAG
  fi
done
