#!/bin/bash
# Copy a sample from CERN EOS into local/data/ through lxplus (needs a CERN account).
#
# Usage: CERN_USER=<cern username> ./fetch_from_eos.sh [list|pull] [SAMPLE] [MATCH]
#   list   show the sample's size and files without copying anything (default)
#   pull   rsync the sample into local/data/SAMPLE, skipping files already there
#   SAMPLE folder under EOS_BASE (default SinglePion_E20To200_PU200)
#   MATCH  only pull files whose name contains this, e.g. a chunk or *.root
# Example: CERN_USER=llau ./fetch_from_eos.sh list
#          CERN_USER=llau ./fetch_from_eos.sh pull SinglePion_E20To200_PU200 chunk0

set -euo pipefail

: "${CERN_USER:?set CERN_USER to your CERN username}"
EOS_HOST="${EOS_HOST:-$CERN_USER@lxplus.cern.ch}"
EOS_BASE="${EOS_BASE:-/eos/cms/store/group/dpg_hgcal/comm_hgcal/mmarriot/ic_samples}"
ACTION="${1:-list}"
SAMPLE="${2:-SinglePion_E20To200_PU200}"
MATCH="${3:-}"
REMOTE_DIR="$EOS_BASE/$SAMPLE"

cd "$(dirname "$0")"
LOCAL_DIR="local/data/$SAMPLE"

# Reuse one SSH connection, so the password and 2FA are only asked for once.
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=/tmp/fetch_from_eos_%C" -o ControlPersist=300 -o ConnectTimeout=15)
export RSYNC_RSH="ssh ${SSH_OPTS[*]}"

case "$ACTION" in
    list)
        ssh "${SSH_OPTS[@]}" "$EOS_HOST" "du -sh '$REMOTE_DIR'; find '$REMOTE_DIR' -type f | head -50; echo; echo \"\$(find '$REMOTE_DIR' -type f | wc -l) files\""
        ;;
    pull)
        filters=()
        [ -n "$MATCH" ] && filters=(--include="*/" --include="*${MATCH}*" --exclude="*" --prune-empty-dirs)
        mkdir -p "$LOCAL_DIR"
        rsync -av --ignore-existing --partial ${filters[@]+"${filters[@]}"} "$EOS_HOST:$REMOTE_DIR/" "$LOCAL_DIR/"
        ;;
    *) echo "unknown action: $ACTION (use list or pull)" >&2; exit 1 ;;
esac
