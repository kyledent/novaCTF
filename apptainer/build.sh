#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Kyle Dent
#
# Usage: apptainer/build.sh OUTPUT.sif [apptainer build options]
#
# Extra arguments go to apptainer, for example:
#   --build-arg MARCH=x86-64-v3   --build-arg JOBS=8
set -euo pipefail
cd "$(dirname "$0")/.."

out=${1:?usage: apptainer/build.sh OUTPUT.sif [apptainer build options]}
shift
def=apptainer/novactf-2018.def

# The image records what it was built from, so refuse a source tree that git does not describe.
if [ -n "$(git status --porcelain -- src makefile)" ]; then
    echo "uncommitted changes in: src makefile" >&2
    exit 1
fi

apptainer build \
    --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" \
    --build-arg SOURCE_TREE="$(git rev-parse HEAD:src)" \
    "$@" "$out" "$def"
apptainer test "$out"
