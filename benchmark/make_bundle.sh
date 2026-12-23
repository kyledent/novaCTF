#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Kyle Dent
#
# Usage: benchmark/make_bundle.sh IMAGE.sif NEW_FOLDER
#
# Copies novaCTF, GNU time and the libraries they need out of an image, for machines where the benchmark cannot start
# containers, for example inside another container. Give the folder to run_benchmark.py in place of the image. The
# programs run with the system loader and libraries of the image, so they are the same binaries.
set -euo pipefail
image=${1:?usage: make_bundle.sh IMAGE.sif NEW_FOLDER}
out=${2:?usage: make_bundle.sh IMAGE.sif NEW_FOLDER}
[ ! -e "$out" ] || { echo "$out exists already" >&2; exit 1; }
mkdir -p "$out/lib"
apptainer exec --containall --bind "$(realpath "$out")":/out "$image" sh -euc '
    cp /opt/novactf/bin/novaCTF /usr/bin/time /opt/novactf/BUILD_INFO /out/
    ldd /opt/novactf/bin/novaCTF /usr/bin/time | grep -oE "/[^ ]+\.so[^ ]*" | sort -u | while read -r lib; do
        cp -L "$lib" /out/lib/
    done'
sha256sum "$image" | cut -d" " -f1 > "$out/IMAGE_SHA256"
echo "$out: $(du -sh "$out" | cut -f1)"
