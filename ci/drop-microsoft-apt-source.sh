#!/bin/sh
# Run before `apt-get update` on a GitHub-hosted Ubuntu runner.
#
# The hosted Ubuntu images list packages.microsoft.com as an apt source. When that server answers
# `403 Forbidden`, `apt-get update` exits with code 100 ("The repository ... is no longer signed")
# and the job fails before it builds anything. This was seen on both ubuntu-24.04 and ubuntu-26.04
# images, on a job that passed minutes earlier on another runner. No job of this repository installs
# a package from that source, so this script removes every file under /etc/apt/sources.list.d that
# names it, and prints each one. Finding none is not an error.
set -eu

dir=/etc/apt/sources.list.d
found=0
for f in "${dir}"/*.list "${dir}"/*.sources; do
  [ -f "${f}" ] || continue
  if grep -q 'packages\.microsoft\.com' "${f}"; then
    echo "drop-microsoft-apt-source: removing ${f}"
    sudo rm -f "${f}"
    found=$((found + 1))
  fi
done
if [ "${found}" -eq 0 ]; then
  echo "drop-microsoft-apt-source: no source under ${dir} names packages.microsoft.com"
fi
