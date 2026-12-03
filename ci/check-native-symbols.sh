#!/bin/bash
# Symbol guard: every carried `thunk!(NAME` must be exported by the MPI library the scenarios
# loaded. A function that is a C macro there (e.g. Open MPI's MPI_Aint_add) has no symbol and
# would fail at its first call. Usage: ci/check-native-symbols.sh <scenario-output-log>
#
# It cannot pass while checking nothing: a reported library whose path cannot be parsed, a
# failing `nm`, or an empty thunk list all fail. The only skip is the scenario's explicit
# "no MPI library found" report (a standalone run on a host without MPI).
set -euo pipefail

log=${1:?usage: check-native-symbols.sh <scenario-output-log>}
sources=${NATIVE_THUNK_SOURCES:-"mpi-native-sys/src/functions.rs mpi-native-sys/src/generated_thunks.rs"}

if grep -q 'no MPI library found' "${log}"; then
  echo "scenarios reported no MPI library; skipping the symbol guard"
  exit 0
fi

library=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${log}" | head -n 1)
if [ -z "${library}" ]; then
  echo "symbol guard: no 'MPI library: <path> (<family>), N ranks' line in ${log}" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "${tmp}"' EXIT

nm -D --defined-only "${library}" >"${tmp}/nm.txt"
awk '{print $NF}' "${tmp}/nm.txt" | sed 's/@.*//' | sort -u >"${tmp}/exports"

# shellcheck disable=SC2086
grep -ho 'thunk!([A-Za-z0-9_]*' ${sources} >"${tmp}/raw" || true
sed 's/thunk!(//' "${tmp}/raw" | sort -u >"${tmp}/carried"
if [ ! -s "${tmp}/carried" ] || [ ! -s "${tmp}/exports" ]; then
  echo "symbol guard: empty thunk list or empty export list; nothing was checked" >&2
  exit 1
fi

comm -23 "${tmp}/carried" "${tmp}/exports" >"${tmp}/missing"
if [ -s "${tmp}/missing" ]; then
  echo "thunks not exported by ${library}:" >&2
  cat "${tmp}/missing" >&2
  exit 1
fi
echo "all $(wc -l <"${tmp}/carried" | tr -d ' ') carried thunk symbols exported by ${library}"
