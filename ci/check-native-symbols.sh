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

library=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${log}" | head -n 1)

# The only skip is the scenario's own standalone report, whose text is the complete (two-line)
# message printed by tests/native_collectives.rs. A library record always wins over it.
if [ -z "${library}" ] &&
  grep -q '^no MPI library found (' "${log}" &&
  grep -q '); skipping the native collective scenarios$' "${log}"; then
  echo "scenarios reported no MPI library; skipping the symbol guard"
  exit 0
fi

if [ -z "${library}" ]; then
  echo "symbol guard: no 'MPI library: <path> (<family>), N ranks' line in ${log}" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "${tmp}"' EXIT

nm -D --defined-only "${library}" >"${tmp}/nm.txt"
awk '{print $NF}' "${tmp}/nm.txt" | sed 's/@.*//' | sort -u >"${tmp}/exports"

# Every source must be readable; grep status 1 (no match) is checked through the empty list
# below, status 2 (error) fails the script.
for source in ${sources}; do
  if [ ! -r "${source}" ]; then
    echo "symbol guard: thunk source ${source} is missing or unreadable" >&2
    exit 1
  fi
done
: >"${tmp}/raw"
for source in ${sources}; do
  status=0
  grep -ho 'thunk!([A-Za-z0-9_]*' "${source}" >>"${tmp}/raw" || status=$?
  if [ "${status}" -gt 1 ]; then
    echo "symbol guard: grep failed on ${source}" >&2
    exit 1
  fi
done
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
