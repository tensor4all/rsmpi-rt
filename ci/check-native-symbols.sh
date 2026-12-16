#!/bin/bash
# Symbol guard: every carried function must be exported by the MPI library the scenarios
# loaded. A function that is a C macro there (e.g. Open MPI's MPI_Aint_add) has no symbol and
# would fail at its first call. Usage: ci/check-native-symbols.sh <scenario-output-log>
#
# Carried names come from two forms in the sources: `thunk!(NAME` (generated and mechanical
# functions) and the literal `resolve(lib, "NAME")` of the hand-written functions. The source is
# read with whitespace collapsed, so a call that rustfmt breaks over lines is still seen. Any
# other `resolve(lib, ...)` argument is a hard failure (a name the guard cannot read would go
# unchecked), except `csym`, the macro-internal variable inside `thunk!` itself. Data symbols
# resolved through `addr("ompi_...")` in consts.rs are not functions and are not in the default
# source list: a missing one is already an error when the library loads.
#
# It cannot pass while checking nothing: a reported library whose path cannot be parsed, a
# failing `nm`, or an empty thunk list all fail. The only skip is the scenario's dedicated
# skip marker (a standalone run on a host without MPI, with no family expected).
set -euo pipefail

log=${1:?usage: check-native-symbols.sh <scenario-output-log>}
sources=${NATIVE_THUNK_SOURCES:-"mpi-native-sys/src/functions.rs mpi-native-sys/src/generated_thunks.rs"}

library=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${log}" | head -n 1)

# The only skip is the scenario's dedicated marker: one line that is exactly the text below,
# printed by tests/native_collectives.rs when no MPI library can be found. It is accepted only
# when no library record was parsed and no family is expected (RSMPI_NATIVE_EXPECT_FAMILY unset
# or empty: CI sets it, and there a missing library must fail). The text is read from `SKIP_MARKER` there.
skip_marker=$(sed -n 's/^const SKIP_MARKER: &str = "\(.*\)";$/\1/p' tests/native_collectives.rs)
if [ -z "${skip_marker}" ]; then
  echo "symbol guard: could not read SKIP_MARKER from tests/native_collectives.rs" >&2
  exit 1
fi
if [ -z "${library}" ] &&
  [ -z "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
  grep -qxF "${skip_marker}" "${log}"; then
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
sed 's/thunk!(//' "${tmp}/raw" | sort -u >"${tmp}/thunks"

# Hand-written functions: every `resolve(<anything>, ...)` call whatever its first argument is
# called, whitespace collapsed first; only the definition `fn resolve(...)` is excluded.
# Each step writes a file, so a failing grep is not hidden by the last command of a pipe.
: >"${tmp}/calls"
for source in ${sources}; do
  tr -s ' \t\n' ' ' <"${source}" >"${tmp}/flat"
  status=0
  grep -o '\(fn \)\{0,1\}resolve([^)]*)' "${tmp}/flat" >"${tmp}/found" || status=$?
  if [ "${status}" -gt 1 ]; then
    echo "symbol guard: grep failed on ${source}" >&2
    exit 1
  fi
  status=0
  grep -v '^fn ' "${tmp}/found" >"${tmp}/found2" || status=$?
  if [ "${status}" -gt 1 ]; then
    echo "symbol guard: grep failed on ${source}" >&2
    exit 1
  fi
  tr -d ' ' <"${tmp}/found2" | sed 's/,)$/)/' >>"${tmp}/calls"
done
status=0
grep -vE '^resolve\([A-Za-z_][A-Za-z0-9_]*,("[A-Za-z0-9_]+"|csym)\)$' "${tmp}/calls" >"${tmp}/unreadable" || status=$?
if [ "${status}" -gt 1 ]; then
  echo "symbol guard: grep failed on the resolve calls" >&2
  exit 1
fi
if [ -s "${tmp}/unreadable" ]; then
  echo "symbol guard: resolve call(s) with a name the guard cannot read:" >&2
  cat "${tmp}/unreadable" >&2
  exit 1
fi
sed -n 's/^resolve([A-Za-z_][A-Za-z0-9_]*,"\([A-Za-z0-9_]*\)")$/\1/p' "${tmp}/calls" | sort -u >"${tmp}/handwritten"
sort -u "${tmp}/thunks" "${tmp}/handwritten" >"${tmp}/carried"
if [ ! -s "${tmp}/carried" ] || [ ! -s "${tmp}/exports" ]; then
  echo "symbol guard: empty thunk list or empty export list; nothing was checked" >&2
  exit 1
fi

# The four `MPIX_Query_*` extensions are carried thunks that a library need not export; a
# missing one raises `NotExported` at the call. They are the only names left out of this check,
# and the scenario `mpix_query` checks each against `nm` (ci/run-native-scenarios.sh). All four
# must be among the thunks, so the exemption cannot outlive the names.
printf '%s\n' MPIX_Query_cuda_support MPIX_Query_hip_support MPIX_Query_rocm_support MPIX_Query_ze_support |
  sort >"${tmp}/optional"
if [ "$(comm -12 "${tmp}/carried" "${tmp}/optional" | wc -l | tr -d ' ')" -ne 4 ]; then
  echo "symbol guard: the four MPIX_Query_* names are not all among the carried thunks" >&2
  exit 1
fi
comm -23 "${tmp}/carried" "${tmp}/optional" >"${tmp}/required"
comm -23 "${tmp}/required" "${tmp}/exports" >"${tmp}/missing"
if [ -s "${tmp}/missing" ]; then
  echo "carried symbols not exported by ${library}:" >&2
  cat "${tmp}/missing" >&2
  exit 1
fi
echo "all $(wc -l <"${tmp}/required" | tr -d ' ') required carried symbols ($(wc -l <"${tmp}/thunks" | tr -d ' ') thunks, $(wc -l <"${tmp}/handwritten" | tr -d ' ') hand-written, minus the four optional MPIX_Query_* names) exported by ${library}"
