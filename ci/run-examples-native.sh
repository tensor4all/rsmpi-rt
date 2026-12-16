#!/bin/sh
# Run every example under `mpi-native-sys-backend` (the standalone path: the MPI library is the
# one the loader finds, `MPI_NATIVE_LIB` or the soname search, as in ci/run-native-scenarios.sh),
# at 2 and 3 processes like ci/run-examples.sh, and compare the outcome with an explicit list of
# the examples that cannot pass yet.
#
# The stage fails closed. It fails when
#   - an example that is not on the expected list fails, times out, or exits non-zero on either
#     process count ("unexpected failure");
#   - an example on the list passes ("listed example passed"): a stub that is now carried must
#     take its example off the list in the same change, so the list shrinks on purpose;
#   - an example on the list fails at another stub than listed, at no stub at all, or at more
#     than one stub ("different stub"): the set of distinct `mpi_native_sys::stubs::MPI_*`
#     frames of all ranks' backtraces must be exactly the listed name;
#   - fewer or more examples are found than EXPECTED_COUNT, or a listed name is not an example;
#   - `simple` does not print one "process R of N" line per rank, N the process count asked for
#     (a launcher that does not connect the processes starts each one as a singleton).
#
# Success of an example is exit status 0 within the timeout: 25 of the 61 examples print nothing
# and check their results with assertions. Every run has a timeout, so a hang is reported as one.
# The stub name is read from the backtrace (RUST_BACKTRACE=1): the panic payload is a typed value
# that the default panic hook prints as `Box<dyn Any>`.
#
# Environment:
#   MPIEXEC          launcher to use (default: mpiexec)
#   MPI_NATIVE_LIB   path of the MPI library to load; unset means the soname search
#   EXAMPLE_TIMEOUT  seconds per run (default 120)

set -e

. "$(dirname "$0")/examples-common.sh"

MPIEXEC="${MPIEXEC:-mpiexec}"
EXAMPLE_TIMEOUT="${EXAMPLE_TIMEOUT:-120}"
FEATURES=mpi-native-sys-backend,user-operations,derive,complex

# The number of files in examples/. A change of the directory must change this number.
EXPECTED_COUNT=61

# The examples that cannot pass yet: `<example> <the one stub it reaches first>`, the same on every
# leg. spawn_multiple is skipped (not run) where skip_reason says so, and then counts as skipped.
# Areas: user-defined operations (callbacks): MPI_Op_create; attributes: MPI_Comm_create_keyval;
# dynamic processes: MPI_Comm_spawn, MPI_Comm_spawn_multiple.
EXPECTED_STUBS="
attributes MPI_Comm_create_keyval
immediate_reduce MPI_Op_create
reduce MPI_Op_create
spawn MPI_Comm_spawn
spawn_multiple MPI_Comm_spawn_multiple
"

log_dir=$(mktemp -d)
trap 'rm -rf "${log_dir}"' EXIT
log="${log_dir}/run.log"

export RUST_BACKTRACE=1

cargo build --examples --no-default-features --features "${FEATURES}"

examples=$(ls examples | sed "s/\\.rs\$//")
found=$(printf '%s\n' "${examples}" | wc -l | tr -d ' ')
failures=0
fail() {
  printf 'FAIL: %s\n' "$1"
  failures=$((failures + 1))
}

if [ "${found}" -ne "${EXPECTED_COUNT}" ]; then
  fail "found ${found} examples in examples/, the script expects ${EXPECTED_COUNT}: update EXPECTED_COUNT and the list on purpose"
fi
for listed in $(printf '%s\n' "${EXPECTED_STUBS}" | awk 'NF {print $1}'); do
  if ! printf '%s\n' "${examples}" | grep -qxF "${listed}"; then
    fail "${listed} is on the expected list but is not an example"
  fi
done

# Run one example on $2 processes, log in ${log}. Sets `rc`.
run_example() {
  rc=0
  timeout -s KILL "${EXAMPLE_TIMEOUT}" "${MPIEXEC}" -n "$2" "target/debug/examples/$1" \
    </dev/null >"${log}" 2>&1 || rc=$?
}

# The names a stub can panic under, read from the one call each stub makes. The extraction below
# keeps only these: ranks write their backtraces into the same log without synchronisation, so a
# line break can be lost and the next rank's `N: ` prefix or frame glued to a name (`MPI_Op_create`
# + `mpi_native_sys` -> `MPI_Op_creatempi_native_sys`, `MPI_Comm_spawn` + `4: ` ->
# `MPI_Comm_spawn4`; both seen on the ubuntu-26.04 MPICH leg). A token that is not a whole stub
# name is an interleaving artifact, not a second stub, and is dropped here; if that leaves no
# name at all, the run is repeated by the retry below.
stub_names="${log_dir}/stub-names"
grep -o 'crate::stub("MPI[A-Za-z0-9_]*")' mpi-native-sys/src/stubs.rs \
  | sed 's/^crate::stub("//; s/")$//' | sort -u >"${stub_names}"

# Distinct stubs of the log, one per line.
stubs_in_log() {
  grep -a -o 'mpi_native_sys::stubs::MPI[A-Za-z0-9_]*' "${log}" \
    | sed 's/.*:://' | grep -x -F -f "${stub_names}" | sort -u
}

num_ok=0
num_skipped=0
hit_list=""
num_hits=0

for example in ${examples}; do
  expected=$(printf '%s\n' "${EXPECTED_STUBS}" | awk -v e="${example}" '$1 == e {print $2}')
  if reason=$(skip_reason "${example}"); then
    printf 'example %s SKIPPED: %s\n' "${example}" "${reason}"
    num_skipped=$((num_skipped + 1))
    continue
  fi
  example_failed=0
  for n in 2 3; do
    run_example "${example}" "${n}"
    if [ -z "${expected}" ]; then
      if [ "${rc}" -ne 0 ]; then
        if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then what="timed out after ${EXAMPLE_TIMEOUT} s"; else what="exit status ${rc}"; fi
        fail "unexpected failure: ${example} on ${n} processes, ${what}; first lines of the output:"
        grep -a -v '^ *[0-9]*:\|^ *at ' "${log}" | head -n 8 | sed 's/^/    | /'
        example_failed=1
        break
      fi
      if [ "${example}" = simple ]; then
        lines=$(grep -a -c "^Hello parallel world from process [0-9]* of ${n}!\$" "${log}" || true)
        if [ "${lines}" -ne "${n}" ]; then
          fail "simple on ${n} processes printed ${lines} 'process R of ${n}' lines, expected ${n} (the processes are not one job)"
          example_failed=1
          break
        fi
      fi
    else
      if [ "${rc}" -eq 0 ]; then
        fail "listed example passed: ${example} on ${n} processes (listed at ${expected}); take it off the list"
        example_failed=1
        break
      fi
      got=$(stubs_in_log | tr '\n' ' ' | sed 's/ $//')
      # The ranks panic at the same time and the launcher can end the job while a rank still prints
      # its backtrace, so the stack frames can be cut off (seen on the Open MPI 5.0 leg: exit
      # status 101, `stack backtrace:` and no frame). Only that case, a failed run with no stub
      # frame at all, is run again, up to 3 runs in all; a run that names any stub is judged as it is,
      # and a run that never names one fails below.
      attempt=1
      while [ -z "${got}" ] && [ "${rc}" -ne 124 ] && [ "${rc}" -ne 137 ] && [ "${attempt}" -lt 3 ]; do
        attempt=$((attempt + 1))
        printf 'example %s on %d processes: no stub frame in the output (exit status %d), run %d of 3\n' \
          "${example}" "${n}" "${rc}" "${attempt}"
        run_example "${example}" "${n}"
        if [ "${rc}" -eq 0 ]; then break; fi
        got=$(stubs_in_log | tr '\n' ' ' | sed 's/ $//')
      done
      if [ "${rc}" -eq 0 ]; then
        fail "listed example passed: ${example} on ${n} processes (listed at ${expected}); take it off the list"
        example_failed=1
        break
      fi
      if [ "${got}" != "${expected}" ]; then
        if [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then what="timed out"; else what="exit status ${rc}"; fi
        fail "different stub: ${example} on ${n} processes ($what) reached '${got:-no stub}', the list says '${expected}'; first lines of the output:"
        grep -a -v '^ *[0-9]*:\|^ *at ' "${log}" | head -n 8 | sed 's/^/    | /'
        example_failed=1
        break
      fi
    fi
  done
  if [ "${example_failed}" -eq 0 ]; then
    if [ -z "${expected}" ]; then
      num_ok=$((num_ok + 1))
      printf 'example %s ok on 2 and 3 processes\n' "${example}"
    else
      num_hits=$((num_hits + 1))
      hit_list="${hit_list}${hit_list:+, }${example}: ${expected}"
      printf 'example %s: expected stub hit %s on 2 and 3 processes\n' "${example}" "${expected}"
    fi
  fi
done

printf 'examples under the native backend: %d ok, %d expected stub hits (%s), %d skipped\n' \
  "${num_ok}" "${num_hits}" "${hit_list}" "${num_skipped}"
if [ "${failures}" -ne 0 ]; then
  printf 'examples under the native backend: %d FAILURE(S)\n' "${failures}"
  exit 1
fi
