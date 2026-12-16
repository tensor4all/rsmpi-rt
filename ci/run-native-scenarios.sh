#!/bin/sh
# Run the `mpi-native-sys-backend` checks against whatever MPI library is installed:
#
#   1. the unit tests of `mpi-native-sys` (no MPI library needed),
#   2. the host-initialized scenario test `tests/native_collectives.rs` under `mpiexec` with 2 and
#      4 ranks. It must exit 0 on every rank: every scenario `ok` and no unexpected stub hit,
#   3. the symbol guard (ci/check-native-symbols.sh) on the main run's library,
#   4. the pre-MPI_Init failure reproduction and the `MPI_Abort` scenarios
#      (`tests/native_abort.rs`),
#   5. `tests/native_not_exported.rs`: a carried function the library lacks raises
#      `UnsupportedMpiCall` (`NotExported`), shown on a copy of the library in which
#      ci/hide-symbol.py hides two carried names, next to a control run on the original.
#   6. `tests/native_not_loaded.rs`: a carried call with no loadable library raises
#      `UnsupportedMpiCall` (`NotLoaded`). It needs no MPI library and no launcher, so it never skips.
#   7. `tests/native_derive_host.rs`: `#[derive(Equivalence)]` in a process whose host initialized
#      MPI (built with the `derive` feature, under `mpiexec` with 2 and 4 ranks).
#   8. only with RSMPI_NATIVE_VALGRIND=1 (the MPICH legs): the scenario `w_collectives` under
#      valgrind memcheck with 2 and 4 ranks, which fails on any memory error valgrind reports.
#
# Environment:
#   MPIEXEC          launcher to use (default: mpiexec)
#   MPI_NATIVE_LIB   path of the MPI library to load, e.g. a user-local MPICH; unset means the
#                    soname search finds the system library
#   RSMPI_NATIVE_EXPECT_FAMILY
#                    mpich-abi, openmpi-abi or standard-abi: the scenarios fail unless the
#                    loader resolved this family (and when no library is found at all)
#   RSMPI_NATIVE_VALGRIND
#                    1 runs the valgrind stage (needs valgrind on PATH, fails without it); unset
#                    or any other value skips the stage

set -e

# enable oversubscribing for Open-MPI 4.x
export OMPI_MCA_rmaps_base_oversubscribe=1
# Open-MPI 5.x: https://github.com/open-mpi/ompi/issues/8955#issuecomment-846272943
export PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe

MPIEXEC="${MPIEXEC:-mpiexec}"

# The Open MPI major version, the declarations of what a leg cannot do for dynamic processes
# (RSMPI_NATIVE_NO_DYNAMIC_PROCESSES, RSMPI_NATIVE_NO_OPEN_PORT, checked there against the leg they
# were written for) and the one rule for `MPI_Comm_spawn_multiple` on Open MPI 5.x. Step B of the
# scenario `dynamic_processes` is left out exactly where that rule says so, never by a variable
# that the caller sets: an inherited one is cleared first.
. "$(dirname "$0")/examples-common.sh"
unset RSMPI_NATIVE_NO_SPAWN_MULTIPLE
if [ -z "${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES:-}" ] && spawn_multiple_reason >/dev/null; then
  RSMPI_NATIVE_NO_SPAWN_MULTIPLE=$(spawn_multiple_reason)
  export RSMPI_NATIVE_NO_SPAWN_MULTIPLE
fi

cargo test -p mpi-native-sys

# A test binary's path comes from cargo's JSON messages: the `executable` field of the
# compiler artifact of the named test target.
# The features default to the backend alone; `find_binary_features` names more for one call.
find_binary() {
  messages=$(cargo test --no-default-features --features "${find_binary_features:-mpi-native-sys-backend}" \
    --test "$1" --no-run --message-format=json)
  if command -v jq >/dev/null 2>&1; then
    found=$(printf '%s\n' "${messages}" | jq -r --arg n "$1" \
      'select(.reason == "compiler-artifact" and .target.name == $n and .executable != null) | .executable' |
      tail -n 1)
  else
    found=$(printf '%s\n' "${messages}" |
      grep "\"name\":\"$1\"" |
      sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' |
      tail -n 1)
  fi
  if [ -z "${found}" ] || [ ! -x "${found}" ]; then
    echo "could not find the $1 test binary (got: '${found}')" >&2
    exit 1
  fi
  printf '%s' "${found}"
}

# The skip marker is read from the Rust source, the single place that defines it. An empty read
# would make the skip match every empty line, so it fails the script.
read_marker() {
  marker=$(sed -n 's/^const SKIP_MARKER: &str = "\(.*\)";$/\1/p' "$1")
  if [ -z "${marker}" ]; then
    echo "could not read SKIP_MARKER from $1" >&2
    exit 1
  fi
  printf '%s' "${marker}"
}

# The record check of one stage, on that stage's own log. The binaries print one
# `MPI library: <path> (<family>), N ranks` record (rank 0 only, after `MPI_Init_thread`).
# Fails closed:
#   - a log without a record fails, except where the stage allows it by design (`absent_ok`: the
#     pre-MPI_Init stage, where rank 0 dies before it could print one, and the standalone abort
#     stage, whose own rule is in check_standalone_abort) or on the one skip path, the shared
#     decision `no_mpi_library` below together with the binary's skip marker as a whole line
#     (`grep -qxF`, the contract of ci/check-native-symbols.sh);
#   - with RSMPI_NATIVE_EXPECT_FAMILY set, every record must name that family, so a leg cannot
#     pass on another library, whatever launcher it used (the 24.04 MPICH leg is launched by
#     ci/mpiexec-via-openmpi.sh and still has to show `(mpich-abi)`);
#   - every record must say exactly the number of ranks the launcher was asked for: a launcher
#     that does not connect the processes starts each one as a singleton, and a scenario that
#     needs only one rank would still pass.
# Usage: check_record <log> <ranks> <what> <absent_ok: 0|1>
check_record() {
  record_log=$1
  expected_ranks=$2
  what=$3
  absent_ok=$4
  if ! grep -aq '^MPI library: ' "${record_log}"; then
    if [ "${no_mpi_library:-0}" -eq 1 ] && grep -aqxF "${collectives_skip_marker}" "${record_log}"; then
      return 0
    fi
    [ "${absent_ok}" -eq 1 ] && return 0
    echo "${what}: no 'MPI library: <path> (<family>), N ranks' record in the log" >&2
    exit 1
  fi
  if [ -n "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
    grep -a '^MPI library: ' "${record_log}" |
    grep -avqF " (${RSMPI_NATIVE_EXPECT_FAMILY}), "; then
    echo "${what}: a library record does not name the expected family ${RSMPI_NATIVE_EXPECT_FAMILY}:" >&2
    grep -a '^MPI library: ' "${record_log}" >&2
    exit 1
  fi
  if grep -a '^MPI library: ' "${record_log}" |
    grep -avqE ", ${expected_ranks} ranks(,|\$)"; then
    echo "${what}: launched with -n ${expected_ranks}, but the library record says otherwise:" >&2
    grep -a '^MPI library: ' "${record_log}" >&2
    echo "(the launcher did not connect the processes into one job)" >&2
    exit 1
  fi
}

# The NOT EXERCISED check of one main run, on that run's own log. A scenario that cannot run its
# check on this library or rank count prints `rank N: <scenario>: NOT EXERCISED: <reason>` and
# still counts as passed, so without this check a leg could silently stop exercising a check. No
# x86_64 leg prints such a line today (the run linked in the PR text), so every one is a failure;
# a library that legitimately lacks a check must add an explicit allowance here in the same
# change.
# The match is the substring `: NOT EXERCISED:` anywhere in a line (`grep -aF`), not anchored on
# `rank N:`, so a launcher prefix or interleaved output cannot hide it, and every rank's lines are
# read. Only the two main runs are scanned: the pre-MPI_Init stage runs only `all_gather` and
# native_abort runs no scenario, and neither has a NOT EXERCISED branch. The log is the file the
# run's output was redirected to and check_record has just read it, but a missing or unreadable
# log fails here too (grep status 2) rather than count as "no line".
#
# The one allowance, ne_allowed below: `all_reduce_long_double` encodes the layout of `long
# double` only for x86-64 (x87 80-bit extended precision), and on any other target it prints
# this line instead of guessing a layout (tests/native_collectives.rs). So on a host whose
# `uname -m` is not x86_64 (an aarch64 runner, where `long double` is IEEE binary128; encoding
# it is the sub-issue proposed on #17) that one line, once per log, is not a failure. On
# x86_64 it still fails: there the scenario runs, and the line would mean it stopped. Every
# other NOT EXERCISED line fails on every host. The match is on the whole text of the line: a
# line that ends with it, and whose prefix has no `NOT EXERCISED` of its own (so a launcher
# prefix is tolerated like in the scan above, but merged output of two ranks is not), not on a
# part of the reason. The allowance goes when the binary128 layout is encoded. macOS needs no
# allowance and no change: the native backend is Linux-only (`detect_in_process` in
# mpi-native-sys/src/loader.rs), so a run there prints the skip marker and no scenario runs
# (nothing to scan), or fails earlier when a family is expected.
ne_allowed="rank 0: all_reduce_long_double: NOT EXERCISED: long double layout of this target is not encoded"
# Filter: copy stdin to stdout without the first line that ends with ne_allowed. A function of
# its own because a `case` inside `$(...)` does not parse in the bash 3.2 of macOS's /bin/sh.
drop_allowed_not_exercised() {
  seen=0
  while IFS= read -r ne_line; do
    case "${ne_line}" in
    *"${ne_allowed}")
      # What precedes the text must not hide another line (two ranks' output merged onto one
      # line): only that one allowed line is dropped.
      ne_before=${ne_line%"${ne_allowed}"}
      case "${ne_before}" in
      *"NOT EXERCISED"*) ;;
      *)
        if [ "${seen}" -eq 0 ]; then
          seen=1
          continue
        fi
        ;;
      esac
      ;;
    esac
    printf '%s\n' "${ne_line}"
  done
}
# Usage: check_not_exercised <log> <what>
check_not_exercised() {
  ne_log=$1
  ne_what=$2
  ne_rc=0
  ne_lines=$(grep -aF ': NOT EXERCISED:' "${ne_log}") || ne_rc=$?
  case "${ne_rc}" in
  1) return 0 ;;
  0)
    if [ "$(uname -m)" != x86_64 ]; then
      ne_lines=$(printf '%s\n' "${ne_lines}" | drop_allowed_not_exercised)
      if [ -z "${ne_lines}" ]; then
        echo "${ne_what}: allowed: '${ne_allowed}' (host $(uname -m) is not x86_64)"
        return 0
      fi
    fi
    echo "${ne_what}: a scenario did not exercise its check (NOT EXERCISED), which no leg is allowed to do:" >&2
    printf '%s\n' "${ne_lines}" >&2
    exit 1
    ;;
  *)
    echo "${ne_what}: could not scan ${ne_log} for NOT EXERCISED lines (grep status ${ne_rc})" >&2
    exit 1
    ;;
  esac
}

# The scenario `dynamic_processes` of one main run, on that run's own log. Its `ok` line is printed
# by every rank whether or not a part was left out, so what was left out is checked here:
#   - the declared leave-outs (RSMPI_NATIVE_NO_DYNAMIC_PROCESSES for all of it, RSMPI_NATIVE_NO_SPAWN_MULTIPLE
#     for step B, RSMPI_NATIVE_NO_OPEN_PORT for step C) each need exactly one stated line per rank,
#     with the reason of the variable, and the lines of a part that is not left out must not appear;
#   - everything that is not left out needs the `ok` line of every child process, with its exact count
#     (2 spawned by `MPI_Comm_spawn` with arguments and 2 without, 2 + 1 of the two commands of
#     `MPI_Comm_spawn_multiple` and 3 without arguments), and no child may report a failure.
# A child that fails or never starts therefore fails the run here as well as in the parents' step.
# Usage: check_dynamic_processes <log> <ranks>
count_rank_lines() {
  # The number of lines `rank <r>: <text>` of the log, the text matched whole.
  sed -n 's/^rank [0-9][0-9]*: //p' "$1" | grep -acxF -- "$2" || true
}
count_child_lines() {
  grep -acE "^child $1 rank [0-9]+: ok\$" "$2" || true
}
require_count() {
  # Usage: require_count <what> <found> <expected>
  if [ "$2" -ne "$3" ]; then
    echo "dynamic_processes: $1: found $2, expected $3" >&2
    exit 1
  fi
}
check_dynamic_processes() {
  dp_log=$1
  dp_n=$2
  require_count "'dynamic_processes: ok' lines" "$(count_rank_lines "${dp_log}" "dynamic_processes: ok")" "${dp_n}"
  require_count "child failure lines" "$(grep -acE '^child .*FAILED' "${dp_log}" || true)" 0
  if [ -n "${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES:-}" ]; then
    require_count "'left out' lines of the whole scenario" \
      "$(count_rank_lines "${dp_log}" "dynamic_processes: left out on this leg: ${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES}")" "${dp_n}"
    require_count "child lines (the scenario is left out)" "$(grep -ac '^child ' "${dp_log}" || true)" 0
    echo "dynamic_processes (-n ${dp_n}): left out on this leg: ${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES}"
    return 0
  fi
  require_count "'left out' lines of the whole scenario" \
    "$(count_rank_lines "${dp_log}" "dynamic_processes: left out on this leg: ")" 0
  require_count "child lines 'spawn'" "$(count_child_lines spawn "${dp_log}")" 2
  require_count "child lines 'spawn-noargv'" "$(count_child_lines spawn-noargv "${dp_log}")" 2
  b_line="dynamic_processes: step B (MPI_Comm_spawn_multiple) left out on this leg: ${RSMPI_NATIVE_NO_SPAWN_MULTIPLE:-}"
  if [ -n "${RSMPI_NATIVE_NO_SPAWN_MULTIPLE:-}" ]; then
    require_count "'step B left out' lines" "$(count_rank_lines "${dp_log}" "${b_line}")" "${dp_n}"
    for tag in multi0 multi1 multi-noargv; do
      require_count "child lines '${tag}' (step B is left out)" "$(count_child_lines "${tag}" "${dp_log}")" 0
    done
  else
    require_count "'step B left out' lines" \
      "$(sed -n 's/^rank [0-9][0-9]*: //p' "${dp_log}" | grep -ac '^dynamic_processes: step B ' || true)" 0
    require_count "child lines 'multi0'" "$(count_child_lines multi0 "${dp_log}")" 2
    require_count "child lines 'multi1'" "$(count_child_lines multi1 "${dp_log}")" 1
    require_count "child lines 'multi-noargv'" "$(count_child_lines multi-noargv "${dp_log}")" 3
  fi
  c_line="dynamic_processes: step C (MPI_Open_port, accept, connect) left out on this leg: ${RSMPI_NATIVE_NO_OPEN_PORT:-}"
  if [ -n "${RSMPI_NATIVE_NO_OPEN_PORT:-}" ]; then
    require_count "'step C left out' lines" "$(count_rank_lines "${dp_log}" "${c_line}")" "${dp_n}"
  else
    require_count "'step C left out' lines" \
      "$(sed -n 's/^rank [0-9][0-9]*: //p' "${dp_log}" | grep -ac '^dynamic_processes: step C ' || true)" 0
  fi
  echo "dynamic_processes (-n ${dp_n}): every part ran or is stated as left out; children's ok lines as required"
}

TIMEOUT=$(command -v timeout || command -v gtimeout || true)
if [ -z "${TIMEOUT}" ]; then
  echo "neither timeout nor gtimeout found" >&2
  exit 1
fi

# `complex` is on for this binary: the scenario `complex32_round_trip` exists only with it, and
# the loop below requires its `ok` line from every rank.
binary=$(find_binary_features=mpi-native-sys-backend,complex find_binary native_collectives)
echo "scenario binary: ${binary}"
echo "launcher: ${MPIEXEC}; MPI_NATIVE_LIB=${MPI_NATIVE_LIB:-<unset>}; RSMPI_NATIVE_EXPECT_FAMILY=${RSMPI_NATIVE_EXPECT_FAMILY:-<unset>}"

# One log file per stage: a stage's decisions (skip, pass, fail) only ever read the output of its
# own launcher run, never a leftover of an earlier stage.
log=$(mktemp)
preinit_log=$(mktemp)
abort_log=$(mktemp)
notexp_log=$(mktemp)
vg_log=$(mktemp)
trap 'rm -f "${log}" "${preinit_log}" "${abort_log}" "${notexp_log}" "${vg_log}"; [ -z "${marker_dir:-}" ] || rm -rf "${marker_dir}"; [ -z "${patched_dir:-}" ] || rm -rf "${patched_dir}"; [ -z "${vg_dir:-}" ] || rm -rf "${vg_dir}"' EXIT
# The expected export set of the four `MPIX_Query_*` extensions, for the scenario `mpix_query`
# (RSMPI_NATIVE_EXPECT_MPIX, a space-separated list that may be empty). It comes from
# `nm -D --defined-only` on the library the scenarios load, not from the loader's `dlsym`, so the
# scenario compares two independent answers. The library path is the one a short first run
# reports (`MPI library: <path> (<family>), N ranks`, the form `ci/check-native-symbols.sh` reads).
# Fails closed: a record that cannot be parsed, an `nm` that fails or prints nothing, ends the
# script. The one skip is the standalone run on a host without MPI (no family expected, the
# binary's skip marker), where the main runs skip too and the variable stays unset.
mpix_names="MPIX_Query_cuda_support MPIX_Query_hip_support MPIX_Query_rocm_support MPIX_Query_ze_support"
discover_log=$(mktemp)
discover_rc=0
"${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${binary}" all_gather >"${discover_log}" 2>&1 || discover_rc=$?
cat "${discover_log}"
if [ "${discover_rc}" -ne 0 ]; then
  echo "the library discovery run failed (status ${discover_rc})" >&2
  rm -f "${discover_log}"
  exit "${discover_rc}"
fi
discovered=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${discover_log}" | head -n 1)
if [ -z "${discovered}" ] && [ -z "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
  grep -aqxF "$(read_marker tests/native_collectives.rs)" "${discover_log}"; then
  echo "no MPI library found; RSMPI_NATIVE_EXPECT_MPIX stays unset"
elif [ -z "${discovered}" ]; then
  echo "no 'MPI library: <path> (<family>), N ranks' record in the discovery run" >&2
  rm -f "${discover_log}"
  exit 1
else
  nm_out=$(mktemp)
  nm -D --defined-only "${discovered}" >"${nm_out}" || {
    echo "nm -D --defined-only failed on ${discovered}" >&2
    rm -f "${discover_log}" "${nm_out}"
    exit 1
  }
  nm_exports=$(awk '{print $NF}' "${nm_out}" | sed 's/@.*//' | sort -u)
  rm -f "${nm_out}"
  if [ -z "${nm_exports}" ]; then
    echo "nm -D --defined-only printed no symbol of ${discovered}" >&2
    rm -f "${discover_log}"
    exit 1
  fi
  mpix_expected=
  for name in ${mpix_names}; do
    if printf '%s\n' "${nm_exports}" | grep -qxF "${name}"; then
      mpix_expected="${mpix_expected} ${name}"
    fi
  done
  export RSMPI_NATIVE_EXPECT_MPIX="${mpix_expected# }"
  echo "nm: ${discovered} defines: ${RSMPI_NATIVE_EXPECT_MPIX:-<none of the four MPIX_Query_* names>}"
fi
rm -f "${discover_log}"

# The skip decision, made once from the first main run and shared by every later run and stage:
# no MPI library at all (the scenario binary printed its skip marker, no `MPI library:` record,
# and no family is expected). The later stages skip on it and never decide on their own, so a
# stage cannot skip while another one fails on the same machine, and when a library was found
# no stage may skip (check_record fails a run without a record then).
collectives_skip_marker=$(read_marker tests/native_collectives.rs)
no_mpi_library=
for n in 2 4; do
  echo "--- ${MPIEXEC} -n ${n}"
  rc=0
  "${TIMEOUT}" 120 "${MPIEXEC}" -n "${n}" "${binary}" >"${log}" 2>&1 || rc=$?
  cat "${log}"
  if [ "${rc}" -ne 0 ]; then
    if [ "${rc}" -eq 124 ]; then
      echo "native_collectives (-n ${n}) timed out after 120s" >&2
    fi
    exit "${rc}"
  fi
  if [ -z "${no_mpi_library}" ]; then
    no_mpi_library=0
    if [ -z "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
      ! grep -aq '^MPI library: ' "${log}" &&
      grep -aqxF "${collectives_skip_marker}" "${log}"; then
      no_mpi_library=1
    fi
  fi
  check_record "${log}" "${n}" "native_collectives" 0
  check_not_exercised "${log}" "native_collectives (-n ${n})"
  # Every rank reports `ok` for the two scenarios whose presence depends on the build or on the
  # environment (`mpix_query` needs the nm-derived set, `complex32_round_trip` the `complex`
  # feature): a leg that dropped either fails here instead of passing without it.
  if [ "${no_mpi_library}" -eq 0 ]; then
    for scenario in mpix_query complex32_round_trip; do
      found_ok=$(grep -acE "^rank [0-9]+: ${scenario}: ok\$" "${log}" || true)
      if [ "${found_ok}" -ne "${n}" ]; then
        echo "native_collectives (-n ${n}): expected ${n} '${scenario}: ok' lines, found ${found_ok}" >&2
        exit 1
      fi
    done
    check_dynamic_processes "${log}" "${n}"
    grep -a '^mpix_query: ' "${log}" | sort | uniq -c
  fi
done
echo "native scenarios passed on 2 and 4 ranks"

# Symbol guard: every carried thunk must be exported by the library the scenarios loaded.
ci/check-native-symbols.sh "${log}"

# The valgrind stage (RSMPI_NATIVE_VALGRIND=1, the MPICH legs): `w_collectives` under memcheck.
# On the MPICH ABI the backend keeps the narrowed datatype arrays of `MPI_Ialltoallw` and
# `MPI_Ineighbor_alltoallw` until the request completes (mpi-native-sys/src/held.rs). The stage
# guards against a late read of a freed array if one happens: memcheck runs libmpi's own loads,
# which a Rust-side check cannot see. A clean run does not show that the library never reads
# late; a mutation (a deliberate late read) shows that the stage catches one.
#
# Flags: `--undef-value-errors=no` drops every report of an uninitialised value, in Rust and in
# the MPI library (the UCX wire-up of some images reports them on clean runs); invalid reads,
# invalid writes and invalid frees stay errors. `--leak-check=no`: leaks are not checked
# (`held_datatype_arrays()` is the check for the table). `--error-exitcode=99` makes an error
# valgrind found a nonzero status of the rank. Only `w_collectives` runs, because valgrind's x87
# emulation fails `all_reduce_long_double`.
#
# Fails closed, with every log printed: valgrind missing while the stage is enabled, a launcher
# status other than 0 (99 is an error valgrind found), a failed `check_record`, not exactly `n`
# valgrind logs, a log without `ERROR SUMMARY: 0 errors from 0 contexts`, and not `n` lines
# `rank <r>: w_collectives: ok` (one per rank). It skips only on the shared `no_mpi_library`
# decision.
run_valgrind_scenario() {
  if [ "${RSMPI_NATIVE_VALGRIND:-}" != 1 ]; then
    return 0
  fi
  if [ "${no_mpi_library}" -eq 1 ]; then
    echo "no MPI library found; skipping the valgrind stage"
    return 0
  fi
  if ! command -v valgrind >/dev/null 2>&1; then
    echo "RSMPI_NATIVE_VALGRIND=1 but valgrind is not on PATH" >&2
    exit 1
  fi
  for n in 2 4; do
    vg_dir=$(mktemp -d)
    vg_fail() {
      echo "valgrind stage (-n ${n}): $1" >&2
      for vg_file in "${vg_dir}"/*; do
        [ -e "${vg_file}" ] || continue
        echo "=== ${vg_file}" >&2
        cat "${vg_file}" >&2
      done
      exit 1
    }
    echo "--- ${MPIEXEC} -n ${n} valgrind native_collectives w_collectives"
    rc=0
    "${TIMEOUT}" 300 env RSMPI_NATIVE_WATCHDOG_SECS=240 "${MPIEXEC}" -n "${n}" \
      valgrind --undef-value-errors=no --error-exitcode=99 --leak-check=no \
      --log-file="${vg_dir}/vg.%p" "${binary}" w_collectives >"${vg_log}" 2>&1 || rc=$?
    cat "${vg_log}"
    [ "${rc}" -eq 0 ] || vg_fail "launcher status ${rc} (99 is an error valgrind found, 124 a timeout)"
    check_record "${vg_log}" "${n}" "native_collectives under valgrind" 0
    vg_logs=$(find "${vg_dir}" -type f -name 'vg.*' | wc -l | tr -d ' ')
    [ "${vg_logs}" -eq "${n}" ] || vg_fail "expected ${n} valgrind logs, found ${vg_logs}"
    for vg_file in "${vg_dir}"/vg.*; do
      grep -aq 'ERROR SUMMARY: 0 errors from 0 contexts' "${vg_file}" ||
        vg_fail "${vg_file} lacks 'ERROR SUMMARY: 0 errors from 0 contexts'"
      grep -a 'ERROR SUMMARY' "${vg_file}"
    done
    vg_ok=$(grep -acE '^rank [0-9]+: w_collectives: ok$' "${vg_log}" || true)
    [ "${vg_ok}" -eq "${n}" ] || vg_fail "expected ${n} 'w_collectives: ok' lines, found ${vg_ok}"
    echo "valgrind stage (-n ${n}): ${n} valgrind logs without errors and ${vg_ok} 'w_collectives: ok' lines"
    rm -rf "${vg_dir}"
    vg_dir=
  done
}
run_valgrind_scenario

# Pre-MPI_Init failure reproduction (issue #32): rank 0 exits 1 before `MPI_Init_thread` while
# rank 1 proceeds. The job must end by one of three documented endings; the outer cap alone
# is never enough:
#
#   Open MPI 4  the launcher tears the job down as soon as rank 0 is gone: launcher status 1
#               within seconds. Rank 0's own line may be lost in the teardown, so nothing but
#               the status is required.
#   MPICH       Hydra does not tear the job down; rank 1 waits in `MPI_Init_thread` until its
#               `init` watchdog exits 124, which Hydra reports as 125. Required: status 125,
#               rank 0's own line and rank 1's `watchdog: scenario init` line, line-initial.
#   Open MPI 5  prterun (PRRTE 3) reports the dead rank (`[host:pid] PMIX ERROR:
#               PMIX_ERR_UNREACH`, then `Abort is in progress`) but never exits: it leaves the
#               dead rank unreaped and ignores SIGTERM, so only the outer cap ends it (status
#               124, or 137 after SIGKILL). Measured on Open MPI 5.0.10 and on the CI runner.
#               Accepted only with that launcher report in the log, so a hang of a rank or a
#               launcher that printed nothing still fails.
#
# Anything else fails: status 0, 124/137 without the Open MPI 5 report, other statuses, a panic.
# A `watchdog:` line elsewhere in the log does not make a timeout acceptable.
#
# Watchdog deadline: 20s (override with RSMPI_NATIVE_WATCHDOG_SECS), above any job start on a
# CI runner (about 1s), so it cannot fire before rank 1 reaches `MPI_Init_thread`; it only
# ends the MPICH ending. The outer cap is 40s (+5s to SIGKILL), twice that.
run_preinit_fail_scenario() {
  if [ "${no_mpi_library}" -eq 1 ]; then
    echo "no MPI library found; skipping the pre-MPI_Init failure scenario"
    return 0
  fi
  echo "--- ${MPIEXEC} -n 2 native_collectives (RSMPI_NATIVE_PREINIT_FAIL=rank0)"
  rc=0
  RSMPI_NATIVE_PREINIT_FAIL=rank0 \
    RSMPI_NATIVE_WATCHDOG_SECS="${RSMPI_NATIVE_WATCHDOG_SECS:-20}" \
    "${TIMEOUT}" -k 5 40 "${MPIEXEC}" -n 2 "${binary}" all_gather >"${preinit_log}" 2>&1 || rc=$?
  cat "${preinit_log}"
  # Rank 0 dies before `MPI_Init_thread`, so no record is expected; one that does appear must
  # still name the expected family and the two ranks.
  check_record "${preinit_log}" 2 "native_collectives pre-MPI_Init" 1
  preinit_fail() {
    echo "native_collectives pre-MPI_Init failure: $1 (launcher status ${rc})" >&2
    exit 1
  }
  if grep -aq 'panicked at' "${preinit_log}"; then
    preinit_fail "a rank panicked instead of exiting 1"
  fi
  case "${rc}" in
  0) preinit_fail "mpiexec exited 0, expected nonzero" ;;
  124 | 137)
    grep -aq '^\[[^]]*\] PMIX ERROR: PMIX_ERR_UNREACH' "${preinit_log}" ||
      preinit_fail "the outer 40s cap ended the job and the launcher reported no dead rank: a hang"
    echo "native_collectives pre-MPI_Init failure: Open MPI 5 launcher reported the dead rank and did not exit; the cap ended it"
    ;;
  1)
    echo "native_collectives pre-MPI_Init failure: launcher tore the job down (status 1)"
    ;;
  125)
    grep -aq '^native_collectives: rank 0: RSMPI_NATIVE_PREINIT_FAIL=rank0: exiting before MPI_Init' "${preinit_log}" ||
      preinit_fail "missing rank 0 pre-MPI_Init exit message"
    grep -aq '^watchdog: scenario init exceeded [0-9][0-9]*s' "${preinit_log}" ||
      preinit_fail "status 125 without rank 1's init watchdog line"
    echo "native_collectives pre-MPI_Init failure: rank 1's init watchdog ended the job (status 125)"
    ;;
  *) preinit_fail "unexpected launcher status" ;;
  esac
}
run_preinit_fail_scenario

# `MPI_Abort` scenarios (tests/native_abort.rs), each run under a timeout so an abort that
# fails to stop the ranks fails the job instead of hanging it.
abort_binary=$(find_binary native_abort)
fail() {
  echo "native_abort: $1" >&2
  cat "${abort_log}" >&2
  exit 1
}
# Checks of the standalone run: launcher exit status ${1}, output in ${abort_log}, marker files in
# ${marker_dir}.
#
# The launcher's exit status must be the errorcode, 7. Open MPI's mpirun returns the exit status
# of the lowest rank that ended non-zero (its documented rule), and the MPI standard advises that
# a Unix environment handle MPI_Abort's errorcode "as a return errorcode from the main program"
# (MPI-4.1, section 11.4.2); it does not require it. Hydra documents nothing: 7 there is measured
# only, on every CI leg of both families. Anything else is a different ending: 139/134 a crash,
# 3 an orderly exit, 1 a launcher failure.
check_standalone_abort() {
  status=$1
  echo "native_abort: standalone launcher exit status ${status}"
  [ "${status}" -ne 0 ] || fail "standalone mode exited 0: MPI_Abort did not stop the job"
  [ "${status}" -ne 124 ] || fail "standalone mode timed out: MPI_Abort did not stop the job"
  [ "${status}" -ne 101 ] || fail "standalone mode exited 101: a panic, not the launcher, ended the job"
  [ "${status}" -eq 7 ] ||
    fail "standalone mode exited ${status}, expected the MPI_Abort errorcode 7 (a crash or another failure?)"
  [ "$(cat "${marker_dir}/reached" 2>/dev/null)" = "reached MPI_Abort with errorcode 7" ] ||
    fail "standalone mode: rank 0 never reached the call (no marker file)"
  set -- "${marker_dir}"/survived.r* "${marker_dir}"/panicked.r*
  for f in "$@"; do
    [ ! -e "${f}" ] || fail "standalone mode: ${f##*/} exists: a rank survived or panicked"
  done
  ! grep -aq 'survived' "${abort_log}" || fail "standalone mode: a rank survived MPI_Abort"
  ! grep -aEq 'panicked|UnsupportedMpiCall' "${abort_log}" ||
    fail "standalone mode: a panic, not the launcher, ended the job"
  # What the launcher added to our own lines (`rank N: ...`, `MPI library: ...`). Nothing means
  # its output was lost in the teardown, which the marker files and status 7 stand in for.
  launcher_lines=$(grep -av -e '^rank [0-9]*: ' -e '^MPI library: ' "${abort_log}" || true)
  # The record: when it came back it is checked in full (family, rank count). Missing is
  # accepted (#28: the ranks' forwarded output can be lost while the launcher's own report
  # survives); what decides then is the rule below: no launcher text at all, or the launcher's
  # report naming MPI_Abort and the errorcode.
  check_record "${abort_log}" 2 "native_abort standalone" 1
  if [ -z "${launcher_lines}" ]; then
    echo "native_abort: the launcher printed no abort report (output empty or only our own lines); relying on the marker files and the exit status ${status}"
    return 0
  fi
  # The launcher's abort report must name MPI_Abort and the code.
  printf '%s\n' "${launcher_lines}" | grep -aqi 'mpi_abort' ||
    fail "standalone mode: no launcher abort report naming MPI_Abort"
  printf '%s\n' "${launcher_lines}" | grep -aEqi '(errorcode:? |MPI_COMM_WORLD, )7\b' ||
    fail "standalone mode: the launcher's abort report does not show errorcode 7"
}

# A skip ends only this function (`return 0`), never the script, so a section added after it
# still runs.
run_abort_scenarios() {
  if [ "${no_mpi_library}" -eq 1 ]; then
    echo "no MPI library found; skipping the abort scenarios"
    return 0
  fi
  # host: the library is loaded before the backend looks; MPI_Abort must be refused and the job
  # must go on. Every rank exits 0 and reports it.
  echo "--- ${MPIEXEC} -n 2 native_abort host"
  rc=0
  "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${abort_binary}" host >"${abort_log}" 2>&1 || rc=$?
  cat "${abort_log}"
  check_record "${abort_log}" 2 "native_abort host" 0
  [ "${rc}" -eq 0 ] || fail "host mode exited ${rc}, expected 0"
  [ "$(grep -ac ': MPI_Abort refused, collectives after it ok$' "${abort_log}")" -eq 2 ] ||
    fail "host mode: both ranks must report the refusal and the later collectives"
  [ "$(grep -ac ': availability: MPI_Abort Unsupported(Refused) under a host$' "${abort_log}")" -eq 2 ] ||
    fail "host mode: both ranks must report that the query says MPI_Abort is refused"

  # standalone: the call is real. The job must be torn down by the launcher, not by a panic or a
  # crash, and no rank may get past the call. The launcher forwards stdout through pipes and can
  # lose it when the abort tears the job down (an empty log was seen on MPICH), so the facts
  # that must be proven come from files the ranks write and sync (RSMPI_ABORT_MARKER_DIR, see
  # tests/native_abort.rs); the launcher's own report is required whenever it came back at all.
  echo "--- ${MPIEXEC} -n 2 native_abort standalone"
  marker_dir=$(mktemp -d)
  rc=0
  RSMPI_ABORT_MARKER_DIR="${marker_dir}" \
    "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${abort_binary}" standalone >"${abort_log}" 2>&1 || rc=$?
  cat "${abort_log}"
  check_standalone_abort "${rc}"
  echo "native abort scenarios passed (host refused, standalone aborted)"
}
run_abort_scenarios

# A carried function the library does not export raises `UnsupportedMpiCall` (`NotExported`)
# (tests/native_not_exported.rs). No lane's library lacks a carried name (the symbol guard
# above fails if one does), so the patched run loads a copy of the main run's library in which
# ci/hide-symbol.py hides one `thunk!` name and one hand-written name; the control run calls the
# same two functions on the original. Patched and control share every line of the test, so the
# difference is the hidden names alone, and the record of the patched run must name the copy.
# The patched log never goes to the symbol guard (it would rightly fail).
run_not_exported_scenarios() {
  if [ "${no_mpi_library}" -eq 1 ]; then
    echo "no MPI library found; skipping the not-exported scenarios"
    return 0
  fi
  ne_fail() {
    echo "native_not_exported: $1" >&2
    cat "${notexp_log}" >&2
    exit 1
  }
  hidden="MPI_Comm_get_name MPI_Iprobe"
  ne_binary=$(find_binary native_not_exported)
  # The library of the main run (the same parse as ci/check-native-symbols.sh).
  ne_lib=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${log}" | head -n 1)
  [ -n "${ne_lib}" ] || ne_fail "no library path in the main run's record"
  patched_dir=$(mktemp -d)
  ne_copy="${patched_dir}/$(basename "${ne_lib}")"
  # shellcheck disable=SC2086
  python3 ci/hide-symbol.py "${ne_lib}" "${ne_copy}" ${hidden} || ne_fail "hide-symbol.py failed"

  echo "--- ${MPIEXEC} -n 2 native_not_exported (patched copy ${ne_copy}, hidden: ${hidden})"
  rc=0
  MPI_NATIVE_LIB="${ne_copy}" RSMPI_NATIVE_EXPECT_MISSING="${hidden}" \
    "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${ne_binary}" >"${notexp_log}" 2>&1 || rc=$?
  cat "${notexp_log}"
  check_record "${notexp_log}" 2 "native_not_exported patched" 0
  grep -aqF "MPI library: ${ne_copy} (" "${notexp_log}" ||
    ne_fail "the patched run did not load the copy"
  [ "${rc}" -eq 0 ] || ne_fail "patched run exited ${rc}, expected 0"
  for name in ${hidden}; do
    [ "$(grep -ac ": not_exported: ${name}: raised NotExported twice, counted\$" "${notexp_log}")" -eq 2 ] ||
      ne_fail "patched run: both ranks must report ${name} raised NotExported twice"
  done
  [ "$(grep -ac ': not_exported: availability: patched (both NotExported before and after the calls)$' "${notexp_log}")" -eq 2 ] ||
    ne_fail "patched run: both ranks must report the query's NotExported answers"

  echo "--- ${MPIEXEC} -n 2 native_not_exported (control, original library)"
  rc=0
  "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${ne_binary}" >"${notexp_log}" 2>&1 || rc=$?
  cat "${notexp_log}"
  check_record "${notexp_log}" 2 "native_not_exported control" 0
  [ "${rc}" -eq 0 ] || ne_fail "control run exited ${rc}, expected 0"
  [ "$(grep -ac ': not_exported: control: MPI_Comm_get_name MPI_Iprobe ran$' "${notexp_log}")" -eq 2 ] ||
    ne_fail "control run: both ranks must report that the two functions ran"
  [ "$(grep -ac ': not_exported: availability: control (both Available)$' "${notexp_log}")" -eq 2 ] ||
    ne_fail "control run: both ranks must report the query's Available answers"
  echo "native not-exported scenarios passed (patched copy raised, control ran)"
}
run_not_exported_scenarios

# A carried call made while no library can be loaded raises `UnsupportedMpiCall` (`NotLoaded`)
# with the call's own name (tests/native_not_loaded.rs). The test starts a child with
# MPI_NATIVE_LIB at a path that does not exist, so it needs neither a library nor a launcher and
# runs on every leg. It asserts its own results; the lines checked here show that the child ran
# the calls and that the check at the end ran.
run_not_loaded_scenario() {
  nl_log=$(mktemp)
  nl_binary=$(find_binary native_not_loaded)
  echo "--- native_not_loaded"
  rc=0
  "${TIMEOUT}" 120 "${nl_binary}" >"${nl_log}" 2>&1 || rc=$?
  cat "${nl_log}"
  if [ "${rc}" -ne 0 ]; then
    rm -f "${nl_log}"
    echo "native_not_loaded: exited ${rc}, expected 0" >&2
    exit 1
  fi
  for nl_name in Comm_rank Iprobe Abort COMM_WORLD IN_PLACE; do
    [ "$(grep -ac "^not_loaded: ${nl_name}: raised NotLoaded, counted\$" "${nl_log}")" -eq 1 ] || {
      rm -f "${nl_log}"
      echo "native_not_loaded: ${nl_name} was not reported as raised NotLoaded" >&2
      exit 1
    }
  done
  [ "$(grep -ac '^native_not_loaded: ok: 5 calls raised NotLoaded, LoadError text shown once$' "${nl_log}")" -eq 1 ] || {
    rm -f "${nl_log}"
    echo "native_not_loaded: the final check did not report ok" >&2
    exit 1
  }
  rm -f "${nl_log}"
  echo "native not-loaded scenario passed (five calls raised NotLoaded, the LoadError text shown once)"
}
run_not_loaded_scenario

# `#[derive(Equivalence)]` where a host initialized MPI (tests/native_derive_host.rs, built with
# the `derive` feature). The binary asserts its own results; the script requires every rank to
# print each of the three `ok` lines, so a step that stopped running fails the leg. No library
# is a skip only through the shared decision and the binary's own marker (check_record).
run_derive_host_scenarios() {
  if [ "${no_mpi_library}" -eq 1 ]; then
    echo "no MPI library found; skipping the derive host scenarios"
    return 0
  fi
  dh_log=$(mktemp)
  dh_binary=$(find_binary_features=mpi-native-sys-backend,derive find_binary native_derive_host)
  for n in 2 4; do
    echo "--- ${MPIEXEC} -n ${n} native_derive_host"
    rc=0
    "${TIMEOUT}" 120 "${MPIEXEC}" -n "${n}" "${dh_binary}" >"${dh_log}" 2>&1 || rc=$?
    cat "${dh_log}"
    dh_fail() {
      echo "native_derive_host (-n ${n}): $1" >&2
      rm -f "${dh_log}"
      exit 1
    }
    check_record "${dh_log}" "${n}" "native_derive_host" 0
    [ "${rc}" -eq 0 ] || dh_fail "exited ${rc}, expected 0"
    for dh_line in \
      ': derive_host: ok: point-to-point and all-gather of a derived struct, every field checked$' \
      ': derive_host: ok: a non-main thread is refused below Multiple, a built type is usable$' \
      ': derive_host: ok: the pre-init and post-finalize panics are unchanged$'; do
      [ "$(grep -ac "${dh_line}" "${dh_log}")" -eq "${n}" ] ||
        dh_fail "every rank must report: ${dh_line}"
    done
  done
  rm -f "${dh_log}"
  echo "native derive host scenarios passed (2 and 4 ranks)"
}
run_derive_host_scenarios
