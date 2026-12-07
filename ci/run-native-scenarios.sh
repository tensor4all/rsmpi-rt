#!/bin/sh
# Run the `mpi-native-sys-backend` checks against whatever MPI library is installed:
#
#   1. the unit tests of `mpi-native-sys` (no MPI library needed),
#   2. the host-initialized scenario test `tests/native_collectives.rs` under `mpiexec` with 2 and
#      4 ranks. It must exit 0 on every rank: every scenario `ok` and zero stub hits.
#
# Environment:
#   MPIEXEC          launcher to use (default: mpiexec)
#   MPI_NATIVE_LIB   path of the MPI library to load, e.g. a user-local MPICH; unset means the
#                    soname search finds the system library
#   RSMPI_NATIVE_EXPECT_FAMILY
#                    mpich-abi, openmpi-abi or standard-abi: the scenarios fail unless the
#                    loader resolved this family (and when no library is found at all)

set -e

# enable oversubscribing for Open-MPI 4.x
export OMPI_MCA_rmaps_base_oversubscribe=1
# Open-MPI 5.x: https://github.com/open-mpi/ompi/issues/8955#issuecomment-846272943
export PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe

MPIEXEC="${MPIEXEC:-mpiexec}"

cargo test -p mpi-native-sys

# A test binary's path comes from cargo's JSON messages: the `executable` field of the
# compiler artifact of the named test target.
find_binary() {
  messages=$(cargo test --no-default-features --features mpi-native-sys-backend \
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

TIMEOUT=$(command -v timeout || command -v gtimeout || true)
if [ -z "${TIMEOUT}" ]; then
  echo "neither timeout nor gtimeout found" >&2
  exit 1
fi

binary=$(find_binary native_collectives)
echo "scenario binary: ${binary}"
echo "launcher: ${MPIEXEC}; MPI_NATIVE_LIB=${MPI_NATIVE_LIB:-<unset>}; RSMPI_NATIVE_EXPECT_FAMILY=${RSMPI_NATIVE_EXPECT_FAMILY:-<unset>}"

log=$(mktemp)
trap 'rm -f "${log}"; [ -z "${marker_dir:-}" ] || rm -rf "${marker_dir}"' EXIT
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
done
echo "native scenarios passed on 2 and 4 ranks"

# Symbol guard: every carried thunk must be exported by the library the scenarios loaded.
ci/check-native-symbols.sh "${log}"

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
collectives_skip_marker=$(sed -n 's/^const SKIP_MARKER: &str = "\(.*\)";$/\1/p' tests/native_collectives.rs)
if [ -z "${collectives_skip_marker}" ]; then
  echo "could not read SKIP_MARKER from tests/native_collectives.rs" >&2
  exit 1
fi
run_preinit_fail_scenario() {
  echo "--- ${MPIEXEC} -n 2 native_collectives (RSMPI_NATIVE_PREINIT_FAIL=rank0)"
  rc=0
  RSMPI_NATIVE_PREINIT_FAIL=rank0 \
    RSMPI_NATIVE_WATCHDOG_SECS="${RSMPI_NATIVE_WATCHDOG_SECS:-20}" \
    "${TIMEOUT}" -k 5 40 "${MPIEXEC}" -n 2 "${binary}" all_gather >"${log}" 2>&1 || rc=$?
  cat "${log}"
  if [ -z "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
    ! grep -aq '^MPI library: ' "${log}" &&
    grep -aqxF "${collectives_skip_marker}" "${log}"; then
    echo "no MPI library found; skipping the pre-MPI_Init failure scenario"
    return 0
  fi
  preinit_fail() {
    echo "native_collectives pre-MPI_Init failure: $1 (launcher status ${rc})" >&2
    exit 1
  }
  if grep -aq 'panicked at' "${log}"; then
    preinit_fail "a rank panicked instead of exiting 1"
  fi
  case "${rc}" in
  0) preinit_fail "mpiexec exited 0, expected nonzero" ;;
  124 | 137)
    grep -aq '^\[[^]]*\] PMIX ERROR: PMIX_ERR_UNREACH' "${log}" ||
      preinit_fail "the outer 40s cap ended the job and the launcher reported no dead rank: a hang"
    echo "native_collectives pre-MPI_Init failure: Open MPI 5 launcher reported the dead rank and did not exit; the cap ended it"
    ;;
  1)
    echo "native_collectives pre-MPI_Init failure: launcher tore the job down (status 1)"
    ;;
  125)
    grep -aq '^native_collectives: rank 0: RSMPI_NATIVE_PREINIT_FAIL=rank0: exiting before MPI_Init' "${log}" ||
      preinit_fail "missing rank 0 pre-MPI_Init exit message"
    grep -aq '^watchdog: scenario init exceeded [0-9][0-9]*s' "${log}" ||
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
  cat "${log}" >&2
  exit 1
}
# The marker text is read from the Rust source, the single place that defines it. An empty read
# would make the skip match every empty line, so it fails the script.
abort_skip_marker=$(sed -n 's/^const SKIP_MARKER: &str = "\(.*\)";$/\1/p' tests/native_abort.rs)
if [ -z "${abort_skip_marker}" ]; then
  echo "could not read SKIP_MARKER from tests/native_abort.rs" >&2
  exit 1
fi
# The only skip: the scenario's dedicated marker line, matched exactly (tests/native_abort.rs
# `SKIP_MARKER`), with no `MPI library:` record in the log and no family expected.
skipped() {
  [ -z "${RSMPI_NATIVE_EXPECT_FAMILY:-}" ] &&
    ! grep -aq '^MPI library: ' "${log}" &&
    grep -aqxF "${abort_skip_marker}" "${log}"
}

# Checks of the standalone run: launcher exit status ${1}, output in ${log}, marker files in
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
  ! grep -aq 'survived' "${log}" || fail "standalone mode: a rank survived MPI_Abort"
  ! grep -aEq 'panicked|UnsupportedMpiCall' "${log}" ||
    fail "standalone mode: a panic, not the launcher, ended the job"
  # What the launcher added to our own lines (`rank N: ...`, `MPI library: ...`). Nothing means
  # its output was lost in the teardown, which the marker files and status 7 stand in for.
  launcher_lines=$(grep -av -e '^rank [0-9]*: ' -e '^MPI library: ' "${log}" || true)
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
  # host: the library is loaded before the backend looks; MPI_Abort must be refused and the job
  # must go on. Every rank exits 0 and reports it.
  echo "--- ${MPIEXEC} -n 2 native_abort host"
  rc=0
  "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${abort_binary}" host >"${log}" 2>&1 || rc=$?
  cat "${log}"
  if skipped; then
    echo "no MPI library found; skipping the abort scenarios"
    return 0
  fi
  [ "${rc}" -eq 0 ] || fail "host mode exited ${rc}, expected 0"
  [ "$(grep -ac ': MPI_Abort refused, collectives after it ok$' "${log}")" -eq 2 ] ||
    fail "host mode: both ranks must report the refusal and the later collectives"

  # standalone: the call is real. The job must be torn down by the launcher, not by a panic or a
  # crash, and no rank may get past the call. The launcher forwards stdout through pipes and can
  # lose it when the abort tears the job down (an empty log was seen on MPICH), so the facts
  # that must be proven come from files the ranks write and sync (RSMPI_ABORT_MARKER_DIR, see
  # tests/native_abort.rs); the launcher's own report is required whenever it came back at all.
  echo "--- ${MPIEXEC} -n 2 native_abort standalone"
  marker_dir=$(mktemp -d)
  rc=0
  RSMPI_ABORT_MARKER_DIR="${marker_dir}" \
    "${TIMEOUT}" 120 "${MPIEXEC}" -n 2 "${abort_binary}" standalone >"${log}" 2>&1 || rc=$?
  cat "${log}"
  check_standalone_abort "${rc}"
  echo "native abort scenarios passed (host refused, standalone aborted)"
}
run_abort_scenarios
