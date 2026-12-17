# Shared by ci/run-examples.sh and ci/run-examples-native.sh (sourced, not run): the oversubscribe
# settings, the Open MPI major version, and the one skip rule for examples.
# Sets ompi_major and ompi_desc, defines skip_reason <example>.

# enable oversubscribing for Open-MPI 4.x
export OMPI_MCA_rmaps_base_oversubscribe=1
# Open-MPI 5.x: https://github.com/open-mpi/ompi/issues/8955#issuecomment-846272943
export PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe

# Open MPI major version, empty for MPICH, Intel MPI and the rest. `mpiexec --version` is not used:
# under Open MPI 5.x on the hosted runner it prints only a missing-help-file message (seen in the
# diagnostics of rsmpi-rt#8), so ask `ompi_info`, and fall back to the launcher itself: in Open MPI 5.x
# `mpiexec` is a symlink to `prterun`, in 4.x to `orterun`.
ompi_desc=""
ompi_major=$(ompi_info --parsable 2>/dev/null | sed -n 's/^ompi:version:full:\([0-9][0-9]*\)\..*/\1/p' | head -n1)
if [ -n "${ompi_major}" ]; then
  ompi_desc="Open MPI $(ompi_info --parsable 2>/dev/null | sed -n 's/^ompi:version:full://p' | head -n1)"
else
  case "$(basename "$(readlink -f "$(command -v mpiexec)" 2>/dev/null)" 2>/dev/null)" in
    prterun|prte) ompi_major=5; ompi_desc="Open MPI 5.x (mpiexec is prterun)" ;;
  esac
fi

# What the dynamic-process calls cannot do on a leg is declared in `.github/workflows/native.yml`,
# one environment variable per thing, with the reason as its value (empty or unset: nothing is left
# out). They are limits of the library or the launcher of that leg, shown by the messages quoted in
# the pull request that carried the calls, not something the backend does:
#   RSMPI_NATIVE_NO_DYNAMIC_PROCESSES  every dynamic-process call: the scenario `dynamic_processes`
#                                      and the examples `spawn` and `spawn_multiple`
#   RSMPI_NATIVE_NO_OPEN_PORT          `MPI_Open_port` (so accept and connect): step C of the scenario
# A declaration is accepted only on the leg it was written for (the library family and the Ubuntu
# release below), so setting one on another leg fails the run instead of silently dropping a check.
# A leg without the variable cannot leave anything out. `ci/run-native-scenarios.sh` requires the
# scenario's stated line for each variable that is set, and the children's lines otherwise.
os_version_id=$(sed -n 's/^VERSION_ID="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' /etc/os-release 2>/dev/null | head -n1)
check_leave_out_declaration() {
  # Usage: check_leave_out_declaration <variable> <family> <version id>
  eval "declared=\${$1:-}"
  if [ -z "${declared}" ]; then
    return 0
  fi
  if [ "${RSMPI_NATIVE_EXPECT_FAMILY:-}" = "$2" ] && [ "${os_version_id}" = "$3" ]; then
    return 0
  fi
  echo "$1 is set (${declared}), but it is declared only for the $2 leg on Ubuntu $3; this run is family '${RSMPI_NATIVE_EXPECT_FAMILY:-<unset>}' on '${os_version_id:-<unknown>}'" >&2
  exit 1
}
check_leave_out_declaration RSMPI_NATIVE_NO_DYNAMIC_PROCESSES mpich-abi 24.04
check_leave_out_declaration RSMPI_NATIVE_NO_OPEN_PORT mpich-abi 26.04

# The one rule for `MPI_Comm_spawn_multiple` on Open MPI 5.x, printed as a reason (status 0) or not
# (status 1): a version test and not a probe: a probe would be the example itself, and treating its
# crash as a skip would hide a real regression. Open MPI 5.x's PRRTE segfaults in
# MPI_Comm_spawn_multiple on the hosted runner (diagnostics in
# https://github.com/tensor4all/rsmpi-rt/pull/8), while 4.1.6 passes it. Whether the child failing to
# find the library the parent loaded is part of the cause is NOT established, so this is a known
# unknown, not a settled limitation. A later 5.x point release that fixes it stays skipped until
# this line is changed on purpose. The examples (`skip_reason`) and the scenario `dynamic_processes`
# (step B, through `ci/run-native-scenarios.sh`) both use it.
spawn_multiple_reason() {
  if [ -n "${ompi_major}" ] && [ "${ompi_major}" -ge 5 ]; then
    printf "MPI_Comm_spawn_multiple unsupported on %s: it segfaults under Open MPI 5.x's PRRTE (see rsmpi-rt#8)" \
      "${ompi_desc}"
    return 0
  fi
  return 1
}

# Only `spawn` and `spawn_multiple` are gated, and only here.
skip_reason() {
  case "$1" in
  spawn | spawn_multiple)
    if [ -n "${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES:-}" ]; then
      printf "dynamic processes unsupported on this leg: %s" "${RSMPI_NATIVE_NO_DYNAMIC_PROCESSES}"
      return 0
    fi
    ;;
  esac
  if [ "$1" = "spawn_multiple" ] && spawn_multiple_reason; then
    return 0
  fi
  return 1
}
