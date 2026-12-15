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

# Only `spawn_multiple` is gated, and only here. A version test and not a probe: a probe would be
# the example itself, and treating its crash as a skip would hide a real regression. Open MPI 5.x's
# PRRTE segfaults in MPI_Comm_spawn_multiple on the hosted runner (diagnostics in
# https://github.com/tensor4all/rsmpi-rt/pull/8), while 4.1.6 passes it. Whether the child failing to
# find the library the parent loaded is part of the cause is NOT established, so this is a known
# unknown, not a settled limitation. A later 5.x point release that fixes it stays skipped until
# this line is changed on purpose.
skip_reason() {
  if [ "$1" = "spawn_multiple" ] && [ -n "${ompi_major}" ] && [ "${ompi_major}" -ge 5 ]; then
    printf "MPI_Comm_spawn_multiple unsupported on %s: it segfaults under Open MPI 5.x's PRRTE (see rsmpi-rt#8)" \
      "${ompi_desc}"
    return 0
  fi
  return 1
}
