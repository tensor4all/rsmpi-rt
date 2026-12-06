#!/bin/sh
# Launcher for the native scenarios on Ubuntu 24.04 with the apt MPICH: Open MPI's `mpirun`
# starts the MPICH processes. Use it as `MPIEXEC=ci/mpiexec-via-openmpi.sh`.
#
# Ubuntu 24.04's libmpich12 4.2.0 is built against PMIx, but its `mpiexec` (hydra) only speaks
# PMI-1/2 and sets PMI_RANK, PMI_SIZE and PMI_FD, which that library ignores. Every process
# then comes up as a singleton: a plain C program built with `mpicc` prints `rank 0 of 1` twice
# under `mpiexec -n 2`. `mpirun` of the `openmpi-bin` package is a PMIx launcher, and with it the
# same MPICH binary gets its ranks. The library under test is still MPICH: the workflow sets
# RSMPI_NATIVE_EXPECT_FAMILY=mpich-abi, and `ci/run-native-scenarios.sh` fails unless every
# `MPI library: <path> (mpich-abi), N ranks` record of the run is there, with the right N.
set -e
launcher=/usr/bin/mpirun.openmpi
if ! command -v "${launcher}" >/dev/null 2>&1; then
  echo "ci/mpiexec-via-openmpi.sh: ${launcher} not found; this launcher needs the openmpi-bin package (apt-get install openmpi-bin)" >&2
  exit 127
fi
exec "${launcher}" --oversubscribe "$@"
