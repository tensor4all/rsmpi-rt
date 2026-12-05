#!/bin/sh
# Launcher for the native scenarios on Ubuntu 24.04 with the apt MPICH: Open MPI's `mpirun`
# starts the MPICH processes. Use it as `MPIEXEC=ci/mpiexec-via-openmpi.sh`.
#
# Ubuntu 24.04's libmpich12 4.2.0 is built against PMIx, but its `mpiexec` (hydra) only speaks
# PMI-1/2 and sets PMI_RANK, PMI_SIZE and PMI_FD, which that library ignores. Every process
# then comes up as a singleton: a plain C program built with `mpicc` prints `rank 0 of 1` twice
# under `mpiexec -n 2`. `mpirun` of the `openmpi-bin` package is a PMIx launcher, and with it the
# same MPICH binary gets its ranks (`ci/run-native-scenarios.sh` checks the rank count). The
# library under test is still MPICH: the workflow sets RSMPI_NATIVE_EXPECT_FAMILY=mpich-abi.
set -e
exec /usr/bin/mpirun.openmpi --oversubscribe "$@"
