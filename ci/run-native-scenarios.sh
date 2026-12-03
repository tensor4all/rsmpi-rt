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

# The test binary's path comes from cargo's JSON messages: the `executable` field of the
# compiler artifact of the `native_collectives` test target.
messages=$(cargo test --no-default-features --features mpi-native-sys-backend \
  --test native_collectives --no-run --message-format=json)
if command -v jq >/dev/null 2>&1; then
  binary=$(printf '%s\n' "${messages}" | jq -r \
    'select(.reason == "compiler-artifact" and .target.name == "native_collectives" and .executable != null) | .executable' |
    tail -n 1)
else
  binary=$(printf '%s\n' "${messages}" |
    grep '"name":"native_collectives"' |
    sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' |
    tail -n 1)
fi
if [ -z "${binary}" ] || [ ! -x "${binary}" ]; then
  echo "could not find the native_collectives test binary (got: '${binary}')" >&2
  exit 1
fi
echo "scenario binary: ${binary}"
echo "launcher: ${MPIEXEC}; MPI_NATIVE_LIB=${MPI_NATIVE_LIB:-<unset>}; RSMPI_NATIVE_EXPECT_FAMILY=${RSMPI_NATIVE_EXPECT_FAMILY:-<unset>}"

log=$(mktemp)
trap 'rm -f "${log}"' EXIT
for n in 2 4; do
  echo "--- ${MPIEXEC} -n ${n}"
  if ! "${MPIEXEC}" -n "${n}" "${binary}" >"${log}" 2>&1; then
    cat "${log}"
    exit 1
  fi
  cat "${log}"
done
echo "native scenarios passed on 2 and 4 ranks"

# Symbol guard: every carried `thunk!(NAME` must be exported by the library the scenarios
# loaded. A function that is a C macro there (e.g. Open MPI's MPI_Aint_add) has no symbol and
# would fail at its first call, so a batch of generated thunks cannot pass CI unchecked.
library=$(sed -n 's/.*MPI library: \(.*\) ([a-z-]*), [0-9]* ranks.*/\1/p' "${log}" | head -n 1)
if [ -z "${library}" ]; then
  echo "no MPI library path in the scenario output; skipping the symbol guard"
  exit 0
fi
if ! command -v nm >/dev/null 2>&1; then
  echo "nm not found; skipping the symbol guard" >&2
  exit 0
fi
exports=$(mktemp)
carried=$(mktemp)
trap 'rm -f "${log}" "${exports}" "${carried}"' EXIT
nm -D --defined-only "${library}" | awk '{print $NF}' | sed 's/@.*//' | sort -u >"${exports}"
grep -ho 'thunk!([A-Za-z0-9_]*' mpi-native-sys/src/functions.rs mpi-native-sys/src/generated_thunks.rs |
  sed 's/thunk!(//' | sort -u >"${carried}"
missing=$(comm -23 "${carried}" "${exports}")
if [ -n "${missing}" ]; then
  echo "thunks not exported by ${library}:" >&2
  echo "${missing}" >&2
  exit 1
fi
echo "all $(wc -l <"${carried}" | tr -d ' ') carried thunk symbols exported by ${library}"
