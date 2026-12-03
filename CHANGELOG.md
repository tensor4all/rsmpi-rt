# RSMPI Release Notes

## Unreleased

The `mpi-native-sys-backend` carries these collectives for real, on all three families:
`MPI_Allreduce` (with the `MPI_MIN`, `MPI_MAX` and `MPI_SUM` op handles; the other ops stay
stubs), `MPI_Bcast`, `MPI_Allgather`, `MPI_Alltoallv` and `MPI_Iprobe`. `MPI_Probe` and the
functions not listed below are still stubs. `ci/run-native-scenarios.sh` and the `Native backend` workflow
run them under `mpiexec` on MPICH and Open MPI.

`mpi-native-sys/gen/gen_stubs.py` now also generates a `thunk!` for every `ffi` function whose
arguments are only handles, scalars and plain pointers (125 functions, listed with the reason
for every remaining stub in `mpi-native-sys/gen/coverage.md`; 216 function stubs remain besides
the `RSMPI_*` constant accessors). `MPI_File` is a pointer handle in MPICH, so every MPI-IO
function stays a stub until a dedicated MPI-IO change. `MPI_Aint_add` and `MPI_Aint_diff` are
computed in Rust, since Open MPI implements them as macros. Integer constants pass through
untranslated and must come from the `RSMPI_*` accessors; several of those (`MPI_MODE_*`,
`MPI_LOCK_*`, `MPI_SEEK_*`, `MPI_COMBINER_*`, `MPI_ROOT`, ...) are still stubs and panic at the
accessor. `Communicator::get_name` no longer reads an uninitialized buffer (a bug inherited from
upstream rsmpi). The scenario
script additionally checks that the loaded library exports every carried symbol.

## 0.9.0

**Breaking.** The MPItrampoline/MPIwrapper backend is removed: the `mpi-rt-sys-backend` feature
and the `mpi-rt-sys` crate are gone (`mpi-rt-sys 0.1.0` stays published) and `MPI_RT_LIB` is no
longer read. The new `mpi-native-sys-backend` feature uses the native handles of the MPI
library the host already loaded (MPICH ABI, Open MPI ABI, MPI 5.0 standard ABI).

## 0.8.2 (2026-07-09)

**MSRV:** 1.78

### New Features

* [[PR 224]](https://github.com/rsmpi/rsmpi/pull/224) make `is_initialized` and `is_finalized` public

### Maintenance

* Upgrade dependencies; fix OpenMPI-5 issues.
* Drop dependency on `memoffset` (in `core` since rust-1.77

## 0.8.1 (2025-12-07)

**MSRV:** 1.78

### New Features

* [[PR 193]](https://github.com/rsmpi/rsmpi/pull/193) Allow custom crate paths for Equivalence derive macro.

### Maintenance

* Upgrade dependencies, fixing issues on MacOS
  * See [README](README.md) for details on linking with the `mpi-sys/runtime` feature disabled.
* [[PR 201]](https://github.com/rsmpi/rsmpi/pull/201) mpi-sys: bindgen: use `new_type_alias` for opaque types.
* `build-probe-mpi`: [[PR 205]](https://github.com/rsmpi/rsmpi/pull/205) Add support for Intel MPI on Windows.
* `build-probe-mpi`: [[PR 208]](https://github.com/rsmpi/rsmpi/pull/208) Improve error messages for improper MPI setup

## 0.8.0 (2024-05-03)

**MSRV:** 1.70

### New Features

* [[PR 184]](https://github.com/rsmpi/rsmpi/pull/184) Make ready send `unsafe` since improper use is often not detectable at the call site.
* [[PR 171]](https://github.com/rsmpi/rsmpi/pull/171) Refactor attributes to safer approach; add `Communicator::set_attr()`.
* [[PR 157]](https://github.com/rsmpi/rsmpi/pull/157) Object safety for `Communicator`

## 0.7.0 (2023-10-21)

**MSRV:** 1.65

### New Features

* [[PR 140]](https://github.com/rsmpi/rsmpi/pull/140) Support for attributes, inter-communicators, and process management.
* [[PR 155]](https://github.com/rsmpi/rsmpi/pull/155) Remove type-distinction between system-communicators and user-communicators.
* [[PR 159]](https://github.com/rsmpi/rsmpi/pull/159) Add `"complex"` feature to support send/receive of complex types from the [`num-complex` crate](https://crates.io/crates/num-complex).

### Maintenance

* More precise optional dependencies for features.
* `build-probe-mpi`: support for Cray compilers and some quoting fixes

## 0.6.0 (2022-08-05)

**MSRV:** 1.54.0

### Notes

In order to use the `user-operations` optional feature (enabled by default), you may want to check
that  you are using at least `libffi-sys` version 1.1.0. This can be done by running `cargo
update`, but for most users this will likely be unnecessary.

### New Features

* [[PR 122]](https://github.com/rsmpi/rsmpi/pull/122) Multiple request completion via `MPI_Waitsome` and friends.
* [[PR 113]](https://github.com/rsmpi/rsmpi/pull/113) Make `Communicator` and `Group` traits object-safe
* [[PR 110]](https://github.com/rsmpi/rsmpi/pull/110) Implement `Buffer` and `BufferMut` for `Vec`,
    allowing cleaner syntax
- [[PR 52]](https://github.com/rsmpi/rsmpi/pull/52) Safely send and receive structs with arbitrary
    data layout, including padding, using `#[derive(Equivalence)]`.
- [[PR 88]](https://github.com/rsmpi/rsmpi/pull/88) Support for `MPI_Waitany` using `mpi::wait_any`.
- [[PR 46]](https://github.com/rsmpi/rsmpi/pull/46)
    [MS-MPI](https://docs.microsoft.com/en-us/message-passing-interface/microsoft-mpi) on Windows
    is now supported.
- [[PR 58]](https://github.com/rsmpi/rsmpi/pull/58) Support for "cartesian" communicators using
    `CartestianCommunicator`
- [[PR 51]](https://github.com/rsmpi/rsmpi/pull/51) Support `MPI_Pack` and `MPI_Unpack` using
    `Communicator::pack`, `Communicator::pack_into`, and `Communicator::unpack_into`.
- [[PR 49]](https://github.com/rsmpi/rsmpi/pull/49) Build compound datatypes without committing
    intermediate types using `UncommittedUserDatatype`.
- [[PR 53]](https://github.com/rsmpi/rsmpi/pull/53) Construct a `UserCommunicator` from an
    `MPI_Comm` with `UserCommunicator::from_raw`.
- [[PR 90]](https://github.com/rsmpi/rsmpi/pull/90) Support `MPI_Comm_split_type` using
    `Communicator::split_shared`, which splits communicators into subcommunicators that are capable
    of creating shared memory regions.
- [[PR 27]](https://github.com/rsmpi/rsmpi/pull/27) Support for `MPI_Comm_get_name` and
    `MPI_Comm_set_name` using `Communicator::set_name` and `Communicator::get_name`.

### Changed APIs
- [[PR 48]](https://github.com/rsmpi/rsmpi/pull/48) `UserDatatype::structured` no longer takes a
    `count` argument.

### Fixed Bugs
- [[PR 77]](https://github.com/rsmpi/rsmpi/pull/77) Failure to complete scoped requests now results
    in immediate process termination, rather than a panic.
- [[PR 53]](https://github.com/rsmpi/rsmpi/pull/96) Portability improved with newer libffi and
    bindgen

### Deprecated APIs

### Removed Features

## Old Releases
Previous releases do not have discretized release notes. Please review the git commmit log to
understand which features were added in each version.
