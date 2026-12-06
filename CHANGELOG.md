# RSMPI Release Notes

## Unreleased

`mpi-native-sys` carries the pointer sentinels `RSMPI_IN_PLACE`, `RSMPI_UNWEIGHTED` and
`RSMPI_WEIGHTS_EMPTY` (part of #10, option (a) of the maintainer's decision): each returns the
loaded family's own value, read once from its table, and the thunks pass it through. MPICH's
`MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` are exported variables, so the loader reads their contents
(a missing symbol is a load error, like Open MPI's handles) in a crate-private step after
`Consts::for_family`, whose signature is unchanged. `RSMPI_STATUS_IGNORE` stays the neutral null. The new scenarios `in_place`
(`MPI_Allreduce`, `MPI_Reduce` at the root, `MPI_Allgather`, `MPI_Allgatherv`, `MPI_Scan`,
`MPI_Exscan`) and `dist_graph_weights` (`MPI_Dist_graph_create_adjacent`, now on the
`OUT_HANDLE_KINDS` allowlist, with `MPI_UNWEIGHTED`, real weights and `MPI_WEIGHTS_EMPTY`) test
them. `RSMPI_BOTTOM`, `RSMPI_STATUSES_IGNORE`, `RSMPI_ERRCODES_IGNORE`, `RSMPI_ARGV_NULL`,
`RSMPI_ARGVS_NULL` and the `RSMPI_F_*` status sentinels stay stubs; `coverage.md` gives the reason of each.

The standalone `MPI_Abort` check no longer depends on the launcher forwarding the ranks' output.
One CI run came back with completely empty output, because the abort tore the job down before the
launcher had forwarded it. Rank 0 now writes and syncs a `reached` file before the call, and
`survived.r<rank>` and `panicked.r<rank>` files record a survivor or a panic, all in
`RSMPI_ABORT_MARKER_DIR` (a fresh temporary directory made by `ci/run-native-scenarios.sh`). The
script requires the marker and no `survived.r*` or `panicked.r*` file, and requires the launcher's
exit status to be the errorcode 7 (measured on every CI leg of both families; Open MPI's `mpirun`
documents it), which also rejects a crash (139, 134), 101, 124 and an orderly exit. It still
requires the launcher's abort report naming `MPI_Abort` and errorcode 7 whenever the launcher
printed anything of its own; when the output is empty or holds only our own `rank N: ...` and `MPI
library: ...` lines, it accepts that with a notice in the log (#10).

The MPICH predefined-datatype table of `mpi-native-sys` is one `configure`'s values; the support
floor is now stated as an assumption in the `consts` module docs, together with the lanes that do
not exercise the constants (standard ABI, Intel MPI; Open MPI 4.x and the long-double reductions
are covered by the `ubuntu-24.04` lane and the `all_reduce_long_double` scenario below) (#17).
There is no load-time check: on a differently configured MPICH an accessor can return a handle
the library does not have, and the error comes from the MPI call that uses it.
`Consts::datatype_sizes()` lists the expected size of each carried datatype.

Test harness only, no library change (#17): the `Native backend` workflow runs on two pinned
images, `ubuntu-24.04` and `ubuntu-26.04`, each with MPICH and Open MPI; the workflow comment is
the one description of the lanes and versions, and a step fails when apt delivers a version
outside the documented range of a leg. The 24.04 MPICH leg is launched by Open MPI's `mpirun`
(`ci/mpiexec-via-openmpi.sh`): that image's `libmpich12` is built against PMIx, while its own
`mpiexec` only speaks PMI-1/2 and starts every process as a singleton.
`ci/run-native-scenarios.sh` now fails closed: with `RSMPI_NATIVE_EXPECT_FAMILY` set, every
collectives and abort run must print its `MPI library: <path> (<family>), N ranks` record,
naming that family and exactly the `-n` it launched; the one skip is decided once, from the
main run (no family, the dedicated skip marker). A record missing by design is accepted only in
the pre-MPI_Init stage (rank 0 dies before it) and, with no other launcher text, in the
standalone `MPI_Abort` run (lost output).
The new `all_reduce_long_double` scenario runs `SUM` on `MPI_LONG_DOUBLE`,
`MPI_C_LONG_DOUBLE_COMPLEX` and `MPI_CXX_LONG_DOUBLE_COMPLEX` and `MAXLOC`/`MINLOC` on
`MPI_LONG_DOUBLE_INT` with hand-encoded x87 bytes (Linux/x86-64 only; another target prints
`NOT EXERCISED`, and so does a run above 15 ranks, where the sum is no longer exact), after
asserting each handle's name, size and extent. The `immediate_probe` scenario no longer has every
rank do a blocking `MPI_Send` before any receive is waiting (unsafe under the standard); it is a
ring now, with the same assertions.

`thunk!` in `mpi-native-sys` has two new argument kinds for single-handle out-pointers: `ho` (only
written) and `hio` (passed in and written back). On MPICH the handle goes through a `c_int` slot
that is copied to the caller only when the call returns 0, so a failed call never changes the
caller's handle and a pure out is never read; the pointer families pass the caller's pointer
through. The generator opens `handle-out` names one by one from an allowlist
(`OUT_HANDLE_KINDS` in `gen/classify_stubs.py`); the first six are carried and tested by the new
`out_handles` scenario: `MPI_Comm_group`, `MPI_Group_incl`, `MPI_Group_free`, `MPI_Info_create`,
`MPI_Info_dup` and `MPI_Info_free`. The other `handle-out` names stay stubs, and the hand-written
out-handle functions (`MPI_Comm_dup`, ...) are unchanged.

Test harness only, no library change: `ci/check-native-symbols.sh` now also checks the
hand-written functions, i.e. every literal `resolve(lib, "MPI_...")` in `mpi-native-sys/src`
(read with whitespace collapsed, so a call that rustfmt breaks over lines is still seen; any
other `resolve` argument fails the guard). The count goes from 149 to 158 names.

Test harness only, no library change: a skipped `MPI_Abort` section of `ci/run-native-scenarios.sh`
now ends only itself (a later section would still run); the native `errors_return` scenario reports
when the MPI build accepts the invalid tag (no parameter checking) instead of failing, and does not
make the safe call then; `examples/errors_return.rs` requires the failing-call branch on MPICH; the
skip markers are read from the Rust sources by the scripts instead of being copied.

The `mpi-native-sys-backend` carries these collectives for real, on all three families:
`MPI_Allreduce` (`MPI_MIN`, `MPI_MAX` and `MPI_SUM` first; more ops below), `MPI_Bcast`, `MPI_Allgather`, `MPI_Alltoallv` and `MPI_Iprobe`. `MPI_Probe` and the
functions not listed below are still stubs. `ci/run-native-scenarios.sh` and the `Native backend` workflow
run them under `mpiexec` on MPICH and Open MPI.

`mpi-native-sys/gen/gen_stubs.py` now also generates a `thunk!` for every `ffi` function whose
arguments are only handles, scalars and plain pointers (125 functions, 131 with the out-handle kinds above, listed with the reason
for every remaining stub in `mpi-native-sys/gen/coverage.md`; 209 function stubs remain besides
the `RSMPI_*` constant accessors). `MPI_File` is a pointer handle in MPICH, so every MPI-IO
function stays a stub until a dedicated MPI-IO change. `MPI_Aint_add` and `MPI_Aint_diff` are
computed in Rust, since Open MPI implements them as macros. Integer constants pass through
untranslated and must come from the `RSMPI_*` accessors; several of those (`MPI_MODE_*`,
`MPI_LOCK_*`, `MPI_SEEK_*`, `MPI_COMBINER_*`, `MPI_ROOT`, ...) are still stubs and panic at the
accessor. `Communicator::get_name` no longer reads an uninitialized buffer (a bug inherited from
upstream rsmpi). The scenario
script additionally checks that the loaded library exports every carried symbol.

`MPI_Abort` is now an intentional, documented refusal under a host-owned MPI in the
`mpi-native-sys-backend`: when the MPI library was already in the process at the first lookup it
panics with `UnsupportedMpiCall` and is counted by `stub_hits()`, as before. When the backend
loaded the library itself (the standalone path) it is the real call, which ends the whole job.
`tests/native_abort.rs` checks both under `mpiexec`; `libc` is a new dev-dependency of the root
crate for it. The README lists the intentional refusals in one place.

The native scenario harness no longer hangs when a scenario fails on one rank (a failed assertion
or a stub panic): the rank reports the failure and exits nonzero without `MPI_Finalize`, so the
launcher ends the job instead of leaving the other ranks in a collective. A standalone run
without an MPI library now prints one dedicated skip marker line, and
`ci/check-native-symbols.sh` accepts a skip only for that exact line, with no library record and
no `RSMPI_NATIVE_EXPECT_FAMILY`.

The safe layer no longer reads MPI output arguments that MPI did not write. With
`MPI_ERRORS_RETURN` (the default of mpi4py and MPI.jl) a failing call may leave its output
untouched, and the helpers behind ~95 call sites used to `assume_init` it anyway (undefined
behaviour; the same bug as the `get_name` fix, inherited from upstream rsmpi, both backends). The
outputs now start zero-filled. `receive`, `matched_receive`, `send_receive` (generic message
types, which cannot be zero-filled), `matched_receive_vec` and `Group::translate_rank` check the
return code and panic with the MPI function name and error code instead. No public signature
changes; error reporting for every other call is unchanged (still silent) and left for a follow-up.

The predefined datatype constants are carried on all three families: the C types (`MPI_CHAR` to
`MPI_UNSIGNED_LONG_LONG`, `MPI_LONG_DOUBLE`, `MPI_WCHAR`, `MPI_PACKED`, `MPI_AINT`, `MPI_COUNT`,
`MPI_OFFSET`, the C and C++ complex types and `MPI_CXX_BOOL`), the `MPI_MAXLOC`/`MPI_MINLOC` pair
types (`MPI_FLOAT_INT`, `MPI_DOUBLE_INT`, `MPI_LONG_INT`, `MPI_SHORT_INT`, `MPI_2INT`,
`MPI_LONG_DOUBLE_INT`) and the Fortran types (`MPI_INTEGER`, `MPI_INTEGER1`/`2`/`4`/`8`, `MPI_REAL`,
`MPI_REAL4`/`8`/`16`, `MPI_DOUBLE_PRECISION`, `MPI_COMPLEX`, `MPI_COMPLEX8`/`16`/`32`,
`MPI_DOUBLE_COMPLEX`, `MPI_LOGICAL`, `MPI_CHARACTER`, `MPI_2INTEGER`, `MPI_2REAL`,
`MPI_2DOUBLE_PRECISION`). `MPI_Allreduce` now accepts `MPI_PROD`, `MPI_LAND`, `MPI_LOR`,
`MPI_LXOR`, `MPI_BAND`, `MPI_BOR`, `MPI_BXOR`, `MPI_MAXLOC` and `MPI_MINLOC` as well. The Fortran
datatypes are returned as the family defines them; the scenarios assume an MPI library built
with Fortran support. `MPI_REPLACE`, `MPI_NO_OP` (one-sided accumulate) and `MPI_OP_NULL` stay
stubs.

The `mpi-native-sys-backend` now carries, per family, the 58 predefined error classes
(`RSMPI_ERR_*`, all defined by MPICH, Open MPI and the standard ABI; the MPI-4 classes are not
part of `ffi`), the attribute keys `RSMPI_HOST`, `RSMPI_IO`, `RSMPI_WTIME_IS_GLOBAL` and
`RSMPI_LASTUSEDCODE`, the type classes `RSMPI_TYPECLASS_*` with `MPI_Type_match_size` (a generated thunk whose `datatype` out-handle is on the `ho` allowlist), and
`RSMPI_COMBINER_NAMED`. The numbers differ between the families (MPICH numbers `TYPECLASS_REAL`
before `TYPECLASS_INTEGER`, and `MPI_ERR_LASTCODE` is 92 in Open MPI, 16383 in the standard ABI and `0x3fffffff` in MPICH), so every
accessor reads the identified family's table. Five new scenarios in `tests/native_collectives.rs`
exercise them under `mpiexec`. The other `RSMPI_COMBINER_*` stay stubs.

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
