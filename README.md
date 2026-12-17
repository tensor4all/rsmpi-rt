# rsmpi-rt

[![GitHub Actions][actions-shield]][actions]
[![Documentation][doc-shield]][doc]
[![License: Apache License 2.0 or MIT][license-shield]][license]

**Rust [MPI] bindings with runtime library loading.** Fork of [rsmpi] v0.8.1.

> **Status: Experimental / Proof of Concept.**
> This project aims to eventually merge its runtime-loading backend upstream into rsmpi.

The key addition over upstream rsmpi is the `mpi-native-sys-backend`: a backend that finds the MPI library already loaded in the process (or loads one by name) and calls it with **that library's own handles**, requiring **no C compiler, system MPI headers, libclang or wrapper library at build or run time**. The MPICH ABI, the Open MPI ABI and the MPI 5.0 standard ABI are supported.

### Motivation

The primary goal is to enable **calling Rust MPI code from Julia and Python** without build-time MPI dependencies. By loading MPI at runtime, Rust libraries can share the same MPI communicator with [MPI.jl] and [mpi4py], enabling seamless multi-language HPC workflows.

[actions-shield]: https://github.com/tensor4all/rsmpi-rt/workflows/Test/badge.svg
[actions]: https://github.com/tensor4all/rsmpi-rt/actions
[doc-shield]: https://img.shields.io/badge/docs-GitHub%20Pages-blue
[doc]: https://tensor4all.github.io/rsmpi-rt/mpi/
[license-shield]: https://img.shields.io/badge/license-Apache_License_2.0_or_MIT-blue.svg?style=flat-square
[license]: https://github.com/tensor4all/rsmpi-rt#license
[MPI]: http://www.mpi-forum.org
[rsmpi]: https://github.com/rsmpi/rsmpi
[MPI.jl]: https://github.com/JuliaParallel/MPI.jl
[mpi4py]: https://mpi4py.readthedocs.io/

## Quick Start

```toml
[dependencies]
mpi = { package = "rsmpi-rt", version = "0.9.0", default-features = false, features = ["mpi-native-sys-backend"] }
```

```rust
use mpi::traits::*;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    println!("Hello from rank {} of {}", world.rank(), world.size());
}
```

```bash
mpiexec -n 4 cargo run   # the site libmpi is found by soname; MPI_NATIVE_LIB overrides
```

## Backend Selection

| Feature | Description | Default |
|---------|-------------|---------|
| `mpi-sys-backend` | bindgen against system MPI headers (needs libclang) | Yes |
| `mpi-native-sys-backend` | native handles of the MPI library found at run time (no build-time MPI deps) | No |

Exactly one backend must be enabled.

### mpi-native-sys-backend

```toml
mpi = { package = "rsmpi-rt", version = "0.9.0", default-features = false, features = ["mpi-native-sys-backend"] }
```

**Run time.** When a host (MPI.jl, mpi4py) has already loaded MPI, the library is found by walking the
loaded objects and nothing is loaded a second time. A standalone Rust program calls `mpi::initialize()`;
the backend then loads `MPI_NATIVE_LIB` if set, else `libmpi.so.12`, `libmpich.so.12` (Debian/Ubuntu MPICH), `libmpi.so.40`,
`libmpi_cray.so.12` or `libmpi_abi.so.1`. The family is identified before any handle is used
(MPIwrapper marker, then the return value of `MPI_Abi_get_version`, then the version string and a
symbol witness). An MPI outside the supported families fails with a named error instead of
passing foreign handles. There is no wrapper fallback: MPItrampoline support was removed in 0.9.0
(`mpi-rt-sys 0.1.0` stays on crates.io).

Only a carried subset of MPI is real: initialization, communicator queries, blocking send,
matched probe/receive, error strings, the collectives `MPI_Allreduce`, `MPI_Bcast`,
`MPI_Allgather`, `MPI_Alltoallv` and `MPI_Iprobe`, `MPI_Aint_add` and `MPI_Aint_diff` (computed in
Rust, since Open MPI defines them as macros), and the functions whose arguments are only
handles, scalars and plain pointers, which `mpi-native-sys/gen/gen_stubs.py` generates (rooted
and neighbourhood collectives, communicator/group/info/topology queries, attributes, RMA
synchronization, and more; see `mpi-native-sys/gen/coverage.md`). The predefined C, C++ and
Fortran datatypes (including the `MPI_MAXLOC`/`MPI_MINLOC` pair types) and the reduction ops
`MPI_MIN`, `MPI_MAX`, `MPI_SUM`, `MPI_PROD`, `MPI_LAND`, `MPI_LOR`, `MPI_LXOR`, `MPI_BAND`,
`MPI_BOR`, `MPI_BXOR`, `MPI_MAXLOC` and `MPI_MINLOC` are carried, and so are `RSMPI_REPLACE` and
`RSMPI_NO_OP` (the ops of one-sided accumulates only); `RSMPI_OP_NULL` stays a stub. The Fortran datatypes are
returned as the family defines them and are checked against an MPI library built with Fortran
support. Reductions on the `long double` types (`SUM` on the real and the two complex types,
`MAXLOC`/`MINLOC` on `MPI_LONG_DOUBLE_INT`) are exercised on Linux/x86-64, with the x87 bytes encoded by
hand. The other carried datatypes are checked for name and size, and some of them also by a
reduction. `RSMPI_FLOAT_COMPLEX_fn` (the datatype `Complex32` uses, an alias of `MPI_C_FLOAT_COMPLEX`) is carried, and the
scenario `complex32_round_trip` broadcasts `Complex32` values.
MPICH encodes the size of several datatypes in its handle, and `configure` decides that size
(the Fortran kinds, `long double`, `wchar_t`, `MPI_Aint`, the C and C++ complex types, the
C `short`/`int`/`long` types). The MPICH table pins the values of an LP64 Linux build with
default-kind `gfortran`; on an MPICH built without Fortran, with `-fdefault-integer-8` or with
another `long double`, those accessors return handles that library does not have.
The pointer sentinels `RSMPI_IN_PLACE`, `RSMPI_UNWEIGHTED` and `RSMPI_WEIGHTS_EMPTY` return the
loaded family's own value (MPICH reads the contents of its exported `MPI_UNWEIGHTED` and
`MPI_WEIGHTS_EMPTY` variables at load) and the thunks pass them through. `RSMPI_STATUS_IGNORE` and
`RSMPI_STATUSES_IGNORE` stay the neutral null: the thunks translate them to the family's own sentinel (one
value for both in every family). `RSMPI_BOTTOM` is the null pointer in every family and needs no library (scenario `derived_datatypes`
sends a struct type with absolute displacements from it). `RSMPI_ERRCODES_IGNORE`, `RSMPI_ARGV_NULL` and `RSMPI_ARGVS_NULL` are the null pointer in every family and need no
library (scenario `dynamic_processes`). The `RSMPI_F_*` status sentinels stay stubs until a test can reach them
(`mpi-native-sys/gen/coverage.md` gives the reason of each).
`MPI_Recv`, `MPI_Probe`, `MPI_Mprobe`, `MPI_Improbe`, `MPI_Mrecv`, `MPI_Sendrecv` and `MPI_Sendrecv_replace` write an
`MPI_Status` and need no request, so they are carried (scenario `status_out`): the thunk reads the library's status
back into the neutral one. `MPI_Improbe` and `MPI_Mrecv` are hand-written (see `docs/codegen.md`).
`MPI_Isend`, `MPI_Irecv` and `MPI_Issend` produce a request and `MPI_Wait`, `MPI_Test` and
`MPI_Request_get_status` complete or inspect a single one, so they are carried too (scenario
`requests`). `MPI_Wait` and `MPI_Test` write the request back whatever the return code is, like the pointer
families do. `MPI_Waitall`, `MPI_Testall`, `MPI_Waitsome`, `MPI_Testsome`, `MPI_Waitany` and `MPI_Testany`
complete several requests, so they are carried too (scenario `status_arrays`): the library gets a status array
in its own layout (the families' `MPI_Status` is 20, 24 or 32 bytes, the neutral one 80) and an MPICH request
array narrowed to `int`, and both are copied back. `MPI_Status_set_elements`, `_set_elements_x` and
`_set_cancelled` are carried as well (scenario `status_set`): they change the library's own bytes of a status
and define no source, tag or error, so the thunk passes the caller's status to the library and reads nothing
back. The nonblocking collectives produce a request as well: the sixteen `MPI_I*` collectives, the four
`MPI_Ineighbor_*` forms without `w` and `MPI_Comm_idup` are carried (scenario `nonblocking_collectives`).
`MPI_Alltoallw`, `MPI_Neighbor_alltoallw`, `MPI_Ialltoallw` and `MPI_Ineighbor_alltoallw` are carried too (scenario `w_collectives`). On the MPICH ABI the nonblocking pair keeps its narrowed datatype arrays until a completion call reports the request complete, so `MPI_Request_free` on such a pending request is refused (a panic with `UnsupportedReason::PendingCollective`, MPI-4.1 section 6.12 makes it erroneous); `mpi_native_sys::held_datatype_arrays()` counts the requests that still hold arrays.
`MPI_Request_free`, `MPI_Cancel`, `MPI_Ibsend`, `MPI_Irsend`, `MPI_Imrecv` and `RSMPI_BSEND_OVERHEAD`
are carried as well (scenario `request_lifecycle`). `MPI_Request_free` and `MPI_Imrecv` write their in/out handle
back whatever the return code is, like `MPI_Wait`. The persistent point-to-point requests are carried too
(scenario `persistent_requests`): `MPI_Send_init`, `MPI_Bsend_init`, `MPI_Ssend_init`, `MPI_Rsend_init` and
`MPI_Recv_init` produce a request like `MPI_Isend`, `MPI_Start` leaves the handle as it is, and `MPI_Startall`
narrows an MPICH request array like `MPI_Waitall` and copies it back whatever the return code is. Every other call
that writes an `MPI_Status` or takes a request stays a stub: `MPI_Status_c2f`/`_f2c` (the Fortran conversion) are
not carried yet.
Inter-communicators made from two intra-communicators are carried (scenario `intercomm`): `MPI_Intercomm_create`,
`MPI_Intercomm_merge`, `MPI_Comm_remote_group`, `MPI_Comm_disconnect` and `RSMPI_ROOT`, the `root` argument of
the sending process of an inter-communicator `MPI_Bcast`. The dynamic-process calls `MPI_Comm_spawn`, `_spawn_multiple`, `_accept`, `_connect` and `_join` are carried (scenario
`dynamic_processes`; `MPI_Comm_spawn_multiple` is hand-written because its `array_of_info` is an array of handles). The
scenario launches children of the test binary, which initialise MPI through the native backend, and every child prints
its own `ok` line, which `ci/run-native-scenarios.sh` requires. What a leg's library or launcher cannot do is declared in
`.github/workflows/native.yml` (matrix comment), stated by the scenario on every rank and checked by the runner: the
scenario is left out on one leg, `MPI_Open_port` and with it accept and connect on another, and
`MPI_Comm_spawn_multiple` where `ci/examples-common.sh` skips the example of that name.
The four `MPIX_Query_cuda_support`, `_hip_support`, `_rocm_support` and `_ze_support` extensions are carried as
ordinary thunks (scenario `mpix_query`). A library need not export them, and one it lacks raises `UnsupportedMpiCall`
with `reason: NotExported` at the call, as for any carried function; `ci/check-native-symbols.sh` leaves exactly
these four out of its export check, and the scenario compares each with an expected set that `ci/run-native-scenarios.sh`
reads from `nm -D --defined-only` on the loaded library.
MPI-IO is carried for the file calls that take or write no status, for the eight nonblocking data-access calls
(`MPI_File_iread`, `_iread_all`, `_iread_at`, `_iread_at_all`, `_iwrite`, `_iwrite_all`, `_iwrite_at` and
`_iwrite_at_all`, scenario `mpi_io_nonblocking`: the request is an `ho` out-handle, completed with `MPI_Wait`), for the
four pairs of split collective data-access calls that are not ordered (`MPI_File_read_all_begin` and `_end`,
`_read_at_all_begin` and `_end`, `_write_all_begin` and `_end`, `_write_at_all_begin` and `_end`, scenario
`mpi_io_split`: the `_end` calls read their status back like the other generated `s` calls), and for the eight blocking data-access
calls (`MPI_File_read`, `_read_all`, `_read_at`, `_read_at_all`, `_write`, `_write_all`, `_write_at` and
`_write_at_all`, scenario `mpi_io`: the status is read back like the other generated `s` calls, and the
count of a short read at the end of the file is the number of elements read). The calls are `MPI_File_open`,
`_close`, `MPI_File_delete`, `_set_size`, `_get_size`, `_preallocate`, `_get_amode`, `_seek`,
`_get_position`, `_get_byte_offset`, `_set_view`, `_get_view` (predefined types only), `_get_type_extent`,
`_set_atomicity`, `_get_atomicity`, `_sync`, `_get_group`, `_get_info`, `_set_info`, `_get_errhandler` and
`_set_errhandler`, with `RSMPI_FILE_NULL`, the file modes `RSMPI_MODE_CREATE`, `_RDONLY`, `_RDWR`, `_EXCL`,
`_DELETE_ON_CLOSE`, `_APPEND`, `_WRONLY`, `_UNIQUE_OPEN` and `_SEQUENTIAL`, `RSMPI_DISPLACEMENT_CURRENT`, and `RSMPI_SEEK_SET`, `_CUR` and `_END`. `MPI_File` is a pointer in every
family (ROMIO's `ADIOI_FileD *` in MPICH too), so it is never narrowed to a 32-bit handle. The shared file
pointer calls (`MPI_File_read_shared`, `_write_shared`, `_seek_shared`, `_get_position_shared`, `_iread_shared`,
`_iwrite_shared`) and the ordered ones (`_read_ordered`, `_write_ordered` and their split forms `_begin` and `_end`) are
carried too. `RSMPI_MODE_UNIQUE_OPEN` is a promise of the caller with no effect the standard defines, so its value rests on the
cited headers and on the library accepting it (`MPI_File_get_amode`), and the standard ABI family has no CI lane: its
values are cited only. `MPI_Register_datarep` stays a stub. An MPICH
built without ROMIO exports no `MPI_File_*` symbol (unconfirmed: no CI lane runs such a library, see
[#17](https://github.com/tensor4all/rsmpi-rt/issues/17#issuecomment-7510953438)), so a carried
`MPI_File_*` call raises `UnsupportedMpiCall` with `reason: NotExported` there. This is shown only
with a patched copy of each lane's library, not with that build.
One-sided windows are carried for creation and the three synchronisations (scenario `rma_windows`): `MPI_Win_create`,
`MPI_Win_allocate` and `MPI_Win_free` (the window is an `ho`/`hio` out-handle, `MPI_Win_free` leaves `RSMPI_WIN_NULL` in it),
`MPI_Win_get_group`, `_get_info` and `_get_errhandler`, `RSMPI_WIN_NULL`, the window attribute keys `RSMPI_WIN_BASE`, `_SIZE`,
`_DISP_UNIT`, `_CREATE_FLAVOR` and `_MODEL`, the values `RSMPI_WIN_FLAVOR_CREATE`, `_FLAVOR_ALLOCATE`, `_SEPARATE` and `_UNIFIED`, the
assertions `RSMPI_MODE_NOCHECK`, `_NOSTORE`, `_NOPUT`, `_NOPRECEDE` and `_NOSUCCEED`, and `RSMPI_LOCK_EXCLUSIVE` and `_SHARED`. The calls
that were already generated and are now reached by the scenario are `MPI_Put`, `_Get`, `_Accumulate`, `_Fetch_and_op`,
`_Compare_and_swap`, `MPI_Win_fence`, `_post`, `_start`, `_complete`, `_wait`, `_test`, `_lock`, `_unlock`, `_lock_all`,
`_unlock_all`, `_flush`, `_flush_all`, `_flush_local`, `_flush_local_all`, `_get_attr` and `_set_errhandler`. The `MODE_*` values rest on the
cited headers and on the library accepting them (the standard lets an implementation ignore an assertion), and the standard ABI family
has no CI lane: its values are cited only.
The shared-memory and dynamic windows, the request-based calls and the two accumulate ops are carried too (scenario `rma_windows_more`):
`MPI_Win_allocate_shared` and `MPI_Win_create_dynamic` (`ho` out-handles), `MPI_Rput`, `_Rget`, `_Raccumulate` and `_Rget_accumulate`
(the request is the one `ho` out-handle), `RSMPI_WIN_FLAVOR_SHARED`, `_FLAVOR_DYNAMIC`, `RSMPI_REPLACE` and `RSMPI_NO_OP`; the generated
`MPI_Win_shared_query`, `_attach`, `_detach`, `_sync` and `MPI_Get_accumulate` are reached by it. A load of another rank's segment of a
shared-memory window is only as defined as the synchronisation around it (`MPI_Win_lock_all`, store, `MPI_Win_sync`, barrier,
`MPI_Win_sync`, load, in the unified memory model that every CI leg reports). Of the window surface only the callbacks and the
Fortran conversions are not carried. Integer constants
pass through untranslated, so take them from the `RSMPI_*` accessors; several (`MPI_COMBINER_F90_*`, ...) are still stubs;
the error classes (`MPI_ERR_*`), the attribute keys and the type classes are carried. Every other name in `ffi` is a stub that panics with an `UnsupportedMpiCall` payload and
increments `mpi_native_sys::stub_hits()`. `ci/run-native-scenarios.sh` runs the scenarios under
`mpiexec` on whatever MPI library is installed (the lanes and versions CI runs are described in
`.github/workflows/native.yml`), checks that the library exports every carried
symbol, and runs `tests/native_abort.rs` (the `MPI_Abort` refusal under a host, the real abort
standalone) and `tests/native_not_exported.rs` (a carried name the library lacks raises
`NotExported`, on a copy of the library with two names hidden by `ci/hide-symbol.py`).
`ci/run-examples-native.sh` runs every example under the native backend at 2 and 3 processes and
compares the result with an expected list of the examples that cannot pass yet (each with the one
stub it reaches); it fails when an example outside the list fails, when a listed one passes or
reaches another stub, and when the number of examples changes.

#### Supported libraries

The floor is the set of libraries on the legs of
[`.github/workflows/native.yml`](.github/workflows/native.yml); the comment above its matrix is the
one list of images and versions. Lanes for Intel MPI and the MPI 5.0 standard ABI join the floor
when they exist; what no lane runs yet is tracked in
[#17](https://github.com/tensor4all/rsmpi-rt/issues/17#issuecomment-7510953438).
At or above the floor, a carried symbol the library lacks is a bug: `ci/check-native-symbols.sh`
fails CI. Below the floor (older or vendor builds) support is best effort: a missing function
raises `UnsupportedMpiCall` with `reason: NotExported`, counted in `stub_hits()` and caught by the
embedding library like a stub, while a missing data symbol (a handle or constant of the family's
table) fails the load with a `LoadError`. To ask before calling, use
`mpi::environment::is_supported(name)` (`true` for every name on `mpi-sys-backend`),
`mpi_native_sys::capability::availability(name)` for the reason, and
`mpi_native_sys::capability::{CARRIED, STUBS}` for the lists. The query takes the full C name,
only attaches to a library already in the process and never loads one (a stub, an unknown name
and a name computed in Rust, such as `MPI_Aint_add` or `RSMPI_SUCCESS`, answer without one).

#### Intentional refusals

Some names are refused on purpose, not because they are missing. They are real functions in the
loaded library that a Rust library must not call on a host's behalf.

* `MPI_Abort` terminates every process of the job. While a host owns MPI, it panics with
  `UnsupportedMpiCall` with `reason: UnsupportedReason::Refused` (a stub has `Stub`) and increments
  `stub_hits()`, which counts every reason. A host owns MPI when the MPI library
  was already in the process at the first lookup. When the backend loaded the library itself (the
  standalone path: `MPI_NATIVE_LIB` or the soname search), `MPI_Abort` is the real call. This
  follows who loaded the library, not who called `MPI_Init`: a host that has loaded MPI but not
  initialized it still refuses, and a program that loads MPI through the backend and initializes
  it itself can abort.

The other reasons of `UnsupportedMpiCall` are `Stub` (the name is outside the carried surface),
`NotExported` (above) and `NotLoaded`: no MPI family is loaded and loading one failed, so the call
named in the payload could not run. Check `MPI_NATIVE_LIB` and the soname search, or call
`mpi_native_sys::loader::standalone()` first to get the `LoadError`. The `LoadError` text is also
written to stderr, once per process, when the first call raises `NotLoaded`; the default panic hook
prints nothing of the payload. `NotLoaded` is counted by `stub_hits()` like the other reasons.
`ci/run-native-scenarios.sh` runs `tests/native_not_loaded.rs`, which makes the load fail with a
nonexistent `MPI_NATIVE_LIB` and checks five calls.

## Optional Features

| Feature | Description |
|---------|-------------|
| `user-operations` | User-defined reduction operations via `libffi` |
| `derive` | `#[derive(Equivalence)]` for sending structs over MPI |
| `complex` | Support for `num-complex` types |

## Interoperability Tests

Integration tests verify that Rust MPI code can run alongside [mpi4py] and [MPI.jl] under the same `mpiexec`, sharing `MPI_COMM_WORLD` via MPMD launch:

```bash
# Run the cross-language interop test (requires Python/mpi4py and Julia/MPI.jl)
bash tests/interop/run_interop.sh
```

See [tests/interop/](tests/interop/) for details.

## Documentation

- [API docs (GitHub Pages)][doc]
- [Architecture overview](docs/architecture.md)
- [Backend comparison](docs/backend-comparison.md)
- [Code generation](docs/codegen.md)

Generate docs locally:

```bash
cargo doc --workspace --no-deps --features mpi-sys-backend,user-operations,derive,complex
```

## Examples

See [examples/](https://github.com/tensor4all/rsmpi-rt/tree/main/examples).

## License

Licensed under either of

 * Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
