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
`MPI_BOR`, `MPI_BXOR`, `MPI_MAXLOC` and `MPI_MINLOC` are carried; `RSMPI_REPLACE`,
`RSMPI_NO_OP` (one-sided accumulate) and `RSMPI_OP_NULL` stay stubs. The Fortran datatypes are
returned as the family defines them and are checked against an MPI library built with Fortran
support.
MPICH encodes the size of several datatypes in its handle, and `configure` decides that size
(the Fortran kinds, `long double`, `wchar_t`, `MPI_Aint`, the C and C++ complex types, the
C `short`/`int`/`long` types). The MPICH table pins the values of an LP64 Linux build with
default-kind `gfortran`; on an MPICH built without Fortran, with `-fdefault-integer-8` or with
another `long double`, those accessors return handles that library does not have.

**Support floor for the datatype table.** The MPICH-ABI table is supported for an MPICH (or an
MPICH-family library such as Intel MPI) built as an LP64 Linux `configure` with the default Fortran
support (`gfortran`, default-kind integers), the default `long double` and `wchar_t`. There is no
load-time check: on any other build, using a datatype the library does not have is an MPI error
from that library (not undefined behaviour), raised at the first call that uses the handle. A
probe would itself be an MPI error under `MPI_ERRORS_ARE_FATAL`, which a host usually keeps, so
it would abort the job; the backend does not probe. Only the build named above is tested.

**What the datatype table does not exercise.** The scenarios and `ci/run-native-scenarios.sh` run
on the distribution packages of the CI image (MPICH and Open MPI 5.x on `ubuntu-latest`). These
are not run by any lane:

* The MPI 5.0 standard-ABI values: checked against the header of `mpi-forum/mpi-abi-stubs`
  `d224b2bf` only; no library of that ABI is run.
* Open MPI 4.x: the symbols are checked against source and a binary by hand, not by a lane.
* Intel MPI and other MPICH-family libraries: header values only.
* An MPICH built without Fortran, with `-fdefault-integer-8`, or with another `long double` or
  `wchar_t` (the floor above).
* `MPI_LONG_DOUBLE_INT`, `MPI_LONG_DOUBLE`, `MPI_C_LONG_DOUBLE_COMPLEX` and
  `MPI_CXX_LONG_DOUBLE_COMPLEX`: name and `MPI_Type_size` are checked, no reduction runs on them.
* Platforms other than LP64 Linux.
MPI-IO (`MPI_File_*`) is not carried: `MPI_File` is a pointer handle in MPICH. Integer constants
pass through untranslated, so take them from the `RSMPI_*` accessors; several (`MPI_MODE_*`,
`MPI_LOCK_*`, `MPI_SEEK_*`, `MPI_COMBINER_*`, `MPI_ROOT`, ...) are still stubs. Every other name in `ffi` is a stub that panics with an `UnsupportedMpiCall` payload and
increments `mpi_native_sys::stub_hits()`. `ci/run-native-scenarios.sh` runs the scenarios under
`mpiexec` on whatever MPI library is installed, checks that the library exports every carried
symbol, and runs `tests/native_abort.rs` (the `MPI_Abort` refusal under a host, the real abort
standalone).

#### Intentional refusals

Some names are refused on purpose, not because they are missing. They are real functions in the
loaded library that a Rust library must not call on a host's behalf.

* `MPI_Abort` terminates every process of the job. While a host owns MPI, it panics with
  `UnsupportedMpiCall` and increments `stub_hits()`, like a stub. A host owns MPI when the MPI library
  was already in the process at the first lookup. When the backend loaded the library itself (the
  standalone path: `MPI_NATIVE_LIB` or the soname search), `MPI_Abort` is the real call. This
  follows who loaded the library, not who called `MPI_Init`: a host that has loaded MPI but not
  initialized it still refuses, and a program that loads MPI through the backend and initializes
  it itself can abort.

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
