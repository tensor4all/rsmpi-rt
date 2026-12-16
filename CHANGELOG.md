# RSMPI Release Notes

## Unreleased

The dynamic-process calls work under `mpi-native-sys-backend` through `ffi`: `MPI_Comm_spawn`, `MPI_Comm_spawn_multiple`, `MPI_Comm_accept`, `MPI_Comm_connect` and `MPI_Comm_join`, with `RSMPI_ARGV_NULL`, `RSMPI_ARGVS_NULL` and `RSMPI_ERRCODES_IGNORE` (the null pointer in every family, header lines cited). `MPI_Comm_spawn_multiple` is hand-written: its array of `MPI_Info` handles is narrowed on the root in the MPICH arm. The scenario `dynamic_processes` spawns children of the test binary, which initialise MPI through the backend and print their own `ok` lines (the runner requires them), and reaches `MPI_Open_port`, `MPI_Close_port`, `MPI_Comm_disconnect`, `MPI_Comm_get_parent` and `MPI_Comm_remote_size` as well; the examples `spawn` and `spawn_multiple` leave the expected-stub list of `ci/run-examples-native.sh` and pass. Where a leg's library or launcher cannot do a part (the matrix comment of `.github/workflows/native.yml` lists the declarations), the scenario states it on every rank and the runner requires that line; the carried-but-unreachable names on such a leg are listed in the pull request.

CI: every Linux job removes the hosted runner's `packages.microsoft.com` apt source before `apt-get update` (`ci/drop-microsoft-apt-source.sh`, called from `native.yml`, `interop.yml`, `test.yaml` and `docs.yml`). When that server answered `403 Forbidden`, `apt-get update` failed and the job stopped before it built anything; no job installs a package from that source.

The rest of the one-sided window surface that needs no decision works under `mpi-native-sys-backend` through `ffi`: `MPI_Win_allocate_shared`, `MPI_Win_create_dynamic`, the request-based `MPI_Rput`, `MPI_Rget`, `MPI_Raccumulate` and `MPI_Rget_accumulate`, and `RSMPI_WIN_FLAVOR_SHARED`, `RSMPI_WIN_FLAVOR_DYNAMIC`, `RSMPI_REPLACE` and `RSMPI_NO_OP` with per-family values cited in the constant table. The scenario `rma_windows_more` reaches each name and, through them, the generated `MPI_Win_shared_query`, `MPI_Win_attach`, `MPI_Win_detach`, `MPI_Win_sync` and `MPI_Get_accumulate`: a shared-memory window whose segments are loaded through the pointers of `MPI_Win_shared_query` after `MPI_Win_sync`, a barrier and `MPI_Win_sync` inside `MPI_Win_lock_all`, a dynamic window whose attached buffers are addressed with `MPI_Get_address`, the four request-based calls, `MPI_REPLACE` onto a nonzero target and `MPI_NO_OP` with `MPI_Get_accumulate`, `MPI_Fetch_and_op` and `MPI_Rget_accumulate`. Completing a request of `MPI_Rput` or `MPI_Raccumulate` only frees the origin buffer (MPI-4.1 section 12.3.5), so the scenario flushes before it reads. Of the window surface only the callbacks and the Fortran conversions are not carried; the standard ABI family has no CI lane, so its values are cited only.

One-sided windows work under `mpi-native-sys-backend` through `ffi`: `MPI_Win_create`, `MPI_Win_allocate`, `MPI_Win_free`, `MPI_Win_get_group`, `MPI_Win_get_info` and `MPI_Win_get_errhandler`, together with `RSMPI_WIN_NULL`, the window attribute keys `RSMPI_WIN_BASE`, `RSMPI_WIN_SIZE`, `RSMPI_WIN_DISP_UNIT`, `RSMPI_WIN_CREATE_FLAVOR` and `RSMPI_WIN_MODEL`, `RSMPI_WIN_FLAVOR_CREATE`, `RSMPI_WIN_FLAVOR_ALLOCATE`, `RSMPI_WIN_SEPARATE`, `RSMPI_WIN_UNIFIED`, `RSMPI_MODE_NOCHECK`, `RSMPI_MODE_NOSTORE`, `RSMPI_MODE_NOPUT`, `RSMPI_MODE_NOPRECEDE`, `RSMPI_MODE_NOSUCCEED`, `RSMPI_LOCK_EXCLUSIVE` and `RSMPI_LOCK_SHARED` with per-family values. The scenario `rma_windows` reaches each name and, through them, the generated `MPI_Put`, `MPI_Get`, `MPI_Accumulate`, `MPI_Fetch_and_op`, `MPI_Compare_and_swap`, `MPI_Win_fence`, `MPI_Win_post`, `MPI_Win_start`, `MPI_Win_complete`, `MPI_Win_wait`, `MPI_Win_test`, `MPI_Win_lock`, `MPI_Win_unlock`, `MPI_Win_lock_all`, `MPI_Win_unlock_all`, `MPI_Win_flush`, `MPI_Win_flush_all`, `MPI_Win_flush_local`, `MPI_Win_flush_local_all`, `MPI_Win_get_attr` and `MPI_Win_set_errhandler`. The assertion values rest on the cited headers and on the library accepting them (the standard lets an implementation ignore an assertion); the standard ABI family has no CI lane, so its values are cited only.

`Complex32` works under `mpi-native-sys-backend`: its datatype comes from `RSMPI_FLOAT_COMPLEX_fn`, which was a stub, so any use of `Complex32` as a message type raised `UnsupportedMpiCall`. It is now carried as an alias of `MPI_C_FLOAT_COMPLEX` (the same handle as `RSMPI_C_FLOAT_COMPLEX`; the predefined-datatype scenario checks name and handle, and the new scenario `complex32_round_trip` broadcasts `Complex32` values, with no reduction operation). The four extensions `MPIX_Query_cuda_support`, `MPIX_Query_hip_support`, `MPIX_Query_rocm_support` and `MPIX_Query_ze_support` are carried as thunks, no longer stubs: a library that exports one returns its answer, and a library that lacks it still raises `UnsupportedMpiCall` with `reason: NotExported` at the call (counted once by `stub_hits`), as for every carried function. Which of the four a library exports differs between MPICH and Open MPI, so the scenario `mpix_query` takes the expected set from `nm -D --defined-only` on the loaded library (`ci/run-native-scenarios.sh`, passed in `RSMPI_NATIVE_EXPECT_MPIX`; with `RSMPI_NATIVE_EXPECT_FAMILY` set a missing variable fails) and requires each exported name to return 0 or 1 and each missing one to raise `NotExported`. `ci/check-native-symbols.sh` leaves these four, and only these, out of its export check. The scenario run now also requires the `ok` line of `mpix_query` and `complex32_round_trip` from every rank. The stub count falls from 148 to 143.

The shared file pointer and ordered MPI-IO calls work under `mpi-native-sys-backend` through `ffi`: `MPI_File_read_shared`, `_write_shared`, `_seek_shared`, `_get_position_shared`, `_iread_shared`, `_iwrite_shared`, `_read_ordered`, `_write_ordered` and the split forms `_read_ordered_begin`/`_end` and `_write_ordered_begin`/`_end`, together with `RSMPI_MODE_WRONLY`, `RSMPI_MODE_UNIQUE_OPEN`, `RSMPI_MODE_SEQUENTIAL` and `RSMPI_DISPLACEMENT_CURRENT` (values per family, cited in the constant table). The calls are generated and pass through to the library; the scenario `mpi_io_shared` runs each of them on every `native.yml` leg: a single writer against the individual pointer, every rank writing with no order asserted (MPI-4.1 section 14.4.4 leaves the order of the noncollective calls open), `seek_shared` with the three whences, the exact ordered layout, the split and nonblocking forms, and a `MODE_SEQUENTIAL` file whose view is set with `MPI_DISPLACEMENT_CURRENT`. `MODE_UNIQUE_OPEN` is a promise of the caller with no effect the standard defines, so only its value and the library accepting it (`MPI_File_get_amode`) are shown, and the standard ABI family has no lane (its values are cited only). `MPI_File_seek_shared` is collective but need not synchronise, so a caller that reads the shared pointer on several ranks must keep them apart from a seek (the scenario puts a barrier on each side).

CI runs the existing examples under `mpi-native-sys-backend`: `ci/run-examples-native.sh` (a step of `native.yml` on every leg) runs
each example at 2 and 3 processes and compares the outcome with an expected list of the examples that still reach a stub, each with
the one stub it reaches. It fails on an unexpected failure or timeout, on a listed example that passes (the list shrinks on purpose),
on another stub than listed, and on a changed example count. The oversubscribe settings and the `spawn_multiple` skip of
`ci/run-examples.sh` moved into `ci/examples-common.sh`, which both scripts source; their behaviour is unchanged.

`MPI_Ialltoallw` and `MPI_Ineighbor_alltoallw` work under `mpi-native-sys-backend` through `ffi`. The MPICH arm narrows the datatype
arrays into heap arrays before the call and, once the post succeeded, keeps them in a table keyed by the request until a completion
call reports it complete (`MPI_Wait`, `MPI_Test` and the six array forms; the entry of an element whose handle was not
`MPI_REQUEST_NULL` before the call and is afterwards is released, whatever the return code), because MPI-4.1 section 6.12 lets the
library read them until then. Only the MPICH arm allocates; the other families pass the caller's arrays through. `MPI_Request_free`
on a pending request that holds arrays is refused before the library is called, with a panic carrying the new
`UnsupportedReason::PendingCollective` (an addition to the `#[non_exhaustive]` enum); the request is unchanged and must still be
completed. The new function `mpi_native_sys::held_datatype_arrays()` counts the requests that hold arrays, and the scenario binary
requires it to be 0 at the end. The scenario `w_collectives` gains the nonblocking steps (every completion form, an `MPI_Test` that
does not complete, `MPI_ERR_IN_STATUS`, `MPI_UNDEFINED` and the refusal), and the two MPICH legs of `native.yml` run it under valgrind
(`RSMPI_NATIVE_VALGRIND=1` in `ci/run-native-scenarios.sh`, with `--undef-value-errors=no`) as a guard against a late read of the freed arrays.

`MPI_Alltoallw` and `MPI_Neighbor_alltoallw` work under `mpi-native-sys-backend` through `ffi`. Both take an array of datatype
handles per direction, so they are hand-written: the MPICH arm asks the library how many peers the call has (the size of the
remote group on an inter-communicator, else of the communicator; for the neighbour form `2 * ndims` on a Cartesian communicator,
the neighbour count on a graph, the out- and in-degree on a distributed graph, nothing without a topology), narrows that many
handles of each array into scratch that is never written back and dropped when the call returns, and under `MPI_IN_PLACE`
passes `recvtypes` in place of the ignored `sendtypes`. The other families pass every argument through. The scenario
`w_collectives` gives every peer its own datatype (two `MPI_INT32_T`, or a vector of two `i32` with a stride that differs between the
send and the receive side) and checks every byte of the receive buffer, against a sentinel outside the received elements and
in the slots of `MPI_PROC_NULL`. It runs the exchange on a communicator, in place (with `sendtypes` of `usize::MAX` and counts and
displacements of -1), on an inter-communicator of `{0}` and `{1..size-1}` (the two groups differ in size from 3 ranks on; of the CI runs, only the one with 4 ranks), and
on a Cartesian, a graph and a distributed graph communicator (a star, with in- and out-degree different on every rank).

`#[derive(Equivalence)]` works in a process where a host (MPI.jl, mpi4py) initialized MPI. Every derived type runs
`mpi::datatype::internal::check_derive_equivalence_universe_state` once, and that function unwrapped the state that only
`mpi::initialize*` records, so in such a process the first use of a derived type panicked with `called
Option::unwrap() on a None value`, on both backends. When no such state is recorded, the check now asks the library which
thread is the main one (`MPI_Is_thread_main`). The three panics are unchanged, with their texts (before `MPI_Init`, after
`MPI_Finalize`, and a first use on a thread other than the main one when the threading level is below `Multiple`), and
the `mpi::initialize*` path is untouched. The scenario `native_derive_host` initializes MPI through `ffi` and runs
all of it, under the native backend.

`MPI_Type_create_subarray` and `MPI_Type_create_darray` work under `mpi-native-sys-backend` through `ffi`, with
`RSMPI_COMBINER_SUBARRAY`, `RSMPI_COMBINER_DARRAY`, `RSMPI_ORDER_C`, `RSMPI_ORDER_FORTRAN`, `RSMPI_DISTRIBUTE_BLOCK`,
`_CYCLIC`, `_NONE` and `_DFLT_DARG` (with their `_fn` twins): the two calls are generated thunks that read their integer
arrays and write only the new handle, and the six constants are rows of the constants table. The scenario
`derived_datatypes` sends a subarray of a 4 x 6 grid in both orders, and a distributed array over the process grid
`[size / 2, 2, 1]` (cyclic, block and not distributed, with the default distribution argument) in both orders, whose
owned elements it compares with the layout MPI-4.1 section 5.1.4 defines; the darray step needs an even number of ranks.
It also decodes both types with `MPI_Type_get_contents`. `RSMPI_DISTRIBUTE_NONE` is carried but only shown to reach the
library: the standard requires one process in that dimension, where it lays out like `BLOCK` and `CYCLIC`, so the scenario
cannot tell it from them by data.

`UserDatatype::structured` (and `UncommittedUserDatatype::structured`) work under `mpi-native-sys-backend`, as do
`MPI_Type_create_struct`, `MPI_Type_get_contents` and `RSMPI_COMBINER_STRUCT` through `ffi`. The two calls take arrays of
datatype handles, so they are hand-written: the MPICH arm narrows the types array of `MPI_Type_create_struct` into a scratch
that is never written back, and has `MPI_Type_get_contents` write its datatypes into a zeroed scratch, of which it widens the
`num_datatypes` entries that `MPI_Type_get_envelope` reports; the other families pass the arrays through.
`RSMPI_BOTTOM` is carried as a null pointer in every family. The scenario `derived_datatypes` sends a `#[repr(C)]` struct
through `structured` (the call `#[derive(Equivalence)]` expands to) and through the raw call, decodes every constructor of
the scenario with `MPI_Type_get_contents`, and sends a struct type with absolute displacements from `RSMPI_BOTTOM()`.
`#[derive(Equivalence)]` itself is run by the separate scenario `native_derive_host` (built with the `derive` feature), not by
`derived_datatypes`.

The byte-displacement constructors of `UserDatatype` and `UncommittedUserDatatype` (`heterogeneous_vector`,
`heterogeneous_indexed` and `heterogeneous_indexed_block`) work under `mpi-native-sys-backend`, and so does
`MPI_Type_create_resized` through `ffi`: the four calls are generated thunks (their `MPI_Aint` arguments are passed through,
and each call writes only its new handle), and `RSMPI_COMBINER_HVECTOR`, `_HINDEXED`, `_HINDEXED_BLOCK` and `_RESIZED` (with their `_fn`
twins) are carried. The scenario `derived_datatypes` sends each constructor's layout around a ring, and sends two
instances of a resized type (`lb = -4`, `extent = 16`) from byte 4 of an array, so a wrong extent changes the data. It also
reaches `MPI_Type_get_true_extent` and `MPI_Type_get_true_extent_x` for the first time.

`UserDatatype` and `UncommittedUserDatatype` work under `mpi-native-sys-backend` for the integer-count constructors
(`contiguous`, `vector`, `indexed` and `indexed_block`), for `Clone` (`MPI_Type_dup`) and for `Drop`
(`MPI_Type_free`), as does `commit`: the seven calls are generated thunks, and `RSMPI_COMBINER_DUP`, `_CONTIGUOUS`,
`_VECTOR`, `_INDEXED` and `_INDEXED_BLOCK` (with their `_fn` twins) are carried. The new scenario `derived_datatypes`
sends each layout around a ring, checks sizes, extents and envelopes, and reaches the pack family
(`MPI_Pack`, `MPI_Pack_external` with `external32`, and their inverses) for the first time.

`RSMPI_ERRHANDLER_NULL` and `RSMPI_INFO_ENV` (with their `_fn` twins) are carried: the first two new rows of the
constants table, no longer stubs. The `out_handles` scenario checks that `MPI_Errhandler_free` leaves
`RSMPI_ERRHANDLER_NULL()` in the handle, and that `MPI_Info_get_nkeys` and `MPI_Info_dup` accept `RSMPI_INFO_ENV()`
(whose keys are implementation-defined and not asserted). The values are the MPICH and standard-ABI header literals and
the Open MPI symbols `ompi_mpi_errhandler_null` and `ompi_mpi_info_env`.

Fix: `RequestCollection::wait_any()`, `test_any()`, `wait_some()`, and `test_some()` now check
for `MPI_UNDEFINED` before casting the returned index or count to `usize`. When the collection has
no active requests (empty or all requests already completed), `wait_any()` and `test_any()` return
`None` and `wait_some()` and `test_some()` clear `result` and return immediately with `result`
empty, matching MPI-4.1 section 3.7.5 instead of panicking.

Internal refactor, no behaviour change: the predefined constants of `mpi-native-sys` are one row each in the new
`const_table!` of `consts.rs` (the `Consts` field, the three per-family values, the accessor pair and the sources
of the values), which generates the struct, `Consts::for_family` and the `RSMPI_*` accessors that `constants.rs`
re-exports. No accessor, value or public path changes. The generators read the table, and `gen/coverage.md` is
checked against it and the stub list by a unit test (`cargo test -p mpi-native-sys capability`).

A carried call made while no MPI library can be loaded now raises `UnsupportedMpiCall` with the new
`UnsupportedReason::NotLoaded` and its own name, counted by `stub_hits()`, instead of a plain `String` panic that
`stub_hits()` did not count. Every carried `thunk!` function, `constant!` accessor, hand-written function and pointer
constant passes its name to the new `loader::loaded_for(name)` (the macros do it with `stringify!`, so the generated
call sites are unchanged; the hand-written ones name themselves in one line), and plain `loaded()` is removed.
The payload stays `Copy` and cannot hold the `LoadError`, whose text the default panic hook would not print for a
non-string payload anyway, so the first `NotLoaded` of a process writes it to stderr once; `standalone()` still
returns it as its `Err`, unchanged. `tests/native_not_loaded.rs` makes the load fail with a nonexistent
`MPI_NATIVE_LIB` in a child process, on every leg, and checks a `thunk!` function, `MPI_Iprobe`, `MPI_Abort`, a
`constant!` accessor and `RSMPI_IN_PLACE`. The README names the reason next to the refusals.

Fix: `CartesianCommunicator::coordinates_to_rank` of the safe layer checked the coordinates of a non-periodic
dimension against `1..=dims[i]` where MPI's `MPI_Cart_rank` takes `0..dims[i]`, so coordinate 0 panicked although it is
valid, and `dims[i]` passed the check and went to MPI. The check is now `0 <= coord < dims[i]`; a periodic dimension is
unchanged (any coordinate, MPI wraps it). An out-of-range coordinate of a non-periodic dimension still panics; the panic
messages are reworded (they said "non-period" and "CartesianCoordinator"). The new `cartesian_coords` scenario converts
every coordinate of a grid with one non-periodic and one periodic dimension to its rank and back, and `examples/cartesian.rs`
does the same.

`mpi-native-sys` carries the inter-communicators that do not need dynamic processes: `MPI_Intercomm_create`,
`MPI_Intercomm_merge`, `MPI_Comm_remote_group`, `MPI_Comm_disconnect` and `RSMPI_ROOT`(`_fn`). The first three are
generated `ho` entries of `OUT_HANDLE_KINDS` like the communicator constructors, `MPI_Comm_disconnect` a generated `hio`
entry (its `comm` is in/out and is set to `MPI_COMM_NULL`, MPI-4.1 section 11.10.4, which bars it only for
`MPI_COMM_WORLD` and `MPI_COMM_SELF`). `RSMPI_ROOT` is a table value per family (new field `Consts::root`, header lines
cited in `consts.rs`): -3 in MPICH, -4 in Open MPI and in the standard ABI. In the safe layer `InterCommunicator::remote_group`
and `merge`, and the drop of an `InterCommunicator` (which calls `MPI_Comm_disconnect`), no longer panic; the safe layer
has no constructor of an inter-communicator that does not spawn, so the new `intercomm` scenario builds one with the raw
`MPI_Intercomm_create` and wraps it with `InterCommunicator::try_from_raw`. The scenario splits the world by rank parity,
checks the remote group by world ranks, broadcasts over the inter-communicator from each side (the root passes
`RSMPI_ROOT()`, the other processes of its group `RSMPI_PROC_NULL()`), checks the merged order and disconnects. Still
stubs: `MPI_Comm_spawn`, `_spawn_multiple`, `_accept`, `_connect`, `_join` and their constants.

`mpi-native-sys` carries the four split collective data-access pairs that are not ordered: `MPI_File_read_all_begin`
and `_end`, `_read_at_all_begin` and `_end`, `_write_all_begin` and `_end`, `_write_at_all_begin` and `_end`. They are
generated: the file handle is by value (kind `f`), `MPI_Offset` passes through, the `_begin` calls are entries of
`CARRIED_FILE` and the `_end` calls, which write an `MPI_Status`, are entries of `STATUS_OUT` (the `s` kind, read back
only when the call returned 0). The wrapper keeps no pairing state; the library does. The classifier's "later: split
collective" reason is gone, since no stub is left in that group; `MPI_File_read_ordered_begin`, `_end` and the two
`write` forms stay stubs, now with the shared file pointer as their reason, as the callbacks keep theirs. The new
`mpi_io_split` scenario runs the raw calls on a shared file with every pair ended before the next begins: a
`_write_at_all_begin`, a point-to-point exchange whose values are checked, and the `_end` with a status whose count is
checked; `_write_all_begin` and `_end` after a seek, once with a status and once with `MPI_STATUS_IGNORE`; and, after
sync, barrier, sync, the next rank's regions read with `_read_at_all_begin` and `_end` and, after a seek, with
`_read_all_begin` and `_end`, counts and every value checked. It asserts nothing about when the data of a pair is
visible before its `_end`, and it never calls `MPI_File_preallocate` or `MPI_Waitall`.

`mpi-native-sys` carries the persistent point-to-point requests, the second half of the request lifecycle: the five
`MPI_Send_init`, `MPI_Bsend_init`, `MPI_Ssend_init`, `MPI_Rsend_init` and `MPI_Recv_init`, `MPI_Start` and
`MPI_Startall`. They are `ffi` surface only: the safe layer calls none of them. The five `*_init` calls are
generated `ho` entries like `MPI_Isend`, and `MPI_Start` is a generated `hio` entry like `MPI_Cancel` (a started
persistent request is the same request, now active, so the slot seeded from the caller's handle is written back
unchanged). `MPI_Startall` is hand-written on the request-array scratch of `MPI_Waitall`: the MPICH arm narrows the
caller's handles into a `c_int` scratch and copies them back **whatever the return code is**, the same rule as
`MPI_Waitall`, although the standard does not change the handles; the pointer families pass the caller's array
through. The `rc != 0` branch is reasoned, not shown. The new `persistent_requests` scenario runs a ring of
`MPI_Send_init` and `MPI_Recv_init` through `MPI_Start` and `MPI_Wait` twice with different values per round, checks
that the request is inactive and not `MPI_REQUEST_NULL` between rounds and that `MPI_Test` on it returns flag 1 and
the empty status of MPI-4.1 section 3.7.3, runs `MPI_Startall` over the ring (also with no request) and over 18
requests (more than the inline buffer holds), runs `MPI_Ssend_init`, `MPI_Rsend_init` after a handshake that proves
the receive is posted, and `MPI_Bsend_init` in a buffer of `MPI_Pack_size + RSMPI_BSEND_OVERHEAD()` bytes, and
frees every inactive request with `MPI_Request_free`.

`mpi-native-sys` carries the eight nonblocking MPI-IO data-access calls: `MPI_File_iread`, `_iread_all`, `_iread_at`,
`_iread_at_all`, `_iwrite`, `_iwrite_all`, `_iwrite_at` and `_iwrite_at_all`. They are generated: the file handle is
by value (kind `f`), `MPI_Offset` passes through and `request` is an `ho` entry of `OUT_HANDLE_KINDS`, written only
when the call succeeded (on MPICH the `c_int` slot is copied back only then). The classifier's "later: nonblocking"
reason no longer applies to them; `MPI_File_iread_shared` and `_iwrite_shared` stay stubs, now with the shared file
pointer as their reason, as `MPI_File_call_errhandler` keeps its. The new
`mpi_io_nonblocking` scenario runs the raw calls on a shared file: every rank writes its own regions with
`_iwrite_at`, `_iwrite_at_all`, `_iwrite` and `_iwrite_all`, completes each with `MPI_Wait` and checks the element
count of the waited status; after sync, barrier, sync it reads another rank's regions with the four read forms and
checks every value; one step keeps an `_iwrite_at` and an `_iread_at` outstanding together. It asserts nothing about
when a nonblocking write becomes visible before the sync-barrier-sync, and it never completes a request that can
fail through `MPI_Waitall`.

`mpi-native-sys` carries the first half of the request lifecycle: `MPI_Request_free`, `MPI_Cancel`, `MPI_Ibsend`,
`MPI_Irsend`, `MPI_Imrecv` and `RSMPI_BSEND_OVERHEAD`, the `ffi` calls behind the safe layer's `Request::cancel`,
`immediate_buffered_send`, `immediate_ready_send` and `immediate_matched_receive_into` (the scenario runs the raw
calls, not those safe methods). `MPI_Ibsend` and
`MPI_Irsend` are generated `ho` entries like `MPI_Isend`, and `MPI_Cancel` is a generated `hio` entry (it leaves the
request to be completed by `MPI_Wait`, so the copy-back writes the same handle). `MPI_Request_free` and `MPI_Imrecv`
are hand-written: the request of the first and the message of the second are written back **whatever the return code
is**, like `MPI_Wait` and `MPI_Mrecv`, while the request `MPI_Imrecv` produces is written only on success. The
`rc != 0` branches are reasoned, not shown. `RSMPI_BSEND_OVERHEAD` is a table value per family (new field
`Consts::bsend_overhead`, header lines cited in `consts.rs`); MPICH fills it in at configure time, so the table's 96 is
the value of the standard ABI header's comment. The new `request_lifecycle` scenario frees an `MPI_Isend` and
receives it, cancels an unmatched `MPI_Irecv` and checks `MPI_Test_cancelled`, runs `MPI_Ibsend` in a buffer of
`MPI_Pack_size + RSMPI_BSEND_OVERHEAD()` bytes, runs `MPI_Irsend` after a handshake that proves the receive is posted,
and runs `MPI_Mprobe` with `MPI_Imrecv`. It asserts nothing about cancelling a send.

`mpi-native-sys` carries sixteen communicator, topology and group constructors, all generated with their out-handle
as an `ho` entry of `OUT_HANDLE_KINDS` (the call only writes it; on MPICH the slot is copied back only when the call
returned 0): `MPI_Comm_split`, `_split_type`, `_create`, `_create_group` and `_dup_with_info`, `MPI_Comm_get_info`,
`MPI_Cart_create`, `MPI_Cart_sub`, `MPI_Graph_create`, `MPI_Dist_graph_create`, and the group operations
`MPI_Group_union`, `_intersection`, `_difference`, `_excl`, `_range_incl` and `_range_excl`. The generator accepts the
`ranges: *mut [c_int; 3]` argument of the two range calls as a plain pointer (the C prototype is `int ranges[][3]`,
a pointer to `int` triples in all three families); no new `thunk!` kind was added. The new `comm_constructors`
scenario reaches each of them, and with them the topology queries `MPI_Topo_test`, `MPI_Cartdim_get`, `MPI_Cart_get`,
`MPI_Cart_rank`, `MPI_Cart_shift`, `MPI_Graphdims_get`, `MPI_Graph_neighbors_count`, `MPI_Graph_neighbors`,
`MPI_Dist_graph_neighbors_count` and `MPI_Dist_graph_neighbors`. `MPI_Comm_split_type` is checked for membership and
key order only, not for which ranks share a node, and `MPI_Comm_get_info` for a usable handle, not for the hint that
was set (an implementation may drop hints). The `handle-out` names that remain stubs, by group: the nonblocking
collectives and `MPI_Comm_idup`, the derived datatypes, the windows,
the dynamic processes, `MPI_Op_free`, and `MPI_Type_create_f90_*`.

`mpi-native-sys` carries the nonblocking collectives that take plain buffers: the sixteen `MPI_I*` collectives
(`MPI_Ibarrier`, `_Ibcast`, `_Igather`, `_Igatherv`, `_Iscatter`, `_Iscatterv`, `_Iallgather`, `_Iallgatherv`,
`_Ialltoall`, `_Ialltoallv`, `_Ireduce`, `_Iallreduce`, `_Ireduce_scatter_block`, `_Ireduce_scatter`, `_Iscan`,
`_Iexscan`), `MPI_Ineighbor_allgather`, `_allgatherv`, `_alltoall` and `_alltoallv`, and `MPI_Comm_idup`. All are
generated: `request` is an `ho` entry of `OUT_HANDLE_KINDS`, written only when the call succeeded, and
`MPI_Comm_idup` has `newcomm` as a second `ho` entry (the MPICH arm copies its slot when the call returns, which
is right because MPICH publishes `*newcomm` before returning; the communicator is usable only after the request
completed). The new scenario `nonblocking_collectives` reaches
every one of them, through the safe `immediate_*` methods where they exist, and starts each request in the same
order on every rank. `MPI_Ialltoallw` and `MPI_Ineighbor_alltoallw` stay stubs: their datatype arrays need the
handle-array path, which comes with the derived-datatype work.

`mpi-native-sys` generates `MPI_Recv` and `MPI_Mprobe`; both were hand-written before the generic `s` and `ho` kinds
existed. They are entries of `STATUS_OUT` (and, for the `message` of `MPI_Mprobe`, of `OUT_HANDLE_KINDS`), and
`is_generated` now opens a name that is in both tables. Behaviour changes only after a failed call: the status is read
back only when the call returned 0, as before, and `MPI_Mprobe` no longer overwrites the caller's message with an
unwritten value when it fails (the MPICH arm copies its slot only when the call returned 0, the pointer families pass
the caller's pointer through). `MPI_Mrecv` stays hand-written: its message is in/out and is written back whatever the
return code is, like the request of `MPI_Wait`, which `hio` would not do on MPICH. The `status_out` scenario now calls
`MPI_Recv`, `MPI_Mprobe` and `MPI_Mrecv` directly (they were reached only through the safe layer or not at all) and
checks source, tag and `MPI_Get_count` after each, `MPI_Mrecv` leaving `MPI_MESSAGE_NULL`, `MPI_STATUS_IGNORE`, and the
null process (an empty status; `MPI_MESSAGE_NO_PROC` from `MPI_Mprobe`).

`mpi-native-sys` carries `MPI_Status_set_elements`, `MPI_Status_set_elements_x` and `MPI_Status_set_cancelled`
(generated). They use a new raw-only status kind, `sr`, of `thunk!`: the library gets the caller's status and
nothing is read back, because the setters change the library's own bytes and define no source, tag or error
(under the `s` kind the read-back would copy the library's bytes over a `MPI_SOURCE` and `MPI_TAG` that the
caller had filled in). The generator opens them from a `STATUS_RAW` table of `gen/classify_stubs.py`, next to
`STATUS_OUT`. The `status_set` scenario sets and reads back an element count, a count of `2^31 + 3` bytes (which
does not fit in a `c_int`) and the cancelled flag on the status of a real receive, checks that the neutral source
and tag stay as they were, and sets all three on a zeroed status whose public fields the caller pre-set. The
`MPI_Status_c2f` and `MPI_Status_f2c` conversions stay stubs, with the other Fortran names.

`mpi-native-sys` carries the status-array calls: `MPI_Waitall`, `MPI_Testall`, `MPI_Waitsome`, `MPI_Testsome`,
`MPI_Waitany` and `MPI_Testany` (hand-written), and `RSMPI_STATUSES_IGNORE` (the neutral null, translated to the
family's own sentinel). The families' `MPI_Status` is 20, 24 or 32 bytes (new table field `Consts::status_size`,
header sources in `consts.rs`) and the neutral one 80, so the library gets a scratch status array in its own
layout, copied in before and out after the call, and an MPICH request array narrowed to `int` and written back
for every element whatever the return code is. The scratch helper keeps up to 16 requests or 16 statuses inline and
allocates only above that. `MPI_SOURCE` and `MPI_TAG` are read from the elements the call defines (compact
first `outcount` for `MPI_Waitsome`/`MPI_Testsome`), also under `MPI_ERR_IN_STATUS`, which is matched by raw
code or by class; `MPI_ERROR` is copied only under `MPI_ERR_IN_STATUS` (MPI-4.1 section 3.2.5), unlike the
single-status calls. The new `status_arrays` scenario checks each call element by element, `MPI_ERROR` under
success and under a truncated receive (which the standard calls erroneous, so that step rests on a
measurement, and goes through `MPI_Testall`: the Open MPI of the older CI image never returns from an
`MPI_Waitall` that finds a request already completed with an error when the thread level is above
`MPI_THREAD_SINGLE` (the scenarios ask for `MPI_THREAD_FUNNELED`; `ompi/request/req_wait.c` L225 and L371 at tag
`v4.1.6`), and a plain C program hangs the same way, so no scenario runs the `MPI_ERR_IN_STATUS` path of
`MPI_Waitall`), and a call over more requests than the inline buffer holds.

`mpi-native-sys` carries the eight blocking MPI-IO data-access calls: `MPI_File_read`, `_read_all`, `_read_at`,
`_read_at_all`, `_write`, `_write_all`, `_write_at` and `_write_at_all` (generated; the `MPI_File` is by value, the
`MPI_Offset` of the `_at` forms is passed through, and the status is read back like the other generated `s` calls).
They are entries of the `STATUS_OUT` table of `gen/classify_stubs.py`, and `FILE_NAMES` now also takes the
`MPI_File_*` keys of that table, so no third allowlist was added. The `mpi_io` scenario writes and reads back
`i32` regions on the shared file (explicit offsets, collective and noncollective, the individual file pointer,
`MPI_STATUS_IGNORE`, and a short read at the end of the file whose `MPI_Get_count` is the number of elements read),
and checks the counts and the file pointer. `RSMPI_MODE_WRONLY` stays a stub: only a failing read tells it apart
from `RSMPI_MODE_RDWR`, and MPI-4.1 section 14.2.1 names no error for that read, so a test would rest on behaviour
the standard does not mandate. The MPI-IO names that remain stubs are the shared file pointer,
`MPI_File_call_errhandler` (callbacks) and the Fortran handle conversions (`MPI_File_c2f`, `_f2c`).

`mpi-native-sys` carries the single-request calls: `MPI_Isend`, `MPI_Irecv` and `MPI_Issend` (generated;
`request` is an `ho` entry of `OUT_HANDLE_KINDS`, written only when the call succeeded, because on failure no
request exists) and `MPI_Wait`, `MPI_Test` and `MPI_Request_get_status` (hand-written). The status is read back
when `MPI_Wait` returns 0 and when `MPI_Test` or `MPI_Request_get_status` returns 0 with `flag != 0`;
`MPI_Request_get_status` takes the request by value and leaves it active. The request of `MPI_Wait` and
`MPI_Test` is written back **whatever the return code is**: the pointer families pass the caller's pointer
through, and the MPICH arm copies its `c_int` slot (which starts from the caller's handle) back
unconditionally to match. That differs from `ho`/`hio`, which copy only on success; the branch for a nonzero
return code is reasoned, not shown by a test, because the standard does not say what the request is after a
failed completion. The new `requests` scenario exercises all six, through the safe layer where it exists.

The `mpi_io` scenario of `tests/native_collectives.rs` checks `MPI_File_preallocate` on each rank's
own file over `MPI_COMM_SELF` instead of on the shared file
([#42](https://github.com/tensor4all/rsmpi-rt/issues/42)). Open MPI's ompio reads the file size on
each rank inside the call and makes one more collective call only on the ranks that saw the file
smaller than the request, so a rank that reads it after rank 0 has grown the file skips that call,
and its next `MPI_File_set_size` on the shared file failed with `MPI_ERR_OTHER` (16). The collective
`MPI_File_preallocate` on a shared file is no longer exercised.

`MPI_Comm_get_parent`, `MPI_Comm_dup`, `MPI_Comm_free`, `MPI_Comm_get_errhandler` and
`MPI_Errhandler_free` are now `thunk!` functions (`ho`/`hio` kinds) instead of hand-written ones.
The hand-written versions copied the library's slot into the caller's handle after every call, so
a failed call on an MPICH-ABI library (`rc != MPI_SUCCESS`) overwrote the caller's handle with the
slot's initial `0`, not even `MPI_COMM_NULL`; the `thunk!` kinds write the handle only on success,
as `MPI_Group_free` and the other out-handle functions already did. The scenario
`out_handle_failures` of `tests/native_collectives.rs` makes the four of them that the standard
lets fail do so under `MPI_ERRORS_RETURN`. The header comment of `generated_thunks.rs` no longer
claims that the MPI-IO accessors are stubs.

`mpi_native_sys::capability::availability` (A of
[#10](https://github.com/tensor4all/rsmpi-rt/issues/10) question 2) answers at run time, from the
carried list, the refusal list and a lookup in the loaded library, whether a full C name can be
called (`Availability::{Available, Unsupported(reason), UnknownName}`). It only attaches to a
library already in the process and never loads one, so it is an `Err` before one is attached,
except for a stub, an unknown name and a name computed in Rust that needs no library
(`MPI_Aint_add`, `RSMPI_SUCCESS`, the `pub const` values such as `STATUS_BYTES`), which it answers
without one. `mpi::environment::is_supported` is the bool for both backends (`true` for every name
on `mpi-sys-backend`; native: `Available` only, `false` before a library is attached unless the name
needs none). The README
states the supported floor ("Supported libraries").

`mpi-native-sys` carries four calls that write an `MPI_Status` and need no request: `MPI_Probe`,
`MPI_Improbe`, `MPI_Sendrecv` and `MPI_Sendrecv_replace`. The `s` kind of `thunk!` now reads the
status back into the neutral `MPI_Status` after the call (before, it existed and nothing used it), in
the MPICH arm and in the pointer arm, only when the call returned 0; `MPI_Improbe` is hand-written
and, like `MPI_Iprobe`, reads the status and sets the `MPI_Message` only when a message was matched.
The generator opens a `*mut MPI_Status` name only from an allowlist (`STATUS_OUT` in
`gen/classify_stubs.py`), and the new `status_out` scenario exercises all four, with
`RSMPI_STATUS_IGNORE` and the null process. Still stubs: the status-array calls (`MPI_Waitall` and the
others) wait for a per-family array layout; the MPI-IO reads and writes wait for a test of their own;
`MPI_Status_set_*` must not read back the fields; and the Fortran conversions `MPI_Status_c2f` and
`MPI_Status_f2c` go with the other `MPI_Fint` names. The single-request calls follow in the entry above.

The arithmetic and bit-op reduction scenario (`all_reduce_arithmetic_and_bit_ops`) now uses inputs
whose results differ, do not overflow and are exact at every rank count from 2 (it failed at 3 ranks
and overflowed at 16).

`mpi-native-sys` carries the MPI-IO calls that write no `MPI_Status`: `MPI_File_open`,
`MPI_File_close`, `MPI_File_delete`, `MPI_File_set_size`, `MPI_File_get_size`,
`MPI_File_preallocate`, `MPI_File_get_amode`, `MPI_File_seek`, `MPI_File_get_position`,
`MPI_File_get_byte_offset`, `MPI_File_set_view`, `MPI_File_get_view` (predefined types only),
`MPI_File_get_type_extent`, `MPI_File_set_atomicity`, `MPI_File_get_atomicity`, `MPI_File_sync`,
`MPI_File_get_group`, `MPI_File_get_info`, `MPI_File_set_info`, `MPI_File_get_errhandler` and
`MPI_File_set_errhandler`, with `RSMPI_FILE_NULL`, `RSMPI_MODE_CREATE`, `_RDONLY`, `_RDWR`,
`_EXCL`, `_DELETE_ON_CLOSE` and `_APPEND`, and `RSMPI_SEEK_SET`, `_CUR` and `_END`. `thunk!` has
two new kinds, `f` (an `MPI_File` by value) and `fp` (an `MPI_File *`): `MPI_File` is a pointer in
all three families, MPICH's ROMIO included, so it is passed through and never narrowed to a
32-bit handle. The generator opens an MPI-IO name only from an allowlist (`FILE_NAMES` in
`gen/classify_stubs.py`), and the new `mpi_io` scenario exercises every carried name and constant.
Reads and writes, the shared file pointer, `RSMPI_MODE_WRONLY`,
`_UNIQUE_OPEN` and `_SEQUENTIAL` and `RSMPI_DISPLACEMENT_CURRENT` stay stubs.

`examples/errors_return` builds on `mpi-native-sys-backend` again: it named the C macro
`ffi::MPI_ERR_RANK`, which only the `mpi-sys` bindings have. `mpi-sys` gets `RSMPI_ERR_RANK_fn()`,
the accessor `mpi-native-sys` already carried, and the example uses it. `native.yml` now builds
every example and test target under `mpi-native-sys-backend` (also with `user-operations`,
`derive` and `complex`), so another name that only one backend has fails CI on all four legs.

**Breaking.** `mpi-native-sys` 0.2.0 (part of #10, the maintainer's decision on question 2):
`UnsupportedMpiCall` has a new field `reason: UnsupportedReason`, and both types are
`#[non_exhaustive]`, so other crates build a payload with the new `UnsupportedMpiCall::new(name,
reason)` and cannot match the enum exhaustively. `UnsupportedReason` is `Stub` (a generated stub, as
before), `Refused` or `NotExported`. `MPI_Abort` under a host-owned MPI now raises `Refused` instead
of `Stub`; `tests/native_abort.rs` checks that under `mpiexec` on every `native.yml` leg.
A carried function that the loaded library does not export now raises `UnsupportedMpiCall` with
`reason: NotExported` at the call, counted in `stub_hits()`, instead of a plain panic; the miss is
not cached, so the next call looks up again. `tests/native_not_exported.rs` shows it on every
`native.yml` leg with a copy of the leg's library in which `ci/hide-symbol.py` hides one `thunk!`
name (`MPI_Comm_get_name`) and one hand-written name (`MPI_Iprobe`), next to a control
run on the original library. On the libraries of the lanes, the symbol guard still fails CI on a
missing carried name (the floor). `stub_hits()` keeps its name and counts every reason. `Display`
says which reason applies. The generated `stubs.rs` changes only in its header comment. The
crate-private `loader::host_owned()` is now `Loaded::host_owned()`. rsmpi-rt re-exports the payload
as `mpi::ffi::UnsupportedMpiCall`, so its next release is breaking as well; its own version number
is left to the release, and the `mpi-native-sys` requirement is now `0.2.0`.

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

`mpi_native_sys::capability::{CARRIED, STUBS, Backing}` is the generated list of carried and
stubbed names and what each carried name needs at run time (B of
[#10](https://github.com/tensor4all/rsmpi-rt/issues/10) question 2). It covers functions,
`RSMPI_*` accessors and the top-level `pub const` / `pub static` items of every file `lib.rs`
glob-re-exports (not `pub type` / `struct` / `enum`, nor names that exist only behind
`consts::`, `loader::` or `detect::`). It is written by `gen/gen_carried.py` (also run by
`gen_stubs.py`), and a unit test fails when the sources and the list disagree, name by name and
backing by backing. It says nothing about the loaded library; `availability` (above) combines it
with one.
Under `mpi-native-sys-backend` it is reachable as `mpi::ffi::capability` (`mpi::ffi` globs
`mpi_native_sys::*`); the default `mpi-sys` backend has no such module.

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
`MPI_LOCK_*`, `MPI_SEEK_*`, `MPI_COMBINER_*`, ...) are still stubs and panic at the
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

`ci/run-native-scenarios.sh` now fails a main run (2 and 4 ranks) whose log has any line containing
`: NOT EXERCISED:`. A scenario that cannot run its check prints that line and still passes, so a leg
could silently stop exercising a check; no leg prints one today. A library that legitimately lacks a
check must add an explicit allowance to the script in the same change.

That guard now has one allowance: on a host whose `uname -m` is not x86_64, the single line
`rank 0: all_reduce_long_double: NOT EXERCISED: long double layout of this target is not encoded`
(the scenario encodes only the x86-64 `long double`) is not a failure. It still fails on x86_64,
every other `NOT EXERCISED` line still fails on every host, and the allowance goes when the
aarch64 layout is encoded. `RSMPI_MAX_INFO_KEY` and `RSMPI_MAX_DATAREP_STRING` are new in `ffi` on
both backends (without the terminating NUL, like `RSMPI_MAX_OBJECT_NAME`): on the
`mpi-sys-backend` the installed library's own `MPI_MAX_INFO_KEY` and `MPI_MAX_DATAREP_STRING`, on
`mpi-native-sys` an upper bound over the families (256 and 128), not the loaded library's value. The
`mpi_io` scenario sizes its info-key and data-representation buffers with them instead of a fixed
512 bytes, and labels each of its `MPI_File_set_size` checks.

Fixed: `RequestCollection::wait_some()` and `test_some()` returned the status of the wrong request.
MPI writes the status of the i-th completion to `array_of_statuses[i]`, but both read
`statuses[indices[i]]`, so a completion at request index `k` got the status slot `k` (leftover or
zeroed data unless exactly the first `outcount` requests had completed). The index and the data of each
completion were already right. The new example `wait_some_statuses` completes the requests out of
order and checks the status of each completion (default backend; `MPI_Waitsome` and `MPI_Testsome`
are stubs on the native backend).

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
