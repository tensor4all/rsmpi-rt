#!/usr/bin/env python3
"""Classify every panic stub in src/stubs.rs into a coverage bucket.

Library of gen/gen_stubs.py, which writes coverage.md; running this file prints the same text.

The surface is every `ffi` name that the carried set does not define (src/functions.rs,
src/constants.rs, and the accessors of the `const_table!` rows in src/consts.rs); `gen/gen_stubs.py` imports `load_surface`/`classify` from
here and emits the `mechanical` bucket as `thunk!` lines. The last column of coverage.md says
whether a name is generated or still a panic stub.

Buckets (hardest wins): callback > handle-array > width > status-out > handle-out >
mechanical. `constant` (RSMPI_* accessors) and `refuse-candidate` (maintainer decision,
candidate only) are decided first. A separate column flags pointer arguments that can carry a
per-family sentinel (MPI_IN_PLACE, MPI_BOTTOM, ...). They are passed through as they are: the
RSMPI_* accessors return the loaded family's own value (the status sentinels are the neutral
null, which the thunks recognise).
"""
import pathlib, re, subprocess, sys

here = pathlib.Path(__file__).resolve().parent.parent / "src"

# A generated file that `cargo fmt --check` disagrees with fails CI on the next regeneration,
# so the generators emit exactly what rustfmt would produce: nightly rustfmt, the workspace
# config and the doc-comment flag that .github/workflows/lint.yaml passes. Any run of a generator
# therefore needs `rustup` with a nightly toolchain (docs/codegen.md); without it this raises a
# CalledProcessError / FileNotFoundError.
ROOT = here.parent.parent


def rustfmt(src):
    return subprocess.run(
        ["rustup", "run", "nightly", "rustfmt", "--edition", "2021", "--config-path", str(ROOT),
         "--config", "format_code_in_doc_comments=true", "--emit", "stdout"],
        input=src, capture_output=True, text=True, check=True,
    ).stdout


# Hand-written `pub fn`s (of the files src/lib.rs glob-re-exports) that are not a `thunk!`,
# a literal `resolve(.., "NAME")`, a `constant!` or an accessor of a `const_table!` row (src/consts.rs).
# gen/gen_carried.py fails on any other
# one, so a new hand-written function is classified on purpose. (Top-level `pub const` /
# `pub static` items are `Rust` without being listed here.) The drift test in
# src/capability/mod.rs derives each entry's expected backing from the function bodies.
# Computed in Rust, no library needed.
RUST_ONLY = {"MPI_Aint_add", "MPI_Aint_diff", "RSMPI_SUCCESS", "RSMPI_SUCCESS_fn",
             "RSMPI_ARGV_NULL", "RSMPI_ARGV_NULL_fn", "RSMPI_ARGVS_NULL", "RSMPI_ARGVS_NULL_fn",
             "RSMPI_ERRCODES_IGNORE", "RSMPI_ERRCODES_IGNORE_fn",
             "RSMPI_STATUS_IGNORE", "RSMPI_STATUS_IGNORE_fn",
             "RSMPI_STATUSES_IGNORE", "RSMPI_STATUSES_IGNORE_fn",
             "RSMPI_BOTTOM", "RSMPI_BOTTOM_fn"}
# Forwards to another carried function.
VIA = {"RSMPI_Wtime": "MPI_Wtime", "RSMPI_Wtick": "MPI_Wtick"}
# RSMPI_* accessors of the loaded family's table (pointer sentinels).
CONSTANT_FNS = {"RSMPI_FLOAT_COMPLEX_fn", "RSMPI_IN_PLACE","RSMPI_IN_PLACE_fn", "RSMPI_UNWEIGHTED", "RSMPI_UNWEIGHTED_fn",
                "RSMPI_WEIGHTS_EMPTY", "RSMPI_WEIGHTS_EMPTY_fn"}

# The `MPIX_Query_*` extensions (no arguments, `int` result). A library need not export them:
# a thunk whose symbol is missing raises `UnsupportedMpiCall` with `NotExported` at the call, so
# carrying them keeps the missing-symbol behaviour. name -> the scenario that reaches it.
MPIX_QUERY = {
    "MPIX_Query_cuda_support": "mpix_query",
    "MPIX_Query_hip_support": "mpix_query",
    "MPIX_Query_rocm_support": "mpix_query",
    "MPIX_Query_ze_support": "mpix_query",
}

HANDLES = {"MPI_Comm", "MPI_Datatype", "MPI_Errhandler", "MPI_File", "MPI_Group", "MPI_Info",
           "MPI_Message", "MPI_Op", "MPI_Request", "MPI_Win"}
WIDTH = {"MPI_Aint", "MPI_Count", "MPI_Offset", "MPI_Fint"}

# Candidates only; the maintainer decides.
REFUSE = {
    "MPI_Init": "host owns MPI; MPI_Init_thread is carried",
    "MPI_Pcontrol": "variadic profiling hook; cannot be forwarded through a fixed thunk",
    "MPI_Attr_get": "removed MPI-1 name",
    "MPI_Attr_put": "removed MPI-1 name",
    "MPI_Attr_delete": "removed MPI-1 name",
    "MPI_Keyval_create": "removed MPI-1 name",
    "MPI_Keyval_free": "removed MPI-1 name",
    "MPI_Errhandler_create": "removed MPI-1 name",
    "MPI_Errhandler_set": "removed MPI-1 name",
    "MPI_Errhandler_get": "removed MPI-1 name",
    "MPI_Address": "removed MPI-1 name",
    "MPI_Type_extent": "removed MPI-1 name",
    "MPI_Type_lb": "removed MPI-1 name",
    "MPI_Type_ub": "removed MPI-1 name",
    "MPI_Type_hvector": "removed MPI-1 name",
    "MPI_Type_hindexed": "removed MPI-1 name",
    "MPI_Type_struct": "removed MPI-1 name",
    "MPI_Handler_function": "removed MPI-1 name",
}

# The `handle-out` names the generator opens, name by name, together with the test that exercises
# each (tests/native_collectives.rs: the scenarios `out_handles`, `dist_graph_weights`, `requests`,
# `mpi_io`, `comm_constructors`, `request_lifecycle`, `mpi_io_nonblocking`, `persistent_requests`,
# `intercomm`, `derived_datatypes`, `mpi_io_shared`, `rma_windows` and `rma_windows_more`). The signature cannot say whether a `*mut MPI_Xxx` is only written (`ho`)
# or passed in and written back (`hio`), so each out-pointer parameter is listed with its kind. A
# name is opened only when every `*mut` single-handle parameter is in this table and every other
# parameter is mechanical. All other `handle-out` names stay stubs. Add a name here together with
# its test.
OUT_HANDLE_KINDS = {
    "MPI_Comm_group": {"group": "ho"},
    "MPI_Group_incl": {"newgroup": "ho"},
    "MPI_Group_free": {"group": "hio"},
    "MPI_Info_create": {"info": "ho"},
    "MPI_Info_dup": {"newinfo": "ho"},
    "MPI_Info_free": {"info": "hio"},
    # Scenario `dist_graph_weights`: the graph is freed with MPI_Comm_free (a `hio` thunk in functions.rs).
    "MPI_Dist_graph_create_adjacent": {"comm_dist_graph": "ho"},
    # Scenario `comm_constructors`: communicator, topology and group constructors. Each only writes
    # its new handle and never reads the old one (MPI-4.1 sections 7.3.2, 7.4.2 and 8.5).
    "MPI_Comm_split": {"newcomm": "ho"},
    "MPI_Comm_split_type": {"newcomm": "ho"},
    "MPI_Comm_create": {"newcomm": "ho"},
    "MPI_Comm_create_group": {"newcomm": "ho"},
    "MPI_Comm_dup_with_info": {"newcomm": "ho"},
    "MPI_Comm_get_info": {"info": "ho"},
    "MPI_Cart_create": {"comm_cart": "ho"},
    "MPI_Cart_sub": {"newcomm": "ho"},
    "MPI_Graph_create": {"comm_graph": "ho"},
    "MPI_Dist_graph_create": {"comm_dist_graph": "ho"},
    "MPI_Group_union": {"newgroup": "ho"},
    "MPI_Group_intersection": {"newgroup": "ho"},
    "MPI_Group_difference": {"newgroup": "ho"},
    "MPI_Group_excl": {"newgroup": "ho"},
    "MPI_Group_range_incl": {"newgroup": "ho"},
    "MPI_Group_range_excl": {"newgroup": "ho"},
    "MPI_Type_match_size": {"datatype": "ho"},
    # Scenario `status_out`: the matched message is only written; the status is `MPI_Mprobe`'s
    # entry in `STATUS_OUT`. `MPI_Mrecv` (message passed in and written back) stays hand-written.
    "MPI_Mprobe": {"message": "ho"},
    # MPI-IO (scenario `mpi_io`). `MPI_File` is a pointer in all three families, so `fp` passes
    # the caller's pointer through everywhere. `open` writes it, `close` updates it (to
    # `MPI_FILE_NULL`).
    "MPI_File_open": {"fh": "fp"},
    "MPI_File_close": {"fh": "fp"},
    "MPI_File_get_group": {"group": "ho"},
    "MPI_File_get_info": {"info_used": "ho"},
    "MPI_File_get_view": {"etype": "ho", "filetype": "ho"},
    "MPI_File_get_errhandler": {"errhandler": "ho"},
    # One-sided windows (scenario `rma_windows`). `MPI_Win` is a handle like the others, so `ho`
    # and `hio` convert it both ways. `MPI_Win_create` and `MPI_Win_allocate` only write their new
    # window (MPI-4.1 sections 12.2.1 and 12.2.2), `MPI_Win_free` sets it to `MPI_WIN_NULL`
    # (section 12.2.5), the three getters write a new group, info or errhandler handle (sections
    # 12.2.6, 12.2.7 and 9.3). The `baseptr` of `MPI_Win_allocate` is a plain `void *` (the address of
    # the pointer the library fills in), passed through as it is.
    "MPI_Win_create": {"win": "ho"},
    "MPI_Win_allocate": {"win": "ho"},
    "MPI_Win_free": {"win": "hio"},
    "MPI_Win_get_group": {"group": "ho"},
    "MPI_Win_get_info": {"info_used": "ho"},
    "MPI_Win_get_errhandler": {"errhandler": "ho"},
    # Shared-memory and dynamic windows (scenario `rma_windows_more`, steps G and H): each only
    # writes its new window (MPI-4.1 sections 12.2.3 and 12.2.4). The `baseptr` of
    # `MPI_Win_allocate_shared` is a plain `void *` out like the one of `MPI_Win_allocate`.
    "MPI_Win_allocate_shared": {"win": "ho"},
    "MPI_Win_create_dynamic": {"win": "ho"},
    # Request-based one-sided calls (step I, section 12.3.5): the request is the only out-handle,
    # written only when the call succeeded, like the other request producers below.
    "MPI_Rput": {"request": "ho"},
    "MPI_Rget": {"request": "ho"},
    "MPI_Raccumulate": {"request": "ho"},
    "MPI_Rget_accumulate": {"request": "ho"},
    # Request producers (scenarios `requests` and `nonblocking_collectives`). The request is the
    # only out-handle, written only when the call succeeded: on failure no request exists.
    # `MPI_Wait` and `MPI_Test` take the request in and out and are hand-written (`functions.rs`).
    "MPI_Isend": {"request": "ho"},
    "MPI_Irecv": {"request": "ho"},
    "MPI_Issend": {"request": "ho"},
    "MPI_Iallgather": {"request": "ho"},
    "MPI_Iallgatherv": {"request": "ho"},
    "MPI_Iallreduce": {"request": "ho"},
    "MPI_Ialltoall": {"request": "ho"},
    "MPI_Ialltoallv": {"request": "ho"},
    "MPI_Ibarrier": {"request": "ho"},
    "MPI_Ibcast": {"request": "ho"},
    "MPI_Iexscan": {"request": "ho"},
    "MPI_Igather": {"request": "ho"},
    "MPI_Igatherv": {"request": "ho"},
    "MPI_Ireduce": {"request": "ho"},
    "MPI_Ireduce_scatter": {"request": "ho"},
    "MPI_Ireduce_scatter_block": {"request": "ho"},
    "MPI_Iscan": {"request": "ho"},
    "MPI_Iscatter": {"request": "ho"},
    "MPI_Iscatterv": {"request": "ho"},
    "MPI_Ineighbor_allgather": {"request": "ho"},
    "MPI_Ineighbor_allgatherv": {"request": "ho"},
    "MPI_Ineighbor_alltoall": {"request": "ho"},
    "MPI_Ineighbor_alltoallv": {"request": "ho"},
    # `MPI_Comm_idup` also writes `newcomm`. The MPICH arm copies its `c_int` slot when the call
    # returns, which is right because MPICH's binding publishes `*newcomm` before returning; the
    # pointer families pass the caller's pointer through, so when they write does not matter. The
    # communicator is usable only after the request completed (scenario `nonblocking_collectives`).
    "MPI_Comm_idup": {"newcomm": "ho", "request": "ho"},
    # Scenario `request_lifecycle`. `MPI_Ibsend` and `MPI_Irsend` produce a request like
    # `MPI_Isend`. `MPI_Cancel` takes the request by pointer but leaves it alone (MPI-4.1 section
    # 3.8.4), so `hio` seeds the slot from the caller's handle and the copy-back writes back the same
    # value. `MPI_Request_free` and `MPI_Imrecv` are hand-written (`functions.rs`): their handles are
    # written back whatever the return code is, like `MPI_Wait` and `MPI_Mrecv`.
    "MPI_Ibsend": {"request": "ho"},
    "MPI_Irsend": {"request": "ho"},
    "MPI_Cancel": {"request": "hio"},
    # Scenario `mpi_io_nonblocking`: the eight nonblocking MPI-IO data-access calls. The file handle
    # is by value (kind `f`, so these are also `FILE_NAMES`) and the request is only written, when
    # the call succeeded. The two `_shared` forms (shared file pointer) are in the scenario
    # `mpi_io_shared`.
    "MPI_File_iread": {"request": "ho"},
    "MPI_File_iread_all": {"request": "ho"},
    "MPI_File_iread_at": {"request": "ho"},
    "MPI_File_iread_at_all": {"request": "ho"},
    "MPI_File_iwrite": {"request": "ho"},
    "MPI_File_iwrite_all": {"request": "ho"},
    "MPI_File_iwrite_at": {"request": "ho"},
    "MPI_File_iwrite_at_all": {"request": "ho"},
    "MPI_File_iread_shared": {"request": "ho"},
    "MPI_File_iwrite_shared": {"request": "ho"},
    # Scenario `persistent_requests`. The five `*_init` calls produce a request like `MPI_Isend`;
    # nothing is started yet. `MPI_Start` takes the request by pointer and starts it, and the
    # handle stays the same (MPI-4.1 section 3.9: the request becomes active, it is not replaced),
    # so like `MPI_Cancel` it is `hio`: the slot is seeded from the caller's handle and the
    # copy-back writes back the same value. `MPI_Startall` is hand-written (`functions.rs`) on the
    # request-array scratch of `MPI_Waitall`.
    "MPI_Send_init": {"request": "ho"},
    "MPI_Bsend_init": {"request": "ho"},
    "MPI_Ssend_init": {"request": "ho"},
    "MPI_Rsend_init": {"request": "ho"},
    "MPI_Recv_init": {"request": "ho"},
    "MPI_Start": {"request": "hio"},
    # Scenario `intercomm` (MPI-4.1 sections 7.6.1, 7.6.2 and 11.10.4). The three constructors only
    # write their new handle. `MPI_Comm_disconnect` takes the communicator in and out (the standard
    # sets the handle to `MPI_COMM_NULL`, like `MPI_Comm_free`), so `hio` seeds the slot from the
    # caller's handle and the copy-back writes `MPI_COMM_NULL` back, only when the call returned 0.
    "MPI_Intercomm_create": {"newintercomm": "ho"},
    "MPI_Intercomm_merge": {"newintracomm": "ho"},
    "MPI_Comm_remote_group": {"group": "ho"},
    "MPI_Comm_disconnect": {"comm": "hio"},
    # Scenario `dynamic_processes` (MPI-4.1 sections 11.8.2, 11.9 and 11.10.5). Each call only writes
    # the new inter-communicator (`MPI_Comm_join` may write `MPI_COMM_NULL` when it cannot make one,
    # section 11.10.5, which the copy-back passes on like any other value). `MPI_Comm_spawn_multiple`
    # is hand-written (`functions.rs`): its `array_of_info` is an array of handles.
    "MPI_Comm_spawn": {"intercomm": "ho"},
    "MPI_Comm_accept": {"newcomm": "ho"},
    "MPI_Comm_connect": {"newcomm": "ho"},
    "MPI_Comm_join": {"intercomm": "ho"},
    # Scenario `derived_datatypes` (MPI-4.1 sections 5.1.2, 5.1.9 and 5.1.10). Each constructor only
    # writes its new handle and never reads the old one. `MPI_Type_commit` takes the handle in and
    # out and leaves it unchanged (section 5.1.9), so `hio` seeds the slot from the caller's handle
    # and the copy-back writes the same value. `MPI_Type_free` takes it in and out too: the standard
    # sets it to `MPI_DATATYPE_NULL` (section 5.1.9), so the copy-back writes that value back, only
    # when the call returned 0.
    "MPI_Type_contiguous": {"newtype": "ho"},
    "MPI_Type_vector": {"newtype": "ho"},
    "MPI_Type_indexed": {"newtype": "ho"},
    "MPI_Type_create_indexed_block": {"newtype": "ho"},
    "MPI_Type_dup": {"newtype": "ho"},
    # The byte-displacement constructors and `MPI_Type_create_resized` (MPI-4.1 sections 5.1.2 and
    # 5.1.7) only write their new handle too. Their `MPI_Aint` arguments put them in the `width`
    # bucket, which the allowlist opens like any other `handle-out` name.
    "MPI_Type_create_hvector": {"newtype": "ho"},
    "MPI_Type_create_hindexed": {"newtype": "ho"},
    "MPI_Type_create_hindexed_block": {"newtype": "ho"},
    "MPI_Type_create_resized": {"newtype": "ho"},
    # `MPI_Type_create_subarray` and `MPI_Type_create_darray` (MPI-4.1 sections 5.1.3 and 5.1.4) read
    # their integer arrays and write only the new handle.
    "MPI_Type_create_subarray": {"newtype": "ho"},
    "MPI_Type_create_darray": {"newtype": "ho"},
    "MPI_Type_commit": {"datatype": "hio"},
    "MPI_Type_free": {"datatype": "hio"},
}

# The `status-out` names the generator opens, each with the scenario of `tests/native_collectives.rs`
# that exercises it. A `*mut MPI_Status` argument becomes the `s` kind only for these names, which
# the `thunk!` macro reads back (`read_status`) after the call. Every other `status-out` name stays
# a stub. A name is added together with its test.
STATUS_OUT = {
    "MPI_Probe": "status_out",
    "MPI_Sendrecv": "status_out",
    "MPI_Sendrecv_replace": "status_out",
    "MPI_Recv": "status_out",
    "MPI_Mprobe": "status_out",
    # The blocking MPI-IO data access; the file handle is by value (kind `f`), so these names are
    # also in `FILE_NAMES`.
    "MPI_File_read": "mpi_io", "MPI_File_read_all": "mpi_io",
    "MPI_File_read_at": "mpi_io", "MPI_File_read_at_all": "mpi_io",
    "MPI_File_write": "mpi_io", "MPI_File_write_all": "mpi_io",
    "MPI_File_write_at": "mpi_io", "MPI_File_write_at_all": "mpi_io",
    # The `_end` of the four split collectives that are not ordered (scenario `mpi_io_split`).
    "MPI_File_read_all_end": "mpi_io_split", "MPI_File_read_at_all_end": "mpi_io_split",
    "MPI_File_write_all_end": "mpi_io_split", "MPI_File_write_at_all_end": "mpi_io_split",
    # The shared-pointer and ordered data access, blocking and the `_end` of the ordered split
    # collectives (scenario `mpi_io_shared`).
    "MPI_File_read_shared": "mpi_io_shared", "MPI_File_write_shared": "mpi_io_shared",
    "MPI_File_read_ordered": "mpi_io_shared", "MPI_File_write_ordered": "mpi_io_shared",
    "MPI_File_read_ordered_end": "mpi_io_shared", "MPI_File_write_ordered_end": "mpi_io_shared",
}

# The setters that write the library's status bytes and define no source or tag: `MPI_Status_set_*`.
# A `*mut MPI_Status` argument becomes the `sr` kind only for these names. `sr` hands the library the
# caller's status and reads nothing back: under `s` the read-back would copy `raw`'s bytes over the
# caller's neutral `MPI_SOURCE`/`MPI_TAG`/`MPI_ERROR`, which a setter never defines. Each name is
# listed with the scenario that tests it; a name is added together with its test.
STATUS_RAW = {
    "MPI_Status_set_elements": "status_set",
    "MPI_Status_set_elements_x": "status_set",
    "MPI_Status_set_cancelled": "status_set",
}

# The MPI-IO names whose only file argument is an `MPI_File` by value (kind `f`), or that have no
# file handle at all (`MPI_File_delete`), and that the generator opens. Together with the
# `MPI_File_*` keys of `OUT_HANDLE_KINDS` they are `FILE_NAMES`. Every other name with an
# `MPI_File` argument stays a stub, with its reason from `file_reason`, however mechanical its
# signature is: a name is added here together with a test (scenario `mpi_io`).
CARRIED_FILE = {
    "MPI_File_delete", "MPI_File_set_size", "MPI_File_get_size", "MPI_File_preallocate",
    "MPI_File_get_amode", "MPI_File_seek", "MPI_File_get_position", "MPI_File_get_byte_offset",
    "MPI_File_set_view", "MPI_File_get_type_extent", "MPI_File_set_atomicity",
    "MPI_File_get_atomicity", "MPI_File_sync", "MPI_File_set_info", "MPI_File_set_errhandler",
    # The `_begin` of the four split collectives that are not ordered (scenario `mpi_io_split`).
    "MPI_File_read_all_begin", "MPI_File_read_at_all_begin",
    "MPI_File_write_all_begin", "MPI_File_write_at_all_begin",
    # The shared file pointer: `seek_shared` and `get_position_shared`, and the `_begin` of the two
    # ordered split collectives (scenario `mpi_io_shared`).
    "MPI_File_seek_shared", "MPI_File_get_position_shared",
    "MPI_File_read_ordered_begin", "MPI_File_write_ordered_begin",
}
FILE_NAMES = (CARRIED_FILE | {n for n in OUT_HANDLE_KINDS if n.startswith("MPI_File_")}
              | {n for n in STATUS_OUT if n.startswith("MPI_File_")})


def file_reason(name):
    """Why a name with an `MPI_File` argument is not carried."""
    if name == "MPI_File_call_errhandler":
        return "MPI-IO, later: callbacks (testable only with a user handler)"
    if re.search(r"_(c2f|f2c)$", name):
        return "MPI-IO, later: MPI_Fint handle conversion is per-family logic"
    return "MPI-IO: not carried yet (no test)"

# Sentinel-carrying pointer arguments, by parameter name.
SENTINEL_NAMES = {
    "sendbuf": "MPI_IN_PLACE", "recvbuf": "MPI_IN_PLACE", "buf": "MPI_BOTTOM",
    "buffer": "MPI_BOTTOM", "origin_addr": "MPI_BOTTOM", "result_addr": "MPI_BOTTOM",
    "compare_addr": "MPI_BOTTOM", "inbuf": "MPI_BOTTOM", "outbuf": "MPI_BOTTOM",
    "array_of_errcodes": "MPI_ERRCODES_IGNORE",
    "array_of_argv": "MPI_ARGV_NULL", "argv": "MPI_ARGV_NULL",
    "sourceweights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    # Misspelled in the mpi-rt-sys signature source of MPI_Dist_graph_neighbors.
    "wourceweights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "destweights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "weights": "MPI_UNWEIGHTED/MPI_WEIGHTS_EMPTY",
    "array_of_statuses": "MPI_STATUSES_IGNORE",
}


# Pointer-sentinel accessors that stay stubs: carried only with a test that reaches them.
SENTINEL_STUB_REASONS = {
    "RSMPI_F_STATUS_IGNORE": "Fortran status sentinel (`MPI_Fint *`); stays a stub until the Fortran-interop functions are carried",
    "RSMPI_F_STATUSES_IGNORE": "Fortran status sentinel (`MPI_Fint *`); stays a stub until the Fortran-interop functions are carried",
}


def split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split_sig(args):
    return [tuple(x.strip() for x in a.split(":", 1)) for a in split_args(re.sub(r"\s+", " ", args))]


def items(text):
    out = {}
    for m in re.finditer(r'^pub (unsafe fn|fn) (\w+)\((.*?)\)(\s*->\s*[^{]+?)?\s*\{', text, re.S | re.M):
        kind, name, args, ret = m.groups()
        out[name] = (kind, re.sub(r"\s+", " ", args).strip(), (ret or "").strip())
    return out


def table_accessors(src_dir):
    """Every `(A, A_fn)` of the `[A, A_fn -> T]` rows of `const_table!` in `<src_dir>/consts.rs`.

    The table is the text from the line `const_table! {` to the next line that is exactly `}`.
    Exits when no row is found, or when the number of `cite:` entries differs from the number of
    `[A, A_fn -> T]` plus `[explicit]` row headers (a row this parser cannot read is never skipped).
    """
    lines = (pathlib.Path(src_dir) / "consts.rs").read_text().split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("const_table! {"))
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == "}")
    except StopIteration:
        sys.exit("classify_stubs.py: no `const_table! { ... }` block (closing `}` in column 0) in consts.rs")
    table = "\n".join(lines[start + 1 : end])
    rows = re.findall(r"^    \w+ ?: [^\n\[]+ \[\s*(\w+),\s*(\w+)\s*->\s*[\w:]+\s*\] \{$", table, re.M)
    explicit = re.findall(r"^    \w+ ?: [^\n\[]+ \[explicit\] \{$", table, re.M)
    cites = re.findall(r"^\s+cite:", table, re.M)
    if not rows:
        sys.exit("classify_stubs.py: no `[A, A_fn -> T]` row found in the `const_table!` of consts.rs")
    if len(cites) != len(rows) + len(explicit):
        sys.exit(f"classify_stubs.py: the `const_table!` of consts.rs has {len(cites)} `cite:` entries "
                 f"but {len(rows)} `[A, A_fn -> T]` and {len(explicit)} `[explicit]` rows: "
                 "a row has a form this parser cannot read")
    return rows


def load_surface(old):
    """Every `ffi` name outside the hand-written carried set: {name: (kind, args, ret)}."""
    old_items = {}
    for f in ("functions.rs", "constants.rs"):
        old_items.update(items((pathlib.Path(old) / f).read_text()))
    carried = set()
    fn_src = (here / "functions.rs").read_text()
    carried |= set(re.findall(r"thunk!\((\w+)", fn_src))
    carried |= set(re.findall(r"pub unsafe fn (\w+)", fn_src))
    for a, b in table_accessors(here):
        carried |= {a, b}
    c_src = (here / "constants.rs").read_text()
    for a, b in re.findall(r"constant!\(\s*(\w+),\s*(\w+),", c_src):  # the aliases
        carried |= {a, b}
    carried |= set(re.findall(r"pub (?:unsafe )?fn (\w+)", c_src))
    return {n: v for n, v in old_items.items() if n not in carried}


def analyze(name, kind, argstr, ret):
    args = split_sig(argstr.rstrip(","))
    ret = ret.replace("->", "").strip()
    flags = []
    for n, t in args:
        if t.startswith("*") and n in SENTINEL_NAMES:
            # Neighborhood collectives do not support MPI_IN_PLACE.
            if SENTINEL_NAMES[n] == "MPI_IN_PLACE" and re.match(r"MPI_I?[Nn]eighbor_", name):
                continue
            flags.append(f"{n}: {SENTINEL_NAMES[n]}")
    if name.startswith("RSMPI_"):
        if name in REFUSE:
            return "refuse-candidate", REFUSE[name], flags, {}
        if re.match(r"RSMPI_(DUP_FN|NULL_COPY_FN|NULL_DELETE_FN)(_fn)?$", name):
            return "constant", "RSMPI_* accessor, not a libmpi call (deprecated MPI-1 attribute callback, still defined by MPICH and Open MPI)", flags, {}
        base = re.sub(r"_fn$", "", name)
        if base in SENTINEL_STUB_REASONS:
            return "constant", "RSMPI_* accessor, not a libmpi call: " + SENTINEL_STUB_REASONS[base], flags, {}
        return "constant", "RSMPI_* accessor, not a libmpi call", flags, {}
    if name in REFUSE:
        return "refuse-candidate", REFUSE[name], flags, {}
    if name.startswith("MPIX_") and name not in MPIX_QUERY:
        return "other", "MPIX extension, not exported by every library; opens with an entry in `MPIX_QUERY` and a test", flags, {}
    if (any(re.search(r"\bMPI_File\b", t) for _, t in args) or name == "MPI_File_delete") and name not in FILE_NAMES:
        return "other", file_reason(name), flags, {}
    reasons = {}

    def note(b, r):
        reasons.setdefault(b, []).append(r)

    ret_ok = ret in ("c_int", "c_double", "", "MPI_Aint")
    if not ret_ok:
        note("other", f"return type `{ret}`")
    for n, t in args:
        if "fn(" in t or t.startswith("MPI_") and t.endswith("_function") or "_function>" in t:
            note("callback", f"`{n}` is a function pointer")
        elif re.fullmatch(r"\*(mut|const) MPI_Status", t):
            if re.search(r"statuses|array_of_status|^statuses$", n) or n.startswith("array_of"):
                note("handle-array", f"`{n}` is a status array")
            elif t.startswith("*mut") and "array" not in n and "statuses" not in n:
                note("status-out", f"`{n}` is `*mut MPI_Status` (needs read_status)")
            elif t.startswith("*const"):
                pass  # cs
        elif re.fullmatch(r"\*(mut|const) (MPI_\w+)", t) and t.split()[-1] in HANDLES:
            h = t.split()[-1]
            plural = re.search(r"array|requests|datatypes|comms|types|groups|ops|infos|files|wins", n)
            if t.startswith("*const") or plural or n.startswith("array_of"):
                note("handle-array", f"`{n}: {t}` is a handle array/in-pointer")
            else:
                note("handle-out", f"`{n}: {t}` single-handle pointer")
        elif re.search(r"\*(mut|const) \*(mut|const) MPI_\w+", t):
            note("handle-array", f"`{n}: {t}`")
        elif any(w in re.findall(r"\w+", t) for w in WIDTH):
            w = [w for w in WIDTH if w in re.findall(r"\w+", t)][0]
            note("width", f"`{n}: {t}`")
        elif t in HANDLES:
            pass  # h
        elif t.startswith("MPI_"):
            note("other", f"`{n}: {t}` unknown neutral type")
        elif re.fullmatch(r"\*(mut|const) (c_void|c_int|c_char|c_double|\*mut \*mut c_char|\*mut c_char)|c_int|c_double|c_long|c_uint|c_longlong", t) or t.startswith("*"):
            pass  # v
        else:
            note("other", f"`{n}: {t}`")
    for b in ("callback", "handle-array", "width", "status-out", "other", "handle-out"):
        if b in reasons:
            r = "; ".join(reasons[b])
            if b == "width":
                r += " (Aint/Count/Offset are signed 64-bit in the default LP64 MPICH/Open MPI builds and the MPI 5.0 standard ABI: passed through)"
            return b, r, flags, reasons
    return "mechanical", "handles, scalars, plain pointers", flags, reasons


def classify(*sig):
    return analyze(*sig)[:3]


def mechanical_thunk(name, argstr, ret):
    """The `thunk!` line for a mechanical function, or None if a type is out of scope."""
    ret = ret.replace("->", "").strip()
    parts = []
    out_kinds = OUT_HANDLE_KINDS.get(name, {})
    for n, t in split_sig(argstr.rstrip(",")):
        if n in out_kinds and re.fullmatch(r"\*mut MPI_\w+", t) and t.split()[-1] in HANDLES:
            parts.append(f"{out_kinds[n]} {n}")
        elif t == "MPI_File":
            parts.append(f"f {n}")
        elif t in HANDLES:
            parts.append(f"h {n}")
        elif t == "*const MPI_Status":
            parts.append(f"cs {n}")
        elif t == "*mut MPI_Status" and name in STATUS_OUT:
            parts.append(f"s {n}")
        elif t == "*mut MPI_Status" and name in STATUS_RAW:
            parts.append(f"sr {n}")
        elif t == "*mut [c_int; 3]":
            # `int ranges[][3]` of the Group_range_* calls: a pointer to `int` triples in every
            # family, passed through like a plain pointer.
            parts.append(f"v {n}: {t}")
        elif re.fullmatch(r"(\*(mut|const) )*(c_void|c_int|c_char|c_double|MPI_Aint|MPI_Count|MPI_Offset)|c_int|c_double|MPI_Aint|MPI_Count|MPI_Offset", t):
            parts.append(f"v {n}: {t}")
        else:
            return None
    if ret not in ("c_int", "c_double", "MPI_Aint"):
        return None
    return f"thunk!({name}({', '.join(parts)}) -> {ret});"


def is_generated(name, kind, args, ret, flags=None):
    """Emitted as a `thunk!`: mechanical, or only Aint/Count/Offset wide (never MPI_Fint).
    Sentinel-capable pointer arguments do not block generation (see the generated header)."""
    bucket, _, _, reasons = analyze(name, kind, args, ret)
    if kind != "unsafe fn" or mechanical_thunk(name, args, ret) is None:
        return False
    if bucket == "mechanical":
        return True
    if name in OUT_HANDLE_KINDS and "handle-out" in reasons and set(reasons) <= {"handle-out", "width"}:
        # (`width` too: `MPI_File_get_view` also has an `MPI_Offset *`; never `MPI_Fint`.)
        if any("MPI_Fint" in r for r in reasons.get("width", [])):
            return False
        # Every single-handle pointer must have an explicit kind, or the table is incomplete.
        n_out = sum(1 for n, t in split_sig(args.rstrip(","))
                    if re.fullmatch(r"\*mut MPI_\w+", t) and t.split()[-1] in HANDLES)
        return n_out == len(OUT_HANDLE_KINDS[name]) and all(
            n in OUT_HANDLE_KINDS[name] for n, t in split_sig(args.rstrip(","))
            if re.fullmatch(r"\*mut MPI_\w+", t) and t.split()[-1] in HANDLES)
    if (name in STATUS_OUT or name in STATUS_RAW) and "status-out" in reasons and set(reasons) <= {"status-out", "width"}:
        return not any("MPI_Fint" in r for r in reasons.get("width", []))
    if (name in STATUS_OUT and name in OUT_HANDLE_KINDS
            and {"status-out", "handle-out"} <= set(reasons) <= {"status-out", "handle-out", "width"}):
        # A status and single-handle out-pointers (`MPI_Mprobe`): both tables must list the name,
        # and every single-handle pointer needs its kind, as in the out-handle branch above.
        if any("MPI_Fint" in r for r in reasons.get("width", [])):
            return False
        out_names = [n for n, t in split_sig(args.rstrip(","))
                     if re.fullmatch(r"\*mut MPI_\w+", t) and t.split()[-1] in HANDLES]
        return sorted(out_names) == sorted(OUT_HANDLE_KINDS[name])
    if bucket == "width" and set(reasons) == {"width"}:
        return not any("MPI_Fint" in r for r in reasons["width"]) and not re.search(r"_(c2f|f2c)$", name)
    return False


def render_coverage(surface):
    """The text of gen/coverage.md for `surface` (the output of `load_surface`)."""
    rows = []
    for name, (kind, args, ret) in surface.items():
        b, r, f = classify(name, kind, args, ret)
        # MPI_Fint conversions are not value-identical across families.
        if re.search(r"_(c2f|f2c)$", name) and b != "constant":
            b, r = "width", "MPI_Fint conversion: MPICH Fint==handle int, Open MPI/ABI use a table index; per-family logic"
        gen = "generated" if is_generated(name, kind, args, ret) else "stub"
        if gen == "generated" and name in OUT_HANDLE_KINDS:
            r += "; allowlisted: " + ", ".join(f"`{n}` is `{k}`" for n, k in OUT_HANDLE_KINDS[name].items())
            if name in STATUS_OUT:
                r += f", scenario `{STATUS_OUT[name]}`"
        elif gen == "generated" and name in MPIX_QUERY:
            r += f"; allowlisted: MPIX extension, a missing symbol raises `NotExported`, scenario `{MPIX_QUERY[name]}`"
        elif gen == "generated" and name in STATUS_OUT:
            r += f"; allowlisted: scenario `{STATUS_OUT[name]}`"
        elif gen == "generated" and name in STATUS_RAW:
            r += f"; allowlisted: `status` is `sr` (no read-back), scenario `{STATUS_RAW[name]}`"
        elif b == "status-out":
            r += "; not in the status-out allowlist (opens with an entry in `STATUS_OUT` or `STATUS_RAW` and a test)"
        elif b == "handle-out":
            r += "; not in the out-handle allowlist (opens with an entry in `OUT_HANDLE_KINDS` and a test)"
        rows.append((name, b, r, "; ".join(f), gen))

    counts = {}
    for _, b, _, _, _ in rows:
        counts[b] = counts.get(b, 0) + 1
    order = ["mechanical", "handle-out", "status-out", "handle-array", "width", "callback",
             "constant", "refuse-candidate", "other"]
    ngen = sum(1 for r in rows if r[4] == "generated")
    out = []
    out.append("# Stub coverage classification\n")
    out.append("Generated by `gen/gen_stubs.py` (`gen/classify_stubs.py`) from the `mpi-rt-sys` surface; do not edit.\n")
    out.append("The sentinel column is a name-based heuristic (parameter names such as `sendbuf`, `buf`, `weights`), not a per-signature audit.\n")
    out.append(f"Total names outside the hand-written carried set: {len(rows)}"
               f" ({ngen} emitted as `thunk!` in `src/generated_thunks.rs`, the rest panic stubs)\n")
    out.append("| Bucket | Count |\n|---|---|")
    for b in order:
        out.append(f"| {b} | {counts.get(b, 0)} |")
    out.append("\n| Name | Bucket | Reason | Sentinel-capable pointer args (name-based heuristic) | Emitted as |\n|---|---|---|---|---|")
    for name, b, r, f, g in sorted(rows, key=lambda x: (order.index(x[1]), x[0])):
        out.append(f"| {name} | {b} | {r.replace('|', '/')} | {f} | {g} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    sys.stdout.write(render_coverage(load_surface(sys.argv[1])))
