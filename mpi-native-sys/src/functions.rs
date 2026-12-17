//! The carried MPI function set, with per-family thunks (D5).
//!
//! Above this layer every handle is a `usize`. Here each function exists twice, as separate
//! function-pointer types: `c_int` handles for the MPICH ABI, `*mut c_void` handles for the
//! Open MPI ABI and the standard ABI. The two pointer families share one thunk because they
//! differ only in their constant tables and status layout.
//!
//! The carried set is `docs/design/mpi-native-abi.md` §3's "may" list plus what rsmpi-rt's
//! communicator construction calls. Among the collectives that is `MPI_Allreduce` (with the
//! `MPI_MIN`, `MPI_MAX` and `MPI_SUM` op handles only), `MPI_Bcast`, `MPI_Allgather`,
//! `MPI_Alltoallv` and `MPI_Iprobe`. Every other `ffi` name is a panic stub in
//! [`crate::stubs`].

use std::{
    ffi::{c_void, CString},
    mem::MaybeUninit,
    os::raw::{c_char, c_double, c_int},
    sync::OnceLock,
};

use crate::{
    detect::Family,
    held::{release_completed, HeldTypes, HELD},
    loader::{loaded_for, Loaded},
    types::*,
};

#[inline]
pub(crate) fn to_int(h: usize) -> c_int {
    // An MPICH-ABI handle is 32 bits. A non-zero upper half is an internal error, never
    // a silent truncation.
    if h > u32::MAX as usize {
        panic!("internal error: handle {h:#x} does not fit a 32-bit MPICH-ABI handle");
    }
    h as u32 as c_int
}
#[inline]
fn to_ptr(h: usize) -> *mut c_void {
    h as *mut c_void
}
#[inline]
fn from_int(c: c_int) -> usize {
    c as u32 as usize
}
#[inline]
fn from_ptr(p: *mut c_void) -> usize {
    p as usize
}

/// The address of `name` in `lib`. A miss raises `UnsupportedMpiCall` with reason
/// `NotExported` (counted by `stub_hits`). Called inside `OnceLock::get_or_init`, so a miss
/// leaves the cell empty and the next call looks up again (one `dlsym` per call on that path).
fn resolve(lib: &Loaded, name: &'static str) -> usize {
    exported(lib, name).unwrap_or_else(|| crate::not_exported(name))
}

/// The one lookup of a carried function: its address, or `None` when the loaded library does
/// not export it (a name that cannot be a C string is not exported either).
pub(crate) fn exported(lib: &Loaded, name: &str) -> Option<usize> {
    let c = CString::new(name).ok()?;
    lib.sym(&c).map(|p| p as usize)
}

/// `MPI_Status *` as the family's C library expects it: a null neutral pointer is
/// `MPI_STATUS_IGNORE`, whose value differs per family.
#[inline]
fn status_arg(lib: &Loaded, status: *mut MPI_Status) -> *mut c_void {
    if status.is_null() {
        lib.consts.status_ignore as *mut c_void
    } else {
        // SAFETY: the caller passed a valid status.
        unsafe { (*status).raw_ptr() }
    }
}

/// After a call that wrote `raw`, copy source/tag/error out at the family's offsets.
///
/// The fields are copied only when `rc == 0`: a failed call may not have written the status.
/// After a single-completion call the `MPI_ERROR` field is undefined (MPI-4.1 section 3.7.3:
/// "the value of the MPI_ERROR field in the MPI_Status argument is undefined (see 3.2.5)"), so
/// the value copied into it means nothing there and nothing may rely on it.
#[inline]
unsafe fn read_status(lib: &Loaded, status: *mut MPI_Status, rc: c_int) {
    // A failed call may not have written the status: never read it then.
    if status.is_null() || rc != 0 {
        return;
    }
    let (s, t, e) = lib.consts.status_offsets;
    let st = &mut *status;
    st.MPI_SOURCE = st.read_i32(s);
    st.MPI_TAG = st.read_i32(t);
    st.MPI_ERROR = st.read_i32(e);
}

macro_rules! neutral_ty {
    (h) => { usize };
    (f) => { usize };
    (fp) => { *mut usize };
    (ho) => { *mut usize };
    (hio) => { *mut usize };
    (cs) => { *const MPI_Status };
    (s) => { *mut MPI_Status };
    (sr) => { *mut MPI_Status };
    (v $t:ty) => { $t };
}
macro_rules! int_ty {
    (h) => { c_int };
    // `MPI_File` is a pointer in every family, MPICH included (ROMIO's `ADIOI_FileD *`), so
    // the MPICH arm does not narrow it to a `c_int` like the other handles.
    (f) => { *mut c_void };
    (fp) => { *mut *mut c_void };
    (ho) => { *mut c_int };
    (hio) => { *mut c_int };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
    (sr) => { *mut c_void };
    (v $t:ty) => { $t };
}
macro_rules! ptr_ty {
    (h) => { *mut c_void };
    (f) => { *mut c_void };
    (fp) => { *mut *mut c_void };
    // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at the
    // same 8 bytes, so the caller's pointer goes to the library as it is.
    (ho) => { *mut *mut c_void };
    (hio) => { *mut *mut c_void };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
    (sr) => { *mut c_void };
    (v $t:ty) => { $t };
}
/// The MPICH-ABI prologue of one argument. A handle out-pointer (`ho`, `hio`) becomes a pair
/// (the caller's pointer, a `c_int` slot for the library); `ho` starts at zero and never reads
/// the caller's memory, `hio` starts from the handle the caller passed in. Other kinds are
/// unchanged.
macro_rules! int_pre {
    ($a:ident, ho) => {
        ($a, 0 as c_int)
    };
    ($a:ident, hio) => {
        ($a, to_int(*$a))
    };
    ($a:ident, $k:ident) => {
        $a
    };
}
/// The MPICH-ABI epilogue of one argument: the slot is copied to the caller only when the
/// call succeeded (`rc == 0`), because a failed call may not have written it (#14). A status
/// (`s`) is read back out of `raw` by [`read_status`], which needs the loaded library.
macro_rules! int_post {
    ($lib:ident, $a:ident, s, $rc:ident) => {
        read_status($lib, $a, $rc)
    };
    ($lib:ident, $a:ident, ho, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($lib:ident, $a:ident, hio, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($lib:ident, $a:ident, $k:ident, $rc:ident) => {};
}
/// The epilogue of one argument in the pointer families, which pass every argument through:
/// only a status (`s`) is read back, every other kind needs nothing.
macro_rules! ptr_post {
    ($lib:ident, $a:ident, s, $rc:ident) => {
        read_status($lib, $a, $rc)
    };
    ($lib:ident, $a:ident, $k:ident, $rc:ident) => {};
}
macro_rules! int_conv {
    ($lib:ident, $a:ident, h) => {
        to_int($a)
    };
    ($lib:ident, $a:ident, f) => {
        to_ptr($a)
    };
    // The caller's `*mut usize` and the library's `*mut *mut c_void` point at the same 8 bytes,
    // and the library writes (`MPI_File_open`) or updates (`MPI_File_close`) the handle itself.
    ($lib:ident, $a:ident, fp) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, ho) => {
        &mut $a.1
    };
    ($lib:ident, $a:ident, hio) => {
        &mut $a.1
    };
    ($lib:ident, $a:ident, cs) => {
        (*$a).raw_const_ptr()
    };
    ($lib:ident, $a:ident, s) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, sr) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, v) => {
        $a
    };
}
macro_rules! ptr_conv {
    ($lib:ident, $a:ident, h) => {
        to_ptr($a)
    };
    ($lib:ident, $a:ident, f) => {
        to_ptr($a)
    };
    ($lib:ident, $a:ident, fp) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, ho) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, hio) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, cs) => {
        (*$a).raw_const_ptr()
    };
    ($lib:ident, $a:ident, s) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, sr) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, v) => {
        $a
    };
}

/// A thunk whose arguments are handles (`h`), statuses (`s`, `sr`, `cs`), plain values
/// (`v name: ty`) or single-handle out-pointers: `ho` (only written, e.g. `MPI_Comm_group`'s
/// `MPI_Group *`) and `hio` (passed in and written back, e.g. `MPI_Group_free`).
///
/// `sr` is a status the library only modifies in place, with **no** read-back: it passes the
/// caller's status to the library (`raw_ptr()`) and the epilogue does nothing. The three
/// `MPI_Status_set_*` calls use it. They change the library's hidden bytes (element count,
/// cancelled flag) and define no source, tag or error; under `s`, [`read_status`] would copy
/// `raw`'s bytes over the caller's neutral `MPI_SOURCE`, `MPI_TAG` and `MPI_ERROR`. That is
/// harmless for a status that a call produced, and wrong for one the caller filled in. A null
/// pointer is translated like under `s` (to the family's `MPI_STATUS_IGNORE`); the standard
/// does not allow that value for these calls, so the library's own behaviour applies.
///
/// `MPI_File` is a pointer in all three families, so it has its own kinds: `f` (by value) and
/// `fp` (`MPI_File *`, written by `MPI_File_open` and updated by `MPI_File_close`). Both pass
/// the value or the caller's pointer through in every family. Unlike `ho`/`hio` they need no
/// `c_int` slot in the MPICH arm, which is why the MPICH arm must not use `h` for a file.
///
/// In the MPICH arm an out-pointer goes through a `c_int` slot that is copied to the caller
/// only when the call returns 0, so a failed call never changes the caller's handle and a pure
/// out is never read. The pointer families pass the caller's pointer through.
macro_rules! thunk {
    ($name:ident ( $( $k:ident $arg:ident $(: $ty:ty)? ),* ) -> $ret:ty) => {
        pub unsafe fn $name($( $arg: neutral_ty!($k $($ty)?) ),*) -> $ret {
            let lib = loaded_for(stringify!($name));
            let csym = &stringify!($name)[..];
            match lib.family {
                Family::Mpich => {
                    type F = unsafe extern "C" fn($( int_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    $( #[allow(unused_mut)] let mut $arg = int_pre!($arg, $k); )*
                    let rc = f($( int_conv!(lib, $arg, $k) ),*);
                    $( int_post!(lib, $arg, $k, rc); )*
                    rc
                }
                Family::OpenMpi | Family::StandardAbi => {
                    type F = unsafe extern "C" fn($( ptr_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    let rc = f($( ptr_conv!(lib, $arg, $k) ),*);
                    $( ptr_post!(lib, $arg, $k, rc); )*
                    rc
                }
            }
        }
    };
}

/// The real `MPI_Abort`, reachable only through [`MPI_Abort`] below.
mod real_abort {
    use super::*;
    thunk!(MPI_Abort(h comm, v errorcode: c_int) -> c_int);
}

/// `MPI_Abort`, refused **on purpose** while a host owns MPI.
///
/// `MPI_Abort` terminates every process of the job, so a Rust library inside a host (MPI.jl,
/// mpi4py) must not call it on the host's behalf. When the MPI library was already loaded in
/// the process at its first lookup, this panics with [`crate::UnsupportedMpiCall`]
/// (reason [`crate::UnsupportedReason::Refused`]) and is counted by [`crate::stub_hits`]. When
/// [`crate::loader::standalone`] loaded the library itself there is no host to protect and this
/// is the real call.
pub unsafe fn MPI_Abort(comm: MPI_Comm, errorcode: c_int) -> c_int {
    if crate::refused(crate::loader::loaded_for("MPI_Abort"), "MPI_Abort") {
        crate::refuse("MPI_Abort")
    }
    real_abort::MPI_Abort(comm, errorcode)
}

thunk!(MPI_Init_thread(v argc: *mut c_int, v argv: *mut *mut *mut c_char, v required: c_int, v provided: *mut c_int) -> c_int);
thunk!(MPI_Initialized(v flag: *mut c_int) -> c_int);
thunk!(MPI_Finalize() -> c_int);
thunk!(MPI_Finalized(v flag: *mut c_int) -> c_int);
thunk!(MPI_Query_thread(v provided: *mut c_int) -> c_int);
thunk!(MPI_Is_thread_main(v flag: *mut c_int) -> c_int);
thunk!(MPI_Get_version(v version: *mut c_int, v subversion: *mut c_int) -> c_int);
thunk!(MPI_Get_library_version(v version: *mut c_char, v resultlen: *mut c_int) -> c_int);
thunk!(MPI_Comm_rank(h comm, v rank: *mut c_int) -> c_int);
thunk!(MPI_Comm_size(h comm, v size: *mut c_int) -> c_int);
thunk!(MPI_Comm_test_inter(h comm, v flag: *mut c_int) -> c_int);
thunk!(MPI_Comm_compare(h comm1, h comm2, v result: *mut c_int) -> c_int);
thunk!(MPI_Comm_get_attr(h comm, v comm_keyval: c_int, v attribute_val: *mut c_void, v flag: *mut c_int) -> c_int);
thunk!(MPI_Send(v buf: *const c_void, v count: c_int, h datatype, v dest: c_int, v tag: c_int, h comm) -> c_int);
thunk!(MPI_Get_count(cs status, h datatype, v count: *mut c_int) -> c_int);
thunk!(MPI_Error_string(v errorcode: c_int, v string: *mut c_char, v resultlen: *mut c_int) -> c_int);
thunk!(MPI_Barrier(h comm) -> c_int);
thunk!(MPI_Allreduce(v sendbuf: *const c_void, v recvbuf: *mut c_void, v count: c_int, h datatype, h op, h comm) -> c_int);
thunk!(MPI_Bcast(v buffer: *mut c_void, v count: c_int, h datatype, v root: c_int, h comm) -> c_int);
thunk!(MPI_Allgather(v sendbuf: *const c_void, v sendcount: c_int, h sendtype, v recvbuf: *mut c_void, v recvcount: c_int, h recvtype, h comm) -> c_int);
thunk!(MPI_Alltoallv(v sendbuf: *const c_void, v sendcounts: *const c_int, v sdispls: *const c_int, h sendtype, v recvbuf: *mut c_void, v recvcounts: *const c_int, v rdispls: *const c_int, h recvtype, h comm) -> c_int);
thunk!(MPI_Wtime() -> c_double);
thunk!(MPI_Wtick() -> c_double);

// The out-handle functions: `ho` is only written (`MPI_Comm_get_parent`, `MPI_Comm_dup`,
// `MPI_Comm_get_errhandler`), `hio` is passed in and written back (`MPI_Comm_free` leaves
// `MPI_COMM_NULL`, `MPI_Errhandler_free` leaves `MPI_ERRHANDLER_NULL`). In the MPICH arm the
// caller's handle is written only when the call returned 0 (#14).
thunk!(MPI_Comm_get_parent(ho parent) -> c_int);
thunk!(MPI_Comm_dup(h comm, ho newcomm) -> c_int);
thunk!(MPI_Comm_free(hio comm) -> c_int);
thunk!(MPI_Comm_get_errhandler(h comm, ho errhandler) -> c_int);
thunk!(MPI_Errhandler_free(hio errhandler) -> c_int);

/// `MPI_Iprobe(source, tag, comm, int *flag, MPI_Status *status)`.
///
/// The status is copied out of the family's layout **only when the call succeeded and found a
/// message** (`rc == 0 && *flag != 0`). When `*flag == 0` MPI leaves the status undefined, so
/// its source, tag and error fields are never read and the caller's `MPI_Status` keeps its
/// previous neutral fields.
pub unsafe fn MPI_Iprobe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Iprobe");
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Iprobe")));
            f(source, tag, to_int(comm), flag, status_arg(lib, status))
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F =
                unsafe extern "C" fn(c_int, c_int, *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Iprobe")));
            f(source, tag, to_ptr(comm), flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Improbe(source, tag, comm, int *flag, MPI_Message *message, MPI_Status *status)`.
///
/// Like [`MPI_Iprobe`], the status is copied out only when the call succeeded and matched a
/// message (`rc == 0 && *flag != 0`). The message handle is written to the caller under the same
/// condition: MPI sets `message` only when a message was matched, so with `*flag == 0` the
/// caller's `MPI_Message` stays as it was. The MPICH arm hands the library a `c_int` slot that
/// starts at 0 and is never read.
pub unsafe fn MPI_Improbe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    flag: *mut c_int,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Improbe");
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                c_int,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Improbe")));
            let mut slot: c_int = 0;
            let rc = f(
                source,
                tag,
                to_int(comm),
                flag,
                &mut slot,
                status_arg(lib, status),
            );
            if rc == 0 && *flag != 0 {
                *message = from_int(slot);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                *mut c_void,
                *mut c_int,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Improbe")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(
                source,
                tag,
                to_ptr(comm),
                flag,
                &mut slot,
                status_arg(lib, status),
            );
            if rc == 0 && *flag != 0 {
                *message = from_ptr(slot);
            }
            rc
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Mrecv(buf, count, datatype, MPI_Message *message, MPI_Status *status)`: the message
/// handle is in/out (the library sets it to `MPI_MESSAGE_NULL`).
///
/// **Hand-written on purpose, not an `hio` thunk.** The message is written back whatever `rc`
/// is, exactly as the request of [`MPI_Wait`]: the pointer families pass the caller's pointer
/// through, so the caller sees whatever the library wrote; the MPICH arm hands the library a
/// `c_int` slot seeded from the caller's own handle and copies it back unconditionally, which
/// gives MPICH the same behaviour and changes nothing if the library left the slot alone. An
/// `hio` thunk copies the slot back only when `rc == 0`, so on a failed receive (the matched
/// message is consumed, e.g. by a truncation error under `MPI_ERRORS_RETURN`) MPICH would keep
/// the caller's stale handle while the pointer families show the library's. What a library does
/// to the handle after a failed call is not defined by the standard, so no test asserts it: the
/// `rc != 0` branch is reasoned, not shown. The status is read back when the call succeeded
/// (`rc == 0`), like the generated `MPI_Recv`.
pub unsafe fn MPI_Mrecv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Mrecv");
    let rc = match lib.family {
        Family::Mpich => {
            type F =
                unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mrecv")));
            let mut slot: c_int = to_int(*message);
            let rc = f(
                buf,
                count,
                to_int(datatype),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mrecv")));
            let mut slot: *mut c_void = to_ptr(*message);
            let rc = f(
                buf,
                count,
                to_ptr(datatype),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_ptr(slot);
            rc
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Wait(MPI_Request *request, MPI_Status *status)`: the request is in/out (the library sets
/// it to `MPI_REQUEST_NULL` when a non-persistent request completes, MPI-4.1 section 3.7.3).
///
/// The status is read back when the call succeeded (`rc == 0`), like [`MPI_Recv`].
///
/// **The request is written back whatever `rc` is.** The pointer families pass the caller's
/// pointer through, so the caller sees whatever the library wrote, whatever `rc` is. The MPICH
/// arm hands the library a `c_int` slot that starts from the caller's handle and copies it back
/// unconditionally, which gives MPICH the same behaviour and changes nothing if the library left
/// the slot alone. This differs from `ho` and `hio` (copied only when `rc == 0`, #14): `ho`
/// starts at 0, so a failed call could publish a handle that was never written, while this slot
/// starts from the caller's own handle. What a library does to the request after a failed
/// completion is not defined by the standard, so no test asserts it: the `rc != 0` branch is
/// reasoned, not shown.
pub unsafe fn MPI_Wait(request: *mut MPI_Request, status: *mut MPI_Status) -> c_int {
    let lib = loaded_for("MPI_Wait");
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Wait")));
            let mut slot: c_int = to_int(*request);
            let before = slot;
            let rc = f(&mut slot, status_arg(lib, status));
            // A completed non-persistent request is nulled by the library: release the datatype
            // arrays held for it (`held.rs`), whatever `rc` is.
            if !HELD.is_empty() {
                let null = to_int(lib.consts.request_null);
                if before != null && slot == null {
                    HELD.release(before);
                }
            }
            *request = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Wait")));
            // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at
            // the same 8 bytes.
            f(request as *mut *mut c_void, status_arg(lib, status))
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Test(MPI_Request *request, int *flag, MPI_Status *status)`.
///
/// The request is written back whatever `rc` is, as in [`MPI_Wait`] (parity with the pointer
/// families; the `rc != 0` branch is reasoned, not shown). The status is read back only when the
/// call succeeded and the request completed (`rc == 0 && *flag != 0`): with `*flag == 0` MPI
/// leaves the status undefined, so the caller's `MPI_Status` keeps its previous neutral fields.
pub unsafe fn MPI_Test(
    request: *mut MPI_Request,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Test");
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Test")));
            let mut slot: c_int = to_int(*request);
            let before = slot;
            let rc = f(&mut slot, flag, status_arg(lib, status));
            // The rule ignores `flag`: no completion means no change of handle and no release.
            if !HELD.is_empty() {
                let null = to_int(lib.consts.request_null);
                if before != null && slot == null {
                    HELD.release(before);
                }
            }
            *request = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Test")));
            f(request as *mut *mut c_void, flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Request_free(MPI_Request *request)`: the request is in/out (the library sets it to
/// `MPI_REQUEST_NULL` "upon successful return", MPI-4.1 section 3.7.3). Freeing an active request
/// only marks it for freeing and does not cancel it: the operation completes by itself.
///
/// **The request is written back whatever `rc` is**, like [`MPI_Wait`] and [`MPI_Mrecv`], and not
/// only on success like the generated `hio` kind (`MPI_Group_free`). The MPICH arm hands the
/// library a `c_int` slot that starts from the caller's handle, so the copy-back changes nothing
/// if the library left the slot alone, and the pointer families pass the caller's pointer
/// through, so the caller sees whatever the library wrote. The same rule for every call that
/// takes a request in and out means one thing to remember. What a library leaves in the request
/// after a failed free is not defined by the standard, so no test asserts it: the `rc != 0` branch
/// is reasoned, not shown.
///
/// **Refused on a pending `MPI_Ialltoallw` or `MPI_Ineighbor_alltoallw` request (MPICH ABI only).**
/// MPI-4.1 section 6.12 (p. 251) makes the call erroneous: "It is erroneous to call
/// MPI_REQUEST_FREE or MPI_CANCEL for a request associated with a nonblocking collective
/// operation." After a free the operation may still run and read the datatype arrays the backend
/// narrowed for it, so the arrays are not freed here (the operation is still running) and not
/// leaked silently either: the call panics with `UnsupportedReason::PendingCollective` before the
/// library is called, the request is unchanged and must still be completed. Only the MPICH arm
/// refuses, because only it holds arrays; see `held.rs`.
pub unsafe fn MPI_Request_free(request: *mut MPI_Request) -> c_int {
    let lib = loaded_for("MPI_Request_free");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_free")));
            // A pending `MPI_Ialltoallw`/`MPI_Ineighbor_alltoallw` request whose datatype arrays
            // the backend holds is refused before the library sees the call (see `held.rs`).
            if !HELD.is_empty() && HELD.holds(to_int(*request)) {
                crate::refuse_pending_collective("MPI_Request_free");
            }
            let mut slot: c_int = to_int(*request);
            let rc = f(&mut slot);
            *request = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_free")));
            // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at
            // the same 8 bytes.
            f(request as *mut *mut c_void)
        }
    }
}

/// `MPI_Imrecv(buf, count, datatype, MPI_Message *message, MPI_Request *request)`: the message
/// handle is in/out (the library sets it to `MPI_MESSAGE_NULL` once the receive is posted,
/// MPI-4.1 section 3.8.3) and the request is out.
///
/// **The message is written back whatever `rc` is**, like [`MPI_Mrecv`] (the MPICH slot starts
/// from the caller's handle, so a call that left it alone changes nothing). **The request is
/// written only when the call succeeded**, like the generated `ho` kind of [`MPI_Isend`]: on
/// failure no request exists, and the MPICH slot would start at zero, which is not a handle the
/// caller ever had. The `rc != 0` branches are reasoned, not shown.
pub unsafe fn MPI_Imrecv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    message: *mut MPI_Message,
    request: *mut MPI_Request,
) -> c_int {
    let lib = loaded_for("MPI_Imrecv");
    match lib.family {
        Family::Mpich => {
            type F =
                unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_int, *mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Imrecv")));
            let mut message_slot: c_int = to_int(*message);
            let mut request_slot: c_int = 0;
            let rc = f(
                buf,
                count,
                to_int(datatype),
                &mut message_slot,
                &mut request_slot,
            );
            *message = from_int(message_slot);
            if rc == 0 {
                *request = from_int(request_slot);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Imrecv")));
            // Both handles are 8 bytes (`types.rs`). The pointer families pass the caller's
            // memory through, so a failed call leaves the request wherever the library left it.
            f(
                buf,
                count,
                to_ptr(datatype),
                message as *mut *mut c_void,
                request as *mut *mut c_void,
            )
        }
    }
}

/// `MPI_Request_get_status(MPI_Request request, int *flag, MPI_Status *status)`: like
/// [`MPI_Test`], but the request is taken by value and is neither freed nor changed, so it stays
/// active and a later `MPI_Wait` or `MPI_Test` completes it. The status is read back only when
/// `rc == 0 && *flag != 0`.
///
/// It releases no datatype arrays held for a pending `MPI_Ialltoallw` or `MPI_Ineighbor_alltoallw`
/// request: MPI-4.1 section 3.7.6 (p. 91) says it "does not deallocate or inactivate the request",
/// so the request still exists and the later completion call releases them.
pub unsafe fn MPI_Request_get_status(
    request: MPI_Request,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Request_get_status");
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_get_status")));
            f(to_int(request), flag, status_arg(lib, status))
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_get_status")));
            f(to_ptr(request), flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// A scratch array of `len` elements of `T` that allocates only when it has to: an inline buffer
/// of `N` elements when `len <= N`, a heap `Vec` above that.
///
/// `MPI_Waitany` and `MPI_Testsome` sit in polling loops, so a heap allocation per call is the one
/// real cost of the backend; the request narrowing (MPICH, `c_int`) and the status copy-in and
/// copy-out (one 32-byte slot per status) both use this one helper, and nothing else allocates on
/// the call path. The elements start uninitialised.
pub(crate) struct Scratch<T: Copy, const N: usize> {
    inline: [MaybeUninit<T>; N],
    heap: Vec<MaybeUninit<T>>,
    len: usize,
}

impl<T: Copy, const N: usize> Scratch<T, N> {
    /// A scratch of `len` uninitialised elements. `Vec::new` does not allocate, so the inline
    /// case touches the heap not at all.
    pub(crate) fn new(len: usize) -> Self {
        // SAFETY: an array of `MaybeUninit` needs no initialisation.
        let inline = unsafe { MaybeUninit::<[MaybeUninit<T>; N]>::uninit().assume_init() };
        let mut heap = Vec::new();
        if len > N {
            heap.reserve_exact(len);
            // SAFETY: `MaybeUninit<T>` has no validity requirement and the capacity is reserved.
            unsafe { heap.set_len(len) };
        }
        Scratch { inline, heap, len }
    }

    /// Whether the elements live in the inline buffer.
    pub(crate) fn is_inline(&self) -> bool {
        self.len <= N
    }

    /// The first element. Valid for `len` elements for as long as `self` is neither moved nor
    /// dropped.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        if self.is_inline() {
            self.inline.as_mut_ptr().cast()
        } else {
            self.heap.as_mut_ptr().cast()
        }
    }
}

/// Requests (and statuses) per call that need no heap allocation: a halo exchange posts a handful
/// of requests (4 to 26 neighbours in 2D and 3D), and 16 `c_int`s are 64 bytes of stack. The
/// same size serves the datatype arrays of `HandlesIn`/`HandlesOut`.
const REQUEST_SCRATCH: usize = 16;
/// One status of the scratch array: room for the largest family's `MPI_Status` (32 bytes, the
/// standard ABI), in `u64`s so that the library gets an 8-byte-aligned array. The scratch has one
/// slot per status, so "16 statuses" means the same on every family (512 bytes of stack).
type StatusSlot = [u64; 4];
const _: () = {
    use crate::consts::{MPICH_STATUS, OPEN_MPI_STATUS, STANDARD_ABI_STATUS};
    assert!(MPICH_STATUS.size <= std::mem::size_of::<StatusSlot>());
    assert!(OPEN_MPI_STATUS.size <= std::mem::size_of::<StatusSlot>());
    assert!(STANDARD_ABI_STATUS.size <= std::mem::size_of::<StatusSlot>());
};

/// The element count of an array argument: a negative `count` is the library's to reject, so it
/// is no elements here.
#[inline]
fn array_len(count: c_int) -> usize {
    usize::try_from(count).unwrap_or(0)
}

/// Whether `rc` belongs to the class `MPI_ERR_IN_STATUS`: the call completed (or tried to
/// complete) several requests and the per-request outcome is in each status's `MPI_ERROR`
/// (MPI-4.1 section 3.7.5). The raw code is compared first; otherwise `MPI_Error_class` maps it
/// to its class, because section 3.7.3 speaks of "error codes belonging to the error class
/// MPI_ERR_IN_STATUS", which the library may return as a code of its own. Never true for `0`.
unsafe fn is_err_in_status(lib: &Loaded, rc: c_int) -> bool {
    if rc == 0 {
        return false;
    }
    if rc == lib.consts.err_in_status {
        return true;
    }
    let mut class: c_int = 0;
    MPI_Error_class(rc, &mut class) == 0 && class == lib.consts.err_in_status
}

/// The status array of one `MPI_Wait*`/`MPI_Test*` call, in the family's layout.
///
/// The neutral `MPI_Status` has a stride of 80 bytes and the families' `MPI_Status` 20, 24 and 32,
/// so the caller's array cannot be handed to the library in any family: the library gets a
/// scratch array at its own stride. [`StatusScratch::begin`] copies each caller element's first
/// `status_size` bytes in, so an element the library does not write (an incomplete request of
/// `MPI_Waitsome`, a `MPI_Testall` that is not done) keeps the bytes it had; [`finish`] copies
/// them back and reads `MPI_SOURCE` and `MPI_TAG` out of the elements the call defines. A null
/// caller array is `MPI_STATUSES_IGNORE`, which the library gets as its own sentinel with no
/// scratch and no copy-out.
///
/// [`finish`]: StatusScratch::finish
struct StatusScratch {
    buf: Scratch<StatusSlot, REQUEST_SCRATCH>,
    caller: *mut MPI_Status,
    n: usize,
}

impl StatusScratch {
    /// Copy `n` caller statuses in. The scratch size is `n * status_size`; `Err(MPI_ERR_ARG)`
    /// if that overflows `usize` (it cannot on a 64-bit target, but the arithmetic stays checked).
    unsafe fn begin(lib: &Loaded, caller: *mut MPI_Status, n: usize) -> Result<Self, c_int> {
        if caller.is_null() {
            return Ok(StatusScratch {
                buf: Scratch::new(0),
                caller,
                n: 0,
            });
        }
        let size = lib.consts.status_size;
        let bytes = n.checked_mul(size).ok_or(lib.consts.err_arg)?;
        // `bytes <= 32 * n`: the slots are the size of the largest status.
        debug_assert!(bytes <= n * std::mem::size_of::<StatusSlot>());
        let mut buf = Scratch::<StatusSlot, REQUEST_SCRATCH>::new(n);
        let base = buf.as_mut_ptr().cast::<u8>();
        for i in 0..n {
            // SAFETY: `i < n`, so `i * size + size <= n * size <= 8 * words`, and the caller's
            // `raw` holds at least `size` bytes (`consts.rs`, asserted in `types.rs`). The bytes
            // are copied, never read as integers.
            std::ptr::copy_nonoverlapping(
                (*caller.add(i)).raw_const_ptr().cast::<u8>(),
                base.add(i * size),
                size,
            );
        }
        Ok(StatusScratch { buf, caller, n })
    }

    /// The status argument for the library: its own `MPI_STATUSES_IGNORE`, or the scratch.
    fn arg(&mut self, lib: &Loaded) -> *mut c_void {
        if self.caller.is_null() {
            lib.consts.status_ignore as *mut c_void
        } else {
            self.buf.as_mut_ptr().cast()
        }
    }

    /// Copy the scratch back into the caller's statuses, then read `MPI_SOURCE` and `MPI_TAG`
    /// out of the first `fields` of them (the elements the call defines, clamped to the array),
    /// and `MPI_ERROR` as well only when `with_error`: the field is "updated if and only if such
    /// function returns with an error code of MPI_ERR_IN_STATUS" (MPI-4.1 section 3.2.5), so
    /// under `rc == 0` the caller's `MPI_ERROR` stays as it was.
    unsafe fn finish(mut self, lib: &Loaded, fields: usize, with_error: bool) {
        if self.caller.is_null() {
            return;
        }
        let size = lib.consts.status_size;
        let base = self.buf.as_mut_ptr().cast::<u8>().cast_const();
        for i in 0..self.n {
            // SAFETY: the scratch holds `n * size` initialised bytes (copied in by `begin`).
            std::ptr::copy_nonoverlapping(
                base.add(i * size),
                (*self.caller.add(i)).raw_ptr().cast::<u8>(),
                size,
            );
        }
        let (s, t, e) = lib.consts.status_offsets;
        for i in 0..fields.min(self.n) {
            let st = &mut *self.caller.add(i);
            st.MPI_SOURCE = st.read_i32(s);
            st.MPI_TAG = st.read_i32(t);
            if with_error {
                st.MPI_ERROR = st.read_i32(e);
            }
        }
    }
}

/// The request array of an MPICH-ABI call: the caller's `usize` handles narrowed to `c_int`s.
/// The library writes the requests (it sets completed ones to `MPI_REQUEST_NULL`), and
/// [`RequestSlots::end`] widens them back for every element **whatever `rc` is**, like
/// [`MPI_Wait`]: the slots start from the caller's own handles, so a call that left them alone
/// changes nothing. The pointer families pass the caller's array through and need none of this.
struct RequestSlots {
    buf: Scratch<c_int, REQUEST_SCRATCH>,
    caller: *mut MPI_Request,
    n: usize,
}

impl RequestSlots {
    unsafe fn begin(caller: *mut MPI_Request, n: usize) -> Self {
        let mut buf = Scratch::<c_int, REQUEST_SCRATCH>::new(n);
        let p = buf.as_mut_ptr();
        for i in 0..n {
            p.add(i).write(to_int(*caller.add(i)));
        }
        RequestSlots { buf, caller, n }
    }

    fn as_mut_ptr(&mut self) -> *mut c_int {
        self.buf.as_mut_ptr()
    }

    unsafe fn end(mut self, lib: &Loaded) {
        let p = self.buf.as_mut_ptr();
        // The caller's array still holds the handles from before the call: release the datatype
        // arrays of every element the library completed (`held.rs`).
        if !HELD.is_empty() {
            release_completed(
                self.caller.cast_const().cast::<usize>(),
                p.cast_const(),
                self.n,
                to_int(lib.consts.request_null),
            );
        }
        for i in 0..self.n {
            *self.caller.add(i) = from_int(*p.add(i));
        }
    }
}

/// A handle array the library only reads (`const MPI_Datatype[]` of `MPI_Type_create_struct`), in
/// the MPICH arm: the caller's `usize` handles narrowed to `c_int`s, **never written back** (the
/// caller's array may be read-only). A null `caller` stays null and nothing is read, so the
/// library sees, and rejects, the same null the caller passed. The pointer families pass the
/// caller's array through and need none of this.
struct HandlesIn {
    buf: Scratch<c_int, REQUEST_SCRATCH>,
    null: bool,
}

impl HandlesIn {
    /// Narrows `n` handles from `caller` (`to_int`, which panics on a handle above 32 bits).
    /// With a null `caller` nothing is read.
    unsafe fn narrow(caller: *const usize, n: usize) -> Self {
        if caller.is_null() {
            return HandlesIn {
                buf: Scratch::new(0),
                null: true,
            };
        }
        let mut buf = Scratch::<c_int, REQUEST_SCRATCH>::new(n);
        let p = buf.as_mut_ptr();
        for i in 0..n {
            p.add(i).write(to_int(*caller.add(i)));
        }
        HandlesIn { buf, null: false }
    }

    /// The array for the library, or null when the caller's was null. Valid for as long as
    /// `self` is neither moved nor dropped.
    fn as_ptr(&mut self) -> *const c_int {
        if self.null {
            std::ptr::null()
        } else {
            self.buf.as_mut_ptr()
        }
    }
}

/// A handle array the library only writes (`MPI_Type_get_contents`'s `array_of_datatypes`), in
/// the MPICH arm: `n` zeroed `c_int` slots, of which the first `k` are widened into the caller
/// after a successful call. Slots past `k` are never copied, so the caller's memory there stays
/// as it was, and the caller's array is never read.
struct HandlesOut {
    buf: Scratch<c_int, REQUEST_SCRATCH>,
    n: usize,
}

impl HandlesOut {
    fn zeroed(n: usize) -> Self {
        let mut buf = Scratch::<c_int, REQUEST_SCRATCH>::new(n);
        let p = buf.as_mut_ptr();
        for i in 0..n {
            // SAFETY: `i < n`, the scratch holds `n` elements.
            unsafe { p.add(i).write(0) };
        }
        HandlesOut { buf, n }
    }

    fn as_mut_ptr(&mut self) -> *mut c_int {
        self.buf.as_mut_ptr()
    }

    /// Widens the first `k.min(n)` slots into `caller` (`from_int`) and nothing else.
    unsafe fn widen_into(mut self, caller: *mut usize, k: usize) {
        let p = self.buf.as_mut_ptr();
        for i in 0..k.min(self.n) {
            *caller.add(i) = from_int(*p.add(i));
        }
    }
}

/// `MPI_Waitall(count, MPI_Request array_of_requests[], MPI_Status array_of_statuses[])`.
///
/// A null `array_of_statuses` is `MPI_STATUSES_IGNORE`. The statuses are read back for all
/// requests when the call returned 0 or a code of the class `MPI_ERR_IN_STATUS`; `MPI_ERROR` is
/// copied only under `MPI_ERR_IN_STATUS` (see [`StatusScratch::finish`]). The requests are written
/// back whatever `rc` is (see [`RequestSlots`]).
pub unsafe fn MPI_Waitall(
    count: c_int,
    array_of_requests: *mut MPI_Request,
    array_of_statuses: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Waitall");
    let n = array_len(count);
    let mut st = match StatusScratch::begin(lib, array_of_statuses, n) {
        Ok(st) => st,
        Err(rc) => return rc,
    };
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitall")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(count, reqs.as_mut_ptr(), st.arg(lib));
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(c_int, *mut *mut c_void, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitall")));
            // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at
            // the same 8 bytes.
            f(count, array_of_requests as *mut *mut c_void, st.arg(lib))
        }
    };
    let in_status = is_err_in_status(lib, rc);
    st.finish(lib, if rc == 0 || in_status { n } else { 0 }, in_status);
    rc
}

/// `MPI_Startall(count, MPI_Request array_of_requests[])`: starts every persistent request of the
/// array (MPI-4.1 section 3.9). The handles stay the same: a started persistent request is the
/// same request, now active.
///
/// The MPICH arm narrows the caller's handles into a `c_int` scratch ([`RequestSlots`]) and
/// **copies the slots back whatever `rc` is**, exactly like [`MPI_Waitall`] and the other
/// request-array calls, so there is one rule for every call that takes an array of requests. The
/// standard does not change the handles here, so the copy-back writes the values it read, unless a
/// library changed them (it may on a failed call, which the standard does not define; that
/// branch is reasoned, not shown). The pointer families pass the caller's array through.
/// `count == 0` starts nothing, and a count above the inline buffer of the scratch takes the heap.
pub unsafe fn MPI_Startall(count: c_int, array_of_requests: *mut MPI_Request) -> c_int {
    let lib = loaded_for("MPI_Startall");
    let n = array_len(count);
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Startall")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(count, reqs.as_mut_ptr());
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(c_int, *mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Startall")));
            // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at
            // the same 8 bytes.
            f(count, array_of_requests as *mut *mut c_void)
        }
    }
}

/// `MPI_Type_create_struct(count, blocklengths, displacements, types, newtype)` (MPI-4.1 section
/// 5.1.2).
///
/// The MPICH arm narrows the `count` handles of `array_of_types` into a `c_int` scratch
/// ([`HandlesIn`]) and **writes nothing back to the types array**, which the standard declares
/// `const`; the block lengths (`c_int`) and displacements (`MPI_Aint`) are the same in every
/// family and pass through. `newtype` goes through a `c_int` slot that is copied to the caller
/// only when the call returned 0, like the generated constructors (`ho`). The pointer families
/// pass every argument, the types array included, through.
pub unsafe fn MPI_Type_create_struct(
    count: c_int,
    array_of_blocklengths: *const c_int,
    array_of_displacements: *const MPI_Aint,
    array_of_types: *const MPI_Datatype,
    newtype: *mut MPI_Datatype,
) -> c_int {
    let lib = loaded_for("MPI_Type_create_struct");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                *const c_int,
                *const MPI_Aint,
                *const c_int,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Type_create_struct")));
            let mut types = HandlesIn::narrow(array_of_types, array_len(count));
            let mut handle: c_int = 0;
            let rc = f(
                count,
                array_of_blocklengths,
                array_of_displacements,
                types.as_ptr(),
                &mut handle,
            );
            if rc == 0 {
                *newtype = from_int(handle);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                *const c_int,
                *const MPI_Aint,
                *const *mut c_void,
                *mut *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Type_create_struct")));
            // The crate is 64-bit only (`types.rs`): `*const usize` and `*const *mut c_void`
            // point at the same 8 bytes.
            f(
                count,
                array_of_blocklengths,
                array_of_displacements,
                array_of_types as *const *mut c_void,
                newtype as *mut *mut c_void,
            )
        }
    }
}

/// `MPI_Comm_spawn_multiple(count, array_of_commands, array_of_argv, array_of_maxprocs,
/// array_of_info, root, comm, intercomm, array_of_errcodes)` (MPI-4.1 section 11.8.3).
///
/// Written by hand because `array_of_info` is an array of `MPI_Info` handles. The MPICH arm
/// narrows the `count` handles into a `c_int` scratch ([`HandlesIn`], never written back: the
/// array is `const`); the pointer families pass the caller's array through. The standard makes
/// `count`, `array_of_commands`, `array_of_argv`, `array_of_maxprocs` and `array_of_info`
/// "significant only at root", so a process that is not the root may pass any `count` and any
/// pointer there: only the root's array is read (`MPI_Comm_rank` of `comm` decides, in the MPICH
/// arm), and every other process hands the library a one-element scratch it is not to read.
/// `intercomm` goes through a `c_int` slot in the MPICH arm, copied to the caller only when the
/// call returned 0, like the generated constructors (`ho`). The command, argument and
/// error-code arrays pass through in every family, with `RSMPI_ARGVS_NULL` and
/// `RSMPI_ERRCODES_IGNORE` the null pointers they are.
///
/// # Safety
///
/// MPI must be initialized and not finalized. `comm` must be a live, non-null
/// intra-communicator from the loaded MPI library (`MPI_COMM_WORLD` and `MPI_COMM_SELF`
/// are valid); all its ranks must call collectively with the same valid `root`.
///
/// At root, `count` must be positive. The command, maxprocs and info arrays must each
/// contain `count` readable entries: pointers to NUL-terminated command strings,
/// nonnegative process counts, and live info handles from the same library (or
/// `MPI_INFO_NULL`), respectively. `array_of_argv` must be `MPI_ARGVS_NULL` or point
/// to `count` readable argv pointers, each pointing to a null-terminated array of
/// pointers to NUL-terminated strings. All root inputs must remain valid until return.
///
/// On every rank, `intercomm` must point to writable storage for one `MPI_Comm`.
/// Unless `array_of_errcodes` is `MPI_ERRCODES_IGNORE`, it must point to writable
/// storage for the sum of the requested process counts in `c_int` entries. Both
/// outputs must be suitably aligned, nonoverlapping, and valid until return.
pub unsafe fn MPI_Comm_spawn_multiple(
    count: c_int,
    array_of_commands: *mut *mut c_char,
    array_of_argv: *mut *mut *mut c_char,
    array_of_maxprocs: *const c_int,
    array_of_info: *const MPI_Info,
    root: c_int,
    comm: MPI_Comm,
    intercomm: *mut MPI_Comm,
    array_of_errcodes: *mut c_int,
) -> c_int {
    let lib = loaded_for("MPI_Comm_spawn_multiple");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut *mut c_char,
                *mut *mut *mut c_char,
                *const c_int,
                *const c_int,
                c_int,
                c_int,
                *mut c_int,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_spawn_multiple")));
            let mut my_rank: c_int = -1;
            let rc = MPI_Comm_rank(comm, &mut my_rank);
            if rc != 0 {
                return rc;
            }
            let mut infos = if my_rank == root {
                HandlesIn::narrow(array_of_info, array_len(count))
            } else {
                HandlesIn::narrow(std::ptr::null(), 0)
            };
            let mut dummy: c_int = 0;
            let info_ptr = if my_rank == root {
                infos.as_ptr()
            } else {
                &mut dummy as *const c_int
            };
            let mut handle: c_int = 0;
            let rc = f(
                count,
                array_of_commands,
                array_of_argv,
                array_of_maxprocs,
                info_ptr,
                root,
                to_int(comm),
                &mut handle,
                array_of_errcodes,
            );
            if rc == 0 {
                *intercomm = from_int(handle);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut *mut c_char,
                *mut *mut *mut c_char,
                *const c_int,
                *const *mut c_void,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_spawn_multiple")));
            // The crate is 64-bit only (`types.rs`): `*const usize` and `*const *mut c_void`
            // point at the same 8 bytes.
            f(
                count,
                array_of_commands,
                array_of_argv,
                array_of_maxprocs,
                array_of_info as *const *mut c_void,
                root,
                to_ptr(comm),
                intercomm as *mut *mut c_void,
                array_of_errcodes,
            )
        }
    }
}

/// `MPI_Type_get_contents(datatype, max_integers, max_addresses, max_datatypes, integers,
/// addresses, datatypes)` (MPI-4.1 section 5.1.13).
///
/// Section 5.1.13: "The values given for `max_integers`, `max_addresses`, `max_large_counts`, and
/// `max_datatypes` must be at least as large as the value returned in `num_integers`,
/// `num_addresses`, `num_large_counts`, and `num_datatypes`, respectively, in the call
/// `MPI_TYPE_GET_ENVELOPE` for the same datatype argument", so only the first `num_datatypes`
/// entries of `array_of_datatypes` are meaningful after the call.
///
/// The MPICH arm lets the library write `max_datatypes` handles into a zeroed `c_int` scratch
/// ([`HandlesOut`]), asks the carried `MPI_Type_get_envelope` for `num_datatypes` after a call that
/// returned 0 (its failure code is returned), and widens exactly the first `num_datatypes`
/// slots into the caller's array; the caller's memory past them is not touched and never read.
/// The integer and address arrays (`c_int`, `MPI_Aint`) pass through in every family, and the
/// pointer families pass the datatype array through too.
pub unsafe fn MPI_Type_get_contents(
    datatype: MPI_Datatype,
    max_integers: c_int,
    max_addresses: c_int,
    max_datatypes: c_int,
    array_of_integers: *mut c_int,
    array_of_addresses: *mut MPI_Aint,
    array_of_datatypes: *mut MPI_Datatype,
) -> c_int {
    let lib = loaded_for("MPI_Type_get_contents");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                c_int,
                c_int,
                *mut c_int,
                *mut MPI_Aint,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Type_get_contents")));
            let mut types = HandlesOut::zeroed(array_len(max_datatypes));
            let rc = f(
                to_int(datatype),
                max_integers,
                max_addresses,
                max_datatypes,
                array_of_integers,
                array_of_addresses,
                types.as_mut_ptr(),
            );
            if rc != 0 {
                return rc;
            }
            let (mut ni, mut na, mut nd, mut combiner): (c_int, c_int, c_int, c_int) = (0, 0, 0, 0);
            let rc = MPI_Type_get_envelope(datatype, &mut ni, &mut na, &mut nd, &mut combiner);
            if rc != 0 {
                return rc;
            }
            types.widen_into(array_of_datatypes, array_len(nd));
            0
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                c_int,
                c_int,
                *mut c_int,
                *mut MPI_Aint,
                *mut *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Type_get_contents")));
            f(
                to_ptr(datatype),
                max_integers,
                max_addresses,
                max_datatypes,
                array_of_integers,
                array_of_addresses,
                array_of_datatypes as *mut *mut c_void,
            )
        }
    }
}

/// `n` of `MPI_Alltoallw` (MPI-4.1 section 6.8): the size of the remote group on an
/// intercommunicator, else the size of the communicator. The MPICH arm needs it to know how many
/// handles of `sendtypes` and `recvtypes` to narrow; MPICH's own binding computes the same length
/// (`maint/local_python/binding_c.py`, `get_comm_size_n`, L1770 at `v4.3.2`). A failing query
/// returns the library's code.
unsafe fn alltoallw_len(comm: MPI_Comm) -> Result<usize, c_int> {
    let mut inter: c_int = 0;
    let rc = MPI_Comm_test_inter(comm, &mut inter);
    if rc != 0 {
        return Err(rc);
    }
    let mut n: c_int = 0;
    let rc = if inter != 0 {
        MPI_Comm_remote_size(comm, &mut n)
    } else {
        MPI_Comm_size(comm, &mut n)
    };
    if rc != 0 {
        return Err(rc);
    }
    Ok(array_len(n))
}

/// `(sendtypes, recvtypes)` lengths of `MPI_Neighbor_alltoallw` (MPI-4.1 section 8.6, p. 410), the
/// number of out-neighbours and of in-neighbours of the calling process:
/// - Cartesian: `2 * ndims` for both (a pair of neighbours per dimension, a `MPI_PROC_NULL`
///   slot where a non-periodic dimension ends);
/// - graph: `MPI_Graph_neighbors_count(comm, rank)` for both;
/// - distributed graph: `MPI_Dist_graph_neighbors_count` gives `indegree` and `outdegree`, and
///   section 8.6 sends to the out-neighbours and receives from the in-neighbours, so `sendtypes`
///   has **outdegree** elements and `recvtypes` has **indegree**;
/// - no topology: `(0, 0)`.
///
/// MPICH's binding computes the same lengths: `maint/local_python/binding_c.py` L1795-L1797 at
/// `v4.3.2` calls `MPIR_Topo_canon_nhb_count` (`src/mpi/topo/topoutil.c` L301-L325), which gives
/// `2 * ndims`, the graph's neighbour count or the distributed graph's degrees. A failing query
/// returns the library's code.
unsafe fn neighbor_lens(lib: &Loaded, comm: MPI_Comm) -> Result<(usize, usize), c_int> {
    let mut status: c_int = 0;
    let rc = MPI_Topo_test(comm, &mut status);
    if rc != 0 {
        return Err(rc);
    }
    if status == lib.consts.cart {
        let mut ndims: c_int = 0;
        let rc = MPI_Cartdim_get(comm, &mut ndims);
        if rc != 0 {
            return Err(rc);
        }
        let n = array_len(ndims).saturating_mul(2);
        Ok((n, n))
    } else if status == lib.consts.graph {
        let mut rank: c_int = 0;
        let rc = MPI_Comm_rank(comm, &mut rank);
        if rc != 0 {
            return Err(rc);
        }
        let mut count: c_int = 0;
        let rc = MPI_Graph_neighbors_count(comm, rank, &mut count);
        if rc != 0 {
            return Err(rc);
        }
        let n = array_len(count);
        Ok((n, n))
    } else if status == lib.consts.dist_graph {
        let (mut indegree, mut outdegree, mut weighted): (c_int, c_int, c_int) = (0, 0, 0);
        let rc = MPI_Dist_graph_neighbors_count(comm, &mut indegree, &mut outdegree, &mut weighted);
        if rc != 0 {
            return Err(rc);
        }
        Ok((array_len(outdegree), array_len(indegree)))
    } else {
        Ok((0, 0))
    }
}

/// `MPI_Alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls,
/// recvtypes, comm)` (MPI-4.1 section 6.8): `sdispls` and `rdispls` are byte displacements and
/// every peer has its own datatype.
///
/// The MPICH arm asks the library for the number of peers ([`alltoallw_len`]; a failing query
/// returns its code before anything is narrowed) and narrows that many handles of `recvtypes` and
/// `sendtypes` into scratch arrays ([`HandlesIn`]), never written back. The scratch lives until
/// the call returns, which is long enough: the call is blocking, so it has completed by then.
///
/// **In place.** When `sendbuf` is `MPI_IN_PLACE` (section 6.8, p. 224), "sendcounts, sdispls and
/// sendtypes are ignored. The data to be sent is taken from the recvbuf" (with `recvcounts`,
/// `rdispls` and `recvtypes`). They may then hold anything, so the MPICH arm does not read
/// `sendtypes` and passes the narrowed `recvtypes` in its place, as Open MPI does in its parameter
/// check (`ompi/mpi/c/alltoallw.c` at `v4.1.6`, L89-L93). The counts and displacements pass
/// through (`c_int`), and so does everything in the pointer families.
pub unsafe fn MPI_Alltoallw(
    sendbuf: *const c_void,
    sendcounts: *const c_int,
    sdispls: *const c_int,
    sendtypes: *const MPI_Datatype,
    recvbuf: *mut c_void,
    recvcounts: *const c_int,
    rdispls: *const c_int,
    recvtypes: *const MPI_Datatype,
    comm: MPI_Comm,
) -> c_int {
    let lib = loaded_for("MPI_Alltoallw");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                *const c_int,
                *mut c_void,
                *const c_int,
                *const c_int,
                *const c_int,
                c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Alltoallw")));
            let n = match alltoallw_len(comm) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
            let mut recv = HandlesIn::narrow(recvtypes, n);
            let recv_ptr = recv.as_ptr();
            let in_place = sendbuf == lib.consts.in_place as *const c_void;
            let mut send = if in_place {
                None
            } else {
                Some(HandlesIn::narrow(sendtypes, n))
            };
            let send_ptr = match send.as_mut() {
                Some(send) => send.as_ptr(),
                None => recv_ptr,
            };
            f(
                sendbuf,
                sendcounts,
                sdispls,
                send_ptr,
                recvbuf,
                recvcounts,
                rdispls,
                recv_ptr,
                to_int(comm),
            )
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                *const *mut c_void,
                *mut c_void,
                *const c_int,
                *const c_int,
                *const *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Alltoallw")));
            // The crate is 64-bit only (`types.rs`): `*const usize` and `*const *mut c_void`
            // point at the same 8 bytes.
            f(
                sendbuf,
                sendcounts,
                sdispls,
                sendtypes as *const *mut c_void,
                recvbuf,
                recvcounts,
                rdispls,
                recvtypes as *const *mut c_void,
                to_ptr(comm),
            )
        }
    }
}

/// `MPI_Neighbor_alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls,
/// recvtypes, comm)` (MPI-4.1 section 8.6): one datatype per neighbour, `sdispls` and `rdispls`
/// byte displacements of type `MPI_Aint`.
///
/// The MPICH arm asks the library for the two array lengths ([`neighbor_lens`]; a failing query
/// returns its code before anything is narrowed) and narrows `recvtypes` and `sendtypes` into
/// scratch arrays ([`HandlesIn`]), never written back and dropped at return, which is correct
/// because the call is blocking. There is no in-place form. The counts pass through (`c_int`), and
/// so do the displacements (`MPI_Aint`), and so does everything in the pointer families.
pub unsafe fn MPI_Neighbor_alltoallw(
    sendbuf: *const c_void,
    sendcounts: *const c_int,
    sdispls: *const MPI_Aint,
    sendtypes: *const MPI_Datatype,
    recvbuf: *mut c_void,
    recvcounts: *const c_int,
    rdispls: *const MPI_Aint,
    recvtypes: *const MPI_Datatype,
    comm: MPI_Comm,
) -> c_int {
    let lib = loaded_for("MPI_Neighbor_alltoallw");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const MPI_Aint,
                *const c_int,
                *mut c_void,
                *const c_int,
                *const MPI_Aint,
                *const c_int,
                c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Neighbor_alltoallw")));
            let (send_len, recv_len) = match neighbor_lens(lib, comm) {
                Ok(lens) => lens,
                Err(rc) => return rc,
            };
            let mut recv = HandlesIn::narrow(recvtypes, recv_len);
            let mut send = HandlesIn::narrow(sendtypes, send_len);
            f(
                sendbuf,
                sendcounts,
                sdispls,
                send.as_ptr(),
                recvbuf,
                recvcounts,
                rdispls,
                recv.as_ptr(),
                to_int(comm),
            )
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const MPI_Aint,
                *const *mut c_void,
                *mut c_void,
                *const c_int,
                *const MPI_Aint,
                *const *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Neighbor_alltoallw")));
            f(
                sendbuf,
                sendcounts,
                sdispls,
                sendtypes as *const *mut c_void,
                recvbuf,
                recvcounts,
                rdispls,
                recvtypes as *const *mut c_void,
                to_ptr(comm),
            )
        }
    }
}

/// `MPI_Ialltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls,
/// recvtypes, comm, MPI_Request *request)` (MPI-4.1 section 6.12): the nonblocking
/// form of [`MPI_Alltoallw`].
///
/// **The MPICH arm keeps the narrowed datatype arrays until the request completes.** MPI-4.1
/// section 6.12 (p. 251) lets the library read the arguments of a nonblocking collective until it
/// completes, so the arrays [`HeldTypes`] allocates on the heap before the call go into a table
/// keyed by the request ([`HELD`]) and are released by the completion call that reports the request
/// complete (`MPI_Wait`, `MPI_Test` and the six array forms), as `held.rs` describes. The order
/// is: lengths ([`alltoallw_len`]; a failing query returns its code before anything is allocated),
/// narrow, post, and **on success** hold and then write the request to the caller. On failure the
/// arrays drop and the caller's request is not written, because no request exists.
///
/// **In place.** With `sendbuf == MPI_IN_PLACE` the MPICH arm does not read `sendtypes` and the
/// receive array serves both (as in [`MPI_Alltoallw`]). The pointer families pass everything
/// through and never touch the table.
pub unsafe fn MPI_Ialltoallw(
    sendbuf: *const c_void,
    sendcounts: *const c_int,
    sdispls: *const c_int,
    sendtypes: *const MPI_Datatype,
    recvbuf: *mut c_void,
    recvcounts: *const c_int,
    rdispls: *const c_int,
    recvtypes: *const MPI_Datatype,
    comm: MPI_Comm,
    request: *mut MPI_Request,
) -> c_int {
    let lib = loaded_for("MPI_Ialltoallw");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                *const c_int,
                *mut c_void,
                *const c_int,
                *const c_int,
                *const c_int,
                c_int,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Ialltoallw")));
            let n = match alltoallw_len(comm) {
                Ok(n) => n,
                Err(rc) => return rc,
            };
            let in_place = sendbuf == lib.consts.in_place as *const c_void;
            let types = HeldTypes::narrow(sendtypes, n, recvtypes, n, in_place);
            let mut slot: c_int = 0;
            let rc = f(
                sendbuf,
                sendcounts,
                sdispls,
                types.send_ptr(),
                recvbuf,
                recvcounts,
                rdispls,
                types.recv_ptr(),
                to_int(comm),
                &mut slot,
            );
            if rc == 0 {
                // Hold before the write-back: nobody can complete a request whose handle they
                // have not seen, so the entry exists before any completion call can look for it.
                HELD.hold(slot, types);
                *request = from_int(slot);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const c_int,
                *const *mut c_void,
                *mut c_void,
                *const c_int,
                *const c_int,
                *const *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Ialltoallw")));
            // The crate is 64-bit only (`types.rs`): `*const usize` and `*const *mut c_void`
            // point at the same 8 bytes.
            f(
                sendbuf,
                sendcounts,
                sdispls,
                sendtypes as *const *mut c_void,
                recvbuf,
                recvcounts,
                rdispls,
                recvtypes as *const *mut c_void,
                to_ptr(comm),
                request as *mut *mut c_void,
            )
        }
    }
}

/// `MPI_Ineighbor_alltoallw(sendbuf, sendcounts, sdispls, sendtypes, recvbuf, recvcounts, rdispls,
/// recvtypes, comm, MPI_Request *request)` (MPI-4.1 section 8.7.2): the nonblocking form of
/// [`MPI_Neighbor_alltoallw`], with `sdispls` and `rdispls` byte displacements of type
/// `MPI_Aint`.
///
/// The MPICH arm holds its narrowed datatype arrays until the request completes, in the order of
/// [`MPI_Ialltoallw`]: lengths ([`neighbor_lens`]; a failing query returns its code), narrow, post,
/// and on success hold, then write the request. There is no in-place form. The pointer families
/// pass everything through and never touch the table.
pub unsafe fn MPI_Ineighbor_alltoallw(
    sendbuf: *const c_void,
    sendcounts: *const c_int,
    sdispls: *const MPI_Aint,
    sendtypes: *const MPI_Datatype,
    recvbuf: *mut c_void,
    recvcounts: *const c_int,
    rdispls: *const MPI_Aint,
    recvtypes: *const MPI_Datatype,
    comm: MPI_Comm,
    request: *mut MPI_Request,
) -> c_int {
    let lib = loaded_for("MPI_Ineighbor_alltoallw");
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const MPI_Aint,
                *const c_int,
                *mut c_void,
                *const c_int,
                *const MPI_Aint,
                *const c_int,
                c_int,
                *mut c_int,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Ineighbor_alltoallw")));
            let (send_len, recv_len) = match neighbor_lens(lib, comm) {
                Ok(lens) => lens,
                Err(rc) => return rc,
            };
            let types = HeldTypes::narrow(sendtypes, send_len, recvtypes, recv_len, false);
            let mut slot: c_int = 0;
            let rc = f(
                sendbuf,
                sendcounts,
                sdispls,
                types.send_ptr(),
                recvbuf,
                recvcounts,
                rdispls,
                types.recv_ptr(),
                to_int(comm),
                &mut slot,
            );
            if rc == 0 {
                // Hold before the write-back: nobody can complete a request whose handle they
                // have not seen, so the entry exists before any completion call can look for it.
                HELD.hold(slot, types);
                *request = from_int(slot);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *const c_void,
                *const c_int,
                *const MPI_Aint,
                *const *mut c_void,
                *mut c_void,
                *const c_int,
                *const MPI_Aint,
                *const *mut c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Ineighbor_alltoallw")));
            f(
                sendbuf,
                sendcounts,
                sdispls,
                sendtypes as *const *mut c_void,
                recvbuf,
                recvcounts,
                rdispls,
                recvtypes as *const *mut c_void,
                to_ptr(comm),
                request as *mut *mut c_void,
            )
        }
    }
}

/// `MPI_Testall(count, requests, int *flag, statuses)`: the statuses are read back for all
/// requests when every request completed (`rc == 0 && *flag != 0`) or the call returned a code of
/// the class `MPI_ERR_IN_STATUS`. With `*flag == 0` the statuses keep what they had. Otherwise as
/// [`MPI_Waitall`].
pub unsafe fn MPI_Testall(
    count: c_int,
    array_of_requests: *mut MPI_Request,
    flag: *mut c_int,
    array_of_statuses: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Testall");
    let n = array_len(count);
    let mut st = match StatusScratch::begin(lib, array_of_statuses, n) {
        Ok(st) => st,
        Err(rc) => return rc,
    };
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testall")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(count, reqs.as_mut_ptr(), flag, st.arg(lib));
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F =
                unsafe extern "C" fn(c_int, *mut *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testall")));
            f(
                count,
                array_of_requests as *mut *mut c_void,
                flag,
                st.arg(lib),
            )
        }
    };
    let in_status = is_err_in_status(lib, rc);
    let all = in_status || (rc == 0 && *flag != 0);
    st.finish(lib, if all { n } else { 0 }, in_status);
    rc
}

/// `MPI_Waitsome(incount, requests, int *outcount, int array_of_indices[], statuses)`.
///
/// The statuses of the `outcount` completed requests are in the **first `outcount` locations** of
/// `array_of_statuses` (MPI-4.1 section 3.7.5), not at the requests' indices: they are read back
/// when `outcount != MPI_UNDEFINED` and the call returned 0 or a code of the class
/// `MPI_ERR_IN_STATUS`. The other statuses keep what they had.
pub unsafe fn MPI_Waitsome(
    incount: c_int,
    array_of_requests: *mut MPI_Request,
    outcount: *mut c_int,
    array_of_indices: *mut c_int,
    array_of_statuses: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Waitsome");
    let n = array_len(incount);
    let mut st = match StatusScratch::begin(lib, array_of_statuses, n) {
        Ok(st) => st,
        Err(rc) => return rc,
    };
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut c_int,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitsome")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(
                incount,
                reqs.as_mut_ptr(),
                outcount,
                array_of_indices,
                st.arg(lib),
            );
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut *mut c_void,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitsome")));
            f(
                incount,
                array_of_requests as *mut *mut c_void,
                outcount,
                array_of_indices,
                st.arg(lib),
            )
        }
    };
    let in_status = is_err_in_status(lib, rc);
    let done = if rc == 0 || in_status {
        completed_count(lib, *outcount)
    } else {
        0
    };
    st.finish(lib, done, in_status);
    rc
}

/// `MPI_Testsome`: as [`MPI_Waitsome`]; `outcount` is `0` when nothing completed.
pub unsafe fn MPI_Testsome(
    incount: c_int,
    array_of_requests: *mut MPI_Request,
    outcount: *mut c_int,
    array_of_indices: *mut c_int,
    array_of_statuses: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Testsome");
    let n = array_len(incount);
    let mut st = match StatusScratch::begin(lib, array_of_statuses, n) {
        Ok(st) => st,
        Err(rc) => return rc,
    };
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut c_int,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testsome")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(
                incount,
                reqs.as_mut_ptr(),
                outcount,
                array_of_indices,
                st.arg(lib),
            );
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut *mut c_void,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testsome")));
            f(
                incount,
                array_of_requests as *mut *mut c_void,
                outcount,
                array_of_indices,
                st.arg(lib),
            )
        }
    };
    let in_status = is_err_in_status(lib, rc);
    let done = if rc == 0 || in_status {
        completed_count(lib, *outcount)
    } else {
        0
    };
    st.finish(lib, done, in_status);
    rc
}

/// The number of leading statuses a `*some` call defined: `outcount`, or none when it is
/// `MPI_UNDEFINED` (every request was inactive) or otherwise out of range.
#[inline]
fn completed_count(lib: &Loaded, outcount: c_int) -> usize {
    if outcount == lib.consts.undefined {
        0
    } else {
        array_len(outcount)
    }
}

/// `MPI_Waitany(count, requests, int *index, MPI_Status *status)`: one status, read back like
/// [`MPI_Wait`] when the call succeeded. With `*index == MPI_UNDEFINED` (no active request) the
/// status is the empty status, and it is read too. The requests are written back whatever `rc` is.
pub unsafe fn MPI_Waitany(
    count: c_int,
    array_of_requests: *mut MPI_Request,
    index: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Waitany");
    let n = array_len(count);
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitany")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(count, reqs.as_mut_ptr(), index, status_arg(lib, status));
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F =
                unsafe extern "C" fn(c_int, *mut *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Waitany")));
            f(
                count,
                array_of_requests as *mut *mut c_void,
                index,
                status_arg(lib, status),
            )
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Testany(count, requests, int *index, int *flag, MPI_Status *status)`: the status is read
/// back only when `rc == 0 && *flag != 0`, like [`MPI_Test`].
pub unsafe fn MPI_Testany(
    count: c_int,
    array_of_requests: *mut MPI_Request,
    index: *mut c_int,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded_for("MPI_Testany");
    let n = array_len(count);
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut c_int,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testany")));
            let mut reqs = RequestSlots::begin(array_of_requests, n);
            let rc = f(
                count,
                reqs.as_mut_ptr(),
                index,
                flag,
                status_arg(lib, status),
            );
            reqs.end(lib);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                *mut *mut c_void,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Testany")));
            f(
                count,
                array_of_requests as *mut *mut c_void,
                index,
                flag,
                status_arg(lib, status),
            )
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Aint_add(base, disp)`: address arithmetic with wrapping semantics.
///
/// Hand-written rather than a thunk: Open MPI defines this as a C macro in `mpi.h`, so its
/// `libmpi` exports no such symbol. The result is the same in every family, so no library
/// call is made.
pub unsafe fn MPI_Aint_add(base: MPI_Aint, disp: MPI_Aint) -> MPI_Aint {
    base.wrapping_add(disp)
}

/// `MPI_Aint_diff(addr1, addr2)`: `addr1 - addr2` with wrapping semantics.
///
/// Hand-written for the same reason as [`MPI_Aint_add`]: a macro in Open MPI's `mpi.h`.
pub unsafe fn MPI_Aint_diff(addr1: MPI_Aint, addr2: MPI_Aint) -> MPI_Aint {
    addr1.wrapping_sub(addr2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure Rust address arithmetic: no MPI library is loaded.
    #[test]
    fn aint_add_and_diff_follow_the_standard() {
        unsafe {
            assert_eq!(MPI_Aint_add(100, 28), 128);
            assert_eq!(MPI_Aint_add(100, -4), 96);
            assert_eq!(MPI_Aint_diff(128, 100), 28);
            assert_eq!(MPI_Aint_diff(100, 128), -28);
            // Wraps like unsigned address arithmetic instead of panicking.
            assert_eq!(MPI_Aint_add(MPI_Aint::MAX, 1), MPI_Aint::MIN);
            assert_eq!(MPI_Aint_diff(MPI_Aint::MIN, 1), MPI_Aint::MAX);
            assert_eq!(MPI_Aint_diff(MPI_Aint_add(40, 8), 40), 8);
        }
    }

    /// Each carried collective keeps the exact neutral signature its panic stub had, so
    /// rsmpi-rt's `ffi` calls compile unchanged. A compile-time check; nothing is called.
    #[test]
    fn carried_functions_keep_their_neutral_signatures() {
        let _: unsafe fn(MPI_Comm, c_int) -> c_int = MPI_Abort;
        let _: unsafe fn(c_int, c_int, *mut MPI_Datatype) -> c_int = MPI_Type_match_size;
        let _: unsafe fn(
            *const c_void,
            *mut c_void,
            c_int,
            MPI_Datatype,
            MPI_Op,
            MPI_Comm,
        ) -> c_int = MPI_Allreduce;
        let _: unsafe fn(*mut c_void, c_int, MPI_Datatype, c_int, MPI_Comm) -> c_int = MPI_Bcast;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            *mut c_void,
            c_int,
            MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Allgather;
        let _: unsafe fn(c_int, c_int, MPI_Comm, *mut c_int, *mut MPI_Status) -> c_int = MPI_Iprobe;
        let _: unsafe fn(
            c_int,
            c_int,
            MPI_Comm,
            *mut c_int,
            *mut MPI_Message,
            *mut MPI_Status,
        ) -> c_int = MPI_Improbe;
        let _: unsafe fn(
            *mut c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Status,
        ) -> c_int = MPI_Recv;
        let _: unsafe fn(c_int, c_int, MPI_Comm, *mut MPI_Message, *mut MPI_Status) -> c_int =
            MPI_Mprobe;
        let _: unsafe fn(*mut MPI_Request) -> c_int = MPI_Request_free;
        let _: unsafe fn(c_int, *mut MPI_Request) -> c_int = MPI_Startall;
        let _: unsafe fn(
            c_int,
            *const c_int,
            *const MPI_Aint,
            *const MPI_Datatype,
            *mut MPI_Datatype,
        ) -> c_int = MPI_Type_create_struct;
        let _: unsafe fn(
            MPI_Datatype,
            c_int,
            c_int,
            c_int,
            *mut c_int,
            *mut MPI_Aint,
            *mut MPI_Datatype,
        ) -> c_int = MPI_Type_get_contents;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const c_int,
            *const MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const c_int,
            *const MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Alltoallw;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const MPI_Aint,
            *const MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const MPI_Aint,
            *const MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Neighbor_alltoallw;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const c_int,
            *const MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const c_int,
            *const MPI_Datatype,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Ialltoallw;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const MPI_Aint,
            *const MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const MPI_Aint,
            *const MPI_Datatype,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Ineighbor_alltoallw;
        let _: unsafe fn(
            *mut c_void,
            c_int,
            MPI_Datatype,
            *mut MPI_Message,
            *mut MPI_Status,
        ) -> c_int = MPI_Mrecv;
        let _: unsafe fn(
            *mut c_void,
            c_int,
            MPI_Datatype,
            *mut MPI_Message,
            *mut MPI_Request,
        ) -> c_int = MPI_Imrecv;
        let _: unsafe fn(*mut MPI_Request, *mut MPI_Status) -> c_int = MPI_Wait;
        let _: unsafe fn(*mut MPI_Request, *mut c_int, *mut MPI_Status) -> c_int = MPI_Test;
        let _: unsafe fn(MPI_Request, *mut c_int, *mut MPI_Status) -> c_int =
            MPI_Request_get_status;
        let _: unsafe fn(c_int, *mut MPI_Request, *mut MPI_Status) -> c_int = MPI_Waitall;
        let _: unsafe fn(c_int, *mut MPI_Request, *mut c_int, *mut MPI_Status) -> c_int =
            MPI_Testall;
        let _: unsafe fn(
            c_int,
            *mut MPI_Request,
            *mut c_int,
            *mut c_int,
            *mut MPI_Status,
        ) -> c_int = MPI_Waitsome;
        let _: unsafe fn(
            c_int,
            *mut MPI_Request,
            *mut c_int,
            *mut c_int,
            *mut MPI_Status,
        ) -> c_int = MPI_Testsome;
        let _: unsafe fn(c_int, *mut MPI_Request, *mut c_int, *mut MPI_Status) -> c_int =
            MPI_Waitany;
        let _: unsafe fn(
            c_int,
            *mut MPI_Request,
            *mut c_int,
            *mut c_int,
            *mut MPI_Status,
        ) -> c_int = MPI_Testany;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Isend;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Issend;
        let _: unsafe fn(
            *mut c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Irecv;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const c_int,
            MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const c_int,
            MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Alltoallv;
    }

    /// The scratch helper needs no library. Up to `N` elements it uses the inline buffer, above
    /// it the heap, and the elements read back are the same either way.
    #[test]
    fn scratch_is_inline_up_to_n_and_on_the_heap_above_it() {
        fn round_trip<const N: usize>(len: usize) -> (bool, Vec<c_int>) {
            let mut s = Scratch::<c_int, N>::new(len);
            let p = s.as_mut_ptr();
            for i in 0..len {
                unsafe { p.add(i).write(100 + i as c_int) };
            }
            let back = (0..len).map(|i| unsafe { *p.add(i) }).collect();
            (s.is_inline(), back)
        }
        for len in 0..=9 {
            let (inline, back) = round_trip::<4>(len);
            assert_eq!(inline, len <= 4, "len {len}");
            assert_eq!(back, (0..len as c_int).map(|i| 100 + i).collect::<Vec<_>>());
        }
        // The inline and the heap path agree element for element.
        assert_eq!(round_trip::<4>(4).1, round_trip::<2>(4).1);
        // The sizes the calls use: 16 requests or 16 largest-family statuses stay inline, one more
        // does not.
        assert!(Scratch::<c_int, REQUEST_SCRATCH>::new(REQUEST_SCRATCH).is_inline());
        assert!(!Scratch::<c_int, REQUEST_SCRATCH>::new(REQUEST_SCRATCH + 1).is_inline());
        assert!(Scratch::<StatusSlot, REQUEST_SCRATCH>::new(REQUEST_SCRATCH).is_inline());
        assert!(!Scratch::<StatusSlot, REQUEST_SCRATCH>::new(REQUEST_SCRATCH + 1).is_inline());
    }

    /// The two handle-array helpers copy and narrow, and need no library: this proves the copying
    /// (order, count, null, the caller's memory past `k`), not that any library accepts the
    /// narrowed handles.
    #[test]
    fn handle_arrays_narrow_in_order_and_widen_exactly_k() {
        // `HandlesIn`: order and values survive, inline (3) and on the heap (40 > 16).
        for n in [3usize, 40] {
            let caller: Vec<usize> = (0..n).map(|i| 0x4c00_0100 + 7 * i).collect();
            let mut narrowed = unsafe { HandlesIn::narrow(caller.as_ptr(), n) };
            assert_eq!(narrowed.buf.is_inline(), n <= REQUEST_SCRATCH, "n {n}");
            let p = narrowed.as_ptr();
            assert!(!p.is_null());
            let back: Vec<usize> = (0..n).map(|i| from_int(unsafe { *p.add(i) })).collect();
            assert_eq!(back, caller, "n {n}");
        }
        // A null caller stays null, and nothing is read from it.
        let mut null = unsafe { HandlesIn::narrow(std::ptr::null(), 5) };
        assert!(null.as_ptr().is_null());
        // `HandlesOut`: the library writes the slots, and `widen_into(caller, k)` copies exactly the
        // first `k` of them; the rest of the caller's array keeps what it had.
        for n in [3usize, 40] {
            let k = n - 1;
            let mut out = HandlesOut::zeroed(n);
            let p = out.as_mut_ptr();
            assert!((0..n).all(|i| unsafe { *p.add(i) } == 0), "n {n}: zeroed");
            for i in 0..n {
                unsafe { p.add(i).write(0x10 + i as c_int) };
            }
            let mut caller = vec![usize::MAX; n];
            unsafe { out.widen_into(caller.as_mut_ptr(), k) };
            let expected: Vec<usize> = (0..n)
                .map(|i| if i < k { 0x10 + i } else { usize::MAX })
                .collect();
            assert_eq!(caller, expected, "n {n}");
        }
    }

    /// The out-handle thunks keep the neutral signature of their panic stubs, and the `ho` and
    /// `hio` kinds have the neutral type the `ffi` surface expects (`*mut MPI_Xxx`, which is
    /// `*mut usize`) and the family-specific types the library is called with.
    #[test]
    fn out_handle_kinds_have_the_expected_types() {
        let _: unsafe fn(MPI_Comm, *mut MPI_Group) -> c_int = MPI_Comm_group;
        let _: unsafe fn(MPI_Group, c_int, *const c_int, *mut MPI_Group) -> c_int = MPI_Group_incl;
        let _: unsafe fn(*mut MPI_Group) -> c_int = MPI_Group_free;
        let _: unsafe fn(*mut MPI_Info) -> c_int = MPI_Info_create;
        let _: unsafe fn(MPI_Info, *mut MPI_Info) -> c_int = MPI_Info_dup;
        let _: unsafe fn(*mut MPI_Info) -> c_int = MPI_Info_free;

        let _: neutral_ty!(ho) = std::ptr::null_mut::<MPI_Group>();
        let _: neutral_ty!(hio) = std::ptr::null_mut::<MPI_Info>();
        let _: int_ty!(ho) = std::ptr::null_mut::<c_int>();
        let _: int_ty!(hio) = std::ptr::null_mut::<c_int>();
        let _: ptr_ty!(ho) = std::ptr::null_mut::<*mut c_void>();
        let _: ptr_ty!(hio) = std::ptr::null_mut::<*mut c_void>();
        // The pointer families pass the caller's pointer through, so both must be 8 bytes wide.
        assert_eq!(
            std::mem::size_of::<usize>(),
            std::mem::size_of::<*mut c_void>()
        );
    }

    /// Every carried MPI-IO name keeps the neutral signature its panic stub had (so rsmpi-rt's
    /// `ffi` calls compile unchanged), and the file kinds `f` and `fp` have a pointer-width type
    /// in every family: `MPI_File` is never narrowed to a `c_int`, MPICH included. A
    /// compile-time check; nothing is called.
    #[test]
    fn mpi_io_thunks_keep_their_neutral_signatures() {
        let _: unsafe fn(MPI_Comm, *const c_char, c_int, MPI_Info, *mut MPI_File) -> c_int =
            MPI_File_open;
        let _: unsafe fn(*mut MPI_File) -> c_int = MPI_File_close;
        let _: unsafe fn(*const c_char, MPI_Info) -> c_int = MPI_File_delete;
        let _: unsafe fn(MPI_File, MPI_Offset) -> c_int = MPI_File_set_size;
        let _: unsafe fn(MPI_File, *mut MPI_Offset) -> c_int = MPI_File_get_size;
        let _: unsafe fn(MPI_File, MPI_Offset) -> c_int = MPI_File_preallocate;
        let _: unsafe fn(MPI_File, *mut c_int) -> c_int = MPI_File_get_amode;
        let _: unsafe fn(MPI_File, MPI_Offset, c_int) -> c_int = MPI_File_seek;
        let _: unsafe fn(MPI_File, *mut MPI_Offset) -> c_int = MPI_File_get_position;
        let _: unsafe fn(MPI_File, MPI_Offset, *mut MPI_Offset) -> c_int = MPI_File_get_byte_offset;
        let _: unsafe fn(
            MPI_File,
            MPI_Offset,
            MPI_Datatype,
            MPI_Datatype,
            *const c_char,
            MPI_Info,
        ) -> c_int = MPI_File_set_view;
        let _: unsafe fn(
            MPI_File,
            *mut MPI_Offset,
            *mut MPI_Datatype,
            *mut MPI_Datatype,
            *mut c_char,
        ) -> c_int = MPI_File_get_view;
        let _: unsafe fn(MPI_File, MPI_Datatype, *mut MPI_Aint) -> c_int = MPI_File_get_type_extent;
        let _: unsafe fn(MPI_File, c_int) -> c_int = MPI_File_set_atomicity;
        let _: unsafe fn(MPI_File, *mut c_int) -> c_int = MPI_File_get_atomicity;
        let _: unsafe fn(MPI_File) -> c_int = MPI_File_sync;
        let _: unsafe fn(MPI_File, *mut MPI_Group) -> c_int = MPI_File_get_group;
        let _: unsafe fn(MPI_File, *mut MPI_Info) -> c_int = MPI_File_get_info;
        let _: unsafe fn(MPI_File, MPI_Info) -> c_int = MPI_File_set_info;
        let _: unsafe fn(MPI_File, *mut MPI_Errhandler) -> c_int = MPI_File_get_errhandler;
        let _: unsafe fn(MPI_File, MPI_Errhandler) -> c_int = MPI_File_set_errhandler;

        let _: neutral_ty!(f) = 0usize;
        let _: neutral_ty!(fp) = std::ptr::null_mut::<MPI_File>();
        let _: int_ty!(f) = std::ptr::null_mut::<c_void>();
        let _: int_ty!(fp) = std::ptr::null_mut::<*mut c_void>();
        let _: ptr_ty!(f) = std::ptr::null_mut::<c_void>();
        let _: ptr_ty!(fp) = std::ptr::null_mut::<*mut c_void>();
        assert_eq!(
            std::mem::size_of::<int_ty!(f)>(),
            std::mem::size_of::<MPI_File>(),
            "an MPICH `MPI_File` is a pointer, not a 32-bit handle"
        );
        // A ROMIO heap address above 4 GiB (the #11 review finding) survives the conversion.
        let big: usize = 0x7f12_3456_7890;
        assert_eq!(from_ptr(to_ptr(big)), big);
    }

    /// The MPICH-arm prologue and epilogue of `ho` and `hio`, with a fake library result: a
    /// handle is copied to the caller only when `rc == 0`, a pure out is never read, an in/out
    /// starts from the caller's handle.
    #[test]
    fn out_handles_are_written_back_only_on_success() {
        let mut caller: usize = 0x1234;
        let p: *mut usize = &mut caller;

        // hio: the slot is seeded from the caller's handle.
        let mut hio = unsafe { int_pre!(p, hio) };
        assert_eq!(hio.1, 0x1234);
        hio.1 = 7; // the library "wrote" a new handle
        let failed: c_int = 5;
        unsafe {
            int_post!(lib, hio, hio, failed);
        };
        assert_eq!(
            caller, 0x1234,
            "a failed hio call leaves the caller's handle"
        );
        let ok: c_int = 0;
        unsafe {
            int_post!(lib, hio, hio, ok);
        };
        assert_eq!(caller, 7, "a successful hio call writes the slot back");

        // ho: the slot starts at zero and the caller's memory is not read (a null pointer is fine
        // until the epilogue writes).
        let null: *mut usize = std::ptr::null_mut();
        let ho = int_pre!(null, ho);
        assert_eq!(ho.1, 0);
        let mut caller: usize = 0x5678;
        let p: *mut usize = &mut caller;
        let mut ho = int_pre!(p, ho);
        ho.1 = 9;
        unsafe {
            int_post!(lib, ho, ho, failed);
        };
        assert_eq!(
            caller, 0x5678,
            "a failed ho call leaves the caller's handle"
        );
        unsafe {
            int_post!(lib, ho, ho, ok);
        };
        assert_eq!(caller, 9, "a successful ho call writes the slot");

        // The other kinds are unchanged by the prologue and the epilogue.
        let h = int_pre!(caller, h);
        assert_eq!(h, 9);
        int_post!(lib, h, h, failed);
    }
}

// The mechanical remainder of the `ffi` surface (handles, scalars and plain pointers only),
// generated by `gen/gen_stubs.py`.
include!("generated_thunks.rs");
