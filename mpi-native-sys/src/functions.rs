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
    os::raw::{c_char, c_double, c_int},
    sync::OnceLock,
};

use crate::{
    detect::Family,
    loader::{loaded, Loaded},
    types::*,
};

#[inline]
fn to_int(h: usize) -> c_int {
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

fn resolve(lib: &Loaded, name: &str) -> usize {
    let c = CString::new(name).expect("no NUL in symbol names");
    match lib.sym(&c) {
        Some(p) => p as usize,
        None => panic!(
            "tenferro-mpi: the MPI library {} does not export {name}",
            lib.path
        ),
    }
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
    (ho) => { *mut usize };
    (hio) => { *mut usize };
    (cs) => { *const MPI_Status };
    (s) => { *mut MPI_Status };
    (v $t:ty) => { $t };
}
macro_rules! int_ty {
    (h) => { c_int };
    (ho) => { *mut c_int };
    (hio) => { *mut c_int };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
    (v $t:ty) => { $t };
}
macro_rules! ptr_ty {
    (h) => { *mut c_void };
    // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at the
    // same 8 bytes, so the caller's pointer goes to the library as it is.
    (ho) => { *mut *mut c_void };
    (hio) => { *mut *mut c_void };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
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
/// call succeeded (`rc == 0`), because a failed call may not have written it (#14).
macro_rules! int_post {
    ($a:ident, ho, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($a:ident, hio, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($a:ident, $k:ident, $rc:ident) => {};
}
macro_rules! int_conv {
    ($lib:ident, $a:ident, h) => {
        to_int($a)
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
    ($lib:ident, $a:ident, v) => {
        $a
    };
}
macro_rules! ptr_conv {
    ($lib:ident, $a:ident, h) => {
        to_ptr($a)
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
    ($lib:ident, $a:ident, v) => {
        $a
    };
}

/// A thunk whose arguments are handles (`h`), statuses (`s`, `cs`), plain values
/// (`v name: ty`) or single-handle out-pointers: `ho` (only written, e.g. `MPI_Comm_group`'s
/// `MPI_Group *`) and `hio` (passed in and written back, e.g. `MPI_Group_free`).
///
/// In the MPICH arm an out-pointer goes through a `c_int` slot that is copied to the caller
/// only when the call returns 0, so a failed call never changes the caller's handle and a pure
/// out is never read. The pointer families pass the caller's pointer through.
macro_rules! thunk {
    ($name:ident ( $( $k:ident $arg:ident $(: $ty:ty)? ),* ) -> $ret:ty) => {
        pub unsafe fn $name($( $arg: neutral_ty!($k $($ty)?) ),*) -> $ret {
            let lib = loaded();
            let csym = &stringify!($name)[..];
            match lib.family {
                Family::Mpich => {
                    type F = unsafe extern "C" fn($( int_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    $( #[allow(unused_mut)] let mut $arg = int_pre!($arg, $k); )*
                    let rc = f($( int_conv!(lib, $arg, $k) ),*);
                    $( int_post!($arg, $k, rc); )*
                    rc
                }
                Family::OpenMpi | Family::StandardAbi => {
                    type F = unsafe extern "C" fn($( ptr_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    f($( ptr_conv!(lib, $arg, $k) ),*)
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
/// the process at its first lookup, this panics with [`crate::UnsupportedMpiCall`] and counts
/// as a stub hit ([`crate::stub_hits`]), like a stub. When [`crate::loader::standalone`]
/// loaded the library itself there is no host to protect and this is the real call.
pub unsafe fn MPI_Abort(comm: MPI_Comm, errorcode: c_int) -> c_int {
    if crate::loader::host_owned() {
        crate::stub("MPI_Abort")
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

/// `MPI_Comm_get_parent(MPI_Comm *parent)`.
pub unsafe fn MPI_Comm_get_parent(parent: *mut MPI_Comm) -> c_int {
    let lib = loaded();
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_get_parent")));
            let mut slot: c_int = 0;
            let rc = f(&mut slot);
            *parent = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_get_parent")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(&mut slot);
            *parent = from_ptr(slot);
            rc
        }
    }
}

/// `MPI_Comm_dup(comm, MPI_Comm *newcomm)`. A standalone Rust host that gives a library its own
/// communicator needs it; the tenferro transport itself never calls it.
pub unsafe fn MPI_Comm_dup(comm: MPI_Comm, newcomm: *mut MPI_Comm) -> c_int {
    let lib = loaded();
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_dup")));
            let mut slot: c_int = 0;
            let rc = f(to_int(comm), &mut slot);
            *newcomm = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_dup")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(to_ptr(comm), &mut slot);
            *newcomm = from_ptr(slot);
            rc
        }
    }
}

/// `MPI_Comm_free(MPI_Comm *comm)`: reads the handle and writes back `MPI_COMM_NULL`.
pub unsafe fn MPI_Comm_free(comm: *mut MPI_Comm) -> c_int {
    let lib = loaded();
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_free")));
            let mut slot: c_int = to_int(*comm);
            let rc = f(&mut slot);
            *comm = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_free")));
            let mut slot: *mut c_void = to_ptr(*comm);
            let rc = f(&mut slot);
            *comm = from_ptr(slot);
            rc
        }
    }
}

/// `MPI_Comm_get_errhandler(comm, MPI_Errhandler *errhandler)`.
pub unsafe fn MPI_Comm_get_errhandler(comm: MPI_Comm, errhandler: *mut MPI_Errhandler) -> c_int {
    let lib = loaded();
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_get_errhandler")));
            let mut slot: c_int = 0;
            let rc = f(to_int(comm), &mut slot);
            *errhandler = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Comm_get_errhandler")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(to_ptr(comm), &mut slot);
            *errhandler = from_ptr(slot);
            rc
        }
    }
}

/// `MPI_Errhandler_free(MPI_Errhandler *errhandler)`: reads the handle, and writes back what
/// the library leaves (`MPI_ERRHANDLER_NULL`).
pub unsafe fn MPI_Errhandler_free(errhandler: *mut MPI_Errhandler) -> c_int {
    let lib = loaded();
    match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Errhandler_free")));
            let mut slot: c_int = to_int(*errhandler);
            let rc = f(&mut slot);
            *errhandler = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Errhandler_free")));
            let mut slot: *mut c_void = to_ptr(*errhandler);
            let rc = f(&mut slot);
            *errhandler = from_ptr(slot);
            rc
        }
    }
}

/// `MPI_Recv(buf, count, datatype, source, tag, comm, status)`: copies source, tag and error out
/// of the family's status layout so rsmpi-rt's field reads are defined.
pub unsafe fn MPI_Recv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                c_int,
                c_int,
                c_int,
                c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Recv")));
            f(
                buf,
                count,
                to_int(datatype),
                source,
                tag,
                to_int(comm),
                status_arg(lib, status),
            )
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                *mut c_void,
                c_int,
                c_int,
                *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Recv")));
            f(
                buf,
                count,
                to_ptr(datatype),
                source,
                tag,
                to_ptr(comm),
                status_arg(lib, status),
            )
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Mprobe(source, tag, comm, MPI_Message *message, MPI_Status *status)`.
pub unsafe fn MPI_Mprobe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mprobe")));
            let mut slot: c_int = 0;
            let rc = f(
                source,
                tag,
                to_int(comm),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mprobe")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(
                source,
                tag,
                to_ptr(comm),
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
    let lib = loaded();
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

/// `MPI_Mrecv(buf, count, datatype, MPI_Message *message, MPI_Status *status)`: the message
/// handle is in/out (the library sets it to `MPI_MESSAGE_NULL`).
pub unsafe fn MPI_Mrecv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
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
            int_post!(hio, hio, failed);
        };
        assert_eq!(
            caller, 0x1234,
            "a failed hio call leaves the caller's handle"
        );
        let ok: c_int = 0;
        unsafe {
            int_post!(hio, hio, ok);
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
            int_post!(ho, ho, failed);
        };
        assert_eq!(
            caller, 0x5678,
            "a failed ho call leaves the caller's handle"
        );
        unsafe {
            int_post!(ho, ho, ok);
        };
        assert_eq!(caller, 9, "a successful ho call writes the slot");

        // The other kinds are unchanged by the prologue and the epilogue.
        let h = int_pre!(caller, h);
        assert_eq!(h, 9);
        int_post!(h, h, failed);
    }
}

// The mechanical remainder of the `ffi` surface (handles, scalars and plain pointers only),
// generated by `gen/gen_stubs.py`.
include!("generated_thunks.rs");
