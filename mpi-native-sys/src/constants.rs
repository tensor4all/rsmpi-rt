//! The carried constant accessors. Each exists as `RSMPI_X()` and `RSMPI_X_fn()`, the two
//! spellings rsmpi-rt's `ffi` module uses. Values come from the identified family's table. The
//! accessors of the table's rows are generated with it (`const_table!` in `consts.rs`) and
//! re-exported here; this file holds the two aliases and the hand-written accessors.

use std::os::raw::{c_char, c_int};

use crate::{loader::loaded_for, types::*};

macro_rules! constant {
    ($plain:ident, $fnname:ident, $ty:ty, $field:ident) => {
        pub fn $plain() -> $ty {
            loaded_for(stringify!($plain)).consts.$field as $ty
        }
        pub fn $fnname() -> $ty {
            $plain()
        }
    };
}

pub(crate) use constant;

// The accessors of every row of the table in `consts.rs` (`const_table!`).
pub use crate::consts::accessors::*;

// Aliases: a second accessor pair that reads another row's field.
constant!(
    RSMPI_LONG_LONG,
    RSMPI_LONG_LONG_fn,
    MPI_Datatype,
    long_long_int
);
constant!(
    RSMPI_C_COMPLEX,
    RSMPI_C_COMPLEX_fn,
    MPI_Datatype,
    c_float_complex
);

/// `RSMPI_FLOAT_COMPLEX_fn`: the datatype `mpi-sys`'s `rsmpi.c` defines as
/// `RSMPI_FLOAT_COMPLEX = MPI_C_FLOAT_COMPLEX`, so it reads the `c_float_complex` row like
/// [`RSMPI_C_COMPLEX`]. Only the `_fn` spelling is on the `ffi` surface (`rsmpi-rt`'s
/// `Complex32` equivalence uses it), so there is no plain accessor.
pub fn RSMPI_FLOAT_COMPLEX_fn() -> MPI_Datatype {
    loaded_for("RSMPI_FLOAT_COMPLEX_fn").consts.c_float_complex as MPI_Datatype
}

/// `MPI_SUCCESS` is 0 in every family; this needs no library.
pub fn RSMPI_SUCCESS() -> c_int {
    crate::consts::SUCCESS
}
/// See [`RSMPI_SUCCESS`].
pub fn RSMPI_SUCCESS_fn() -> c_int {
    crate::consts::SUCCESS
}

/// The neutral `MPI_STATUS_IGNORE` is a null pointer; the thunks substitute the family's
/// own sentinel. It is the one pointer sentinel that stays neutral (the neutral `MPI_Status` is
/// converted at every call); `MPI_STATUSES_IGNORE` is the same null, see
/// [`RSMPI_STATUSES_IGNORE`].
pub fn RSMPI_STATUS_IGNORE() -> *mut MPI_Status {
    std::ptr::null_mut()
}
/// See [`RSMPI_STATUS_IGNORE`].
pub fn RSMPI_STATUS_IGNORE_fn() -> *mut MPI_Status {
    std::ptr::null_mut()
}

/// The neutral `MPI_STATUSES_IGNORE` is a null pointer too: `MPI_Waitall`, `MPI_Testall`,
/// `MPI_Waitsome` and `MPI_Testsome` hand the library its own sentinel for a null array (one
/// value for both sentinels in every family, `Consts::status_ignore`) and copy nothing out.
pub fn RSMPI_STATUSES_IGNORE() -> *mut MPI_Status {
    std::ptr::null_mut()
}
/// See [`RSMPI_STATUSES_IGNORE`].
pub fn RSMPI_STATUSES_IGNORE_fn() -> *mut MPI_Status {
    std::ptr::null_mut()
}

/// `MPI_BOTTOM`: the base address of absolute displacements (MPI-4.1 sections 2.5.6 and 5.1.12), a null
/// pointer in every family, so no library is needed. The maintainer's decision on
/// [#10](https://github.com/tensor4all/rsmpi-rt/issues/10#issuecomment-7423032734) is that the
/// pointer sentinels are the family's own values; this one is the same null everywhere. The
/// header lines, one per family:
/// - MPICH `v5.0.2`, `src/include/mpi.h.in` L546: `#define MPI_BOTTOM (void *)0`;
/// - Open MPI `v4.1.6`, `ompi/include/mpi.h.in` L525: `((void *) 0)`;
/// - the standard ABI, `mpi-forum/mpi-abi-stubs` `d224b2bf`, `mpi.h` L272: `((void*)0)`.
///
/// Hand-written rather than a `const_table!` row because it is a pointer accessor with no
/// per-family value to read; it is `Backing::Rust`.
pub fn RSMPI_BOTTOM() -> *mut std::ffi::c_void {
    std::ptr::null_mut::<std::ffi::c_void>()
}
/// See [`RSMPI_BOTTOM`].
pub fn RSMPI_BOTTOM_fn() -> *mut std::ffi::c_void {
    std::ptr::null_mut::<std::ffi::c_void>()
}

/// `MPI_ARGV_NULL`: the empty argument list of `MPI_Comm_spawn` (MPI-4.1 section 11.8.2: "In C this
/// constant is the same as NULL"), a null pointer in every family, so no library is needed and
/// the thunk passes it through. The header lines, one per family (read separately, nothing copied
/// between them):
/// - MPICH `v4.3.2`, `src/include/mpi.h.in` L552: `#define MPI_ARGV_NULL (char **)0` (`v5.0.2`
///   L558 agrees);
/// - Open MPI `v5.0.10`, `ompi/include/mpi.h.in` L558: `((char **) 0)` (`v4.1.6` L530 agrees);
/// - the standard ABI, `mpi-forum/mpi-abi-stubs` `d224b2bf`, `mpi.h` L277: `((char**)0)`.
///
/// Hand-written like [`RSMPI_BOTTOM`]: a pointer accessor with no per-family value to read; it is
/// `Backing::Rust`.
pub fn RSMPI_ARGV_NULL() -> *mut *mut c_char {
    std::ptr::null_mut()
}
/// See [`RSMPI_ARGV_NULL`].
pub fn RSMPI_ARGV_NULL_fn() -> *mut *mut c_char {
    std::ptr::null_mut()
}

/// `MPI_ARGVS_NULL`: no arguments for any command of `MPI_Comm_spawn_multiple` (MPI-4.1 section
/// 11.8.3: "likely to be `(char ***)0` in C"), a null pointer in every family. The header lines:
/// - MPICH `v4.3.2`, `src/include/mpi.h.in` L553: `#define MPI_ARGVS_NULL (char ***)0` (`v5.0.2`
///   L559 agrees);
/// - Open MPI `v5.0.10`, `ompi/include/mpi.h.in` L559: `((char ***) 0)` (`v4.1.6` L531 agrees);
/// - the standard ABI, `mpi-forum/mpi-abi-stubs` `d224b2bf`, `mpi.h` L278: `((char***)0)`.
pub fn RSMPI_ARGVS_NULL() -> *mut *mut *mut c_char {
    std::ptr::null_mut()
}
/// See [`RSMPI_ARGVS_NULL`].
pub fn RSMPI_ARGVS_NULL_fn() -> *mut *mut *mut c_char {
    std::ptr::null_mut()
}

/// `MPI_ERRCODES_IGNORE`: "an application may pass `MPI_ERRCODES_IGNORE` if it is not interested
/// in the error codes" (MPI-4.1 section 11.8.2), a null pointer in every family. The header lines:
/// - MPICH `v4.3.2`, `src/include/mpi.h.in` L548: `#define MPI_ERRCODES_IGNORE (int *)0` (`v5.0.2`
///   L554 agrees);
/// - Open MPI `v5.0.10`, `ompi/include/mpi.h.in` L560: `((int *) 0)` (`v4.1.6` L532 agrees);
/// - the standard ABI, `mpi-forum/mpi-abi-stubs` `d224b2bf`, `mpi.h` L279: `((int*)0)`.
///
/// Unlike the status sentinels, the thunks substitute nothing for it: the neutral value and the
/// family's value are the same null.
pub fn RSMPI_ERRCODES_IGNORE() -> *mut c_int {
    std::ptr::null_mut()
}
/// See [`RSMPI_ERRCODES_IGNORE`].
pub fn RSMPI_ERRCODES_IGNORE_fn() -> *mut c_int {
    std::ptr::null_mut()
}

/// `MPI_IN_PLACE`: the identified family's own value (`(void *) -1` in MPICH, `1` in Open MPI
/// and the standard ABI), read once like a handle. The thunks pass it through.
pub fn RSMPI_IN_PLACE() -> *mut std::ffi::c_void {
    loaded_for("RSMPI_IN_PLACE").consts.in_place as *mut std::ffi::c_void
}
/// See [`RSMPI_IN_PLACE`].
pub fn RSMPI_IN_PLACE_fn() -> *mut std::ffi::c_void {
    RSMPI_IN_PLACE()
}

/// `MPI_UNWEIGHTED`: the family's own value (`2` in Open MPI, `10` in the standard ABI, and
/// the contents of MPICH's exported variable of that name).
pub fn RSMPI_UNWEIGHTED() -> *mut c_int {
    loaded_for("RSMPI_UNWEIGHTED").consts.unweighted as *mut c_int
}
/// See [`RSMPI_UNWEIGHTED`].
pub fn RSMPI_UNWEIGHTED_fn() -> *mut c_int {
    RSMPI_UNWEIGHTED()
}

/// `MPI_WEIGHTS_EMPTY`: the family's own value (`3` in Open MPI, `11` in the standard ABI, and
/// the contents of MPICH's exported variable of that name).
pub fn RSMPI_WEIGHTS_EMPTY() -> *mut c_int {
    loaded_for("RSMPI_WEIGHTS_EMPTY").consts.weights_empty as *mut c_int
}
/// See [`RSMPI_WEIGHTS_EMPTY`].
pub fn RSMPI_WEIGHTS_EMPTY_fn() -> *mut c_int {
    RSMPI_WEIGHTS_EMPTY()
}

/// Upper bound over the families (Open MPI 64, MPICH and the standard ABI 128).
pub const MPI_MAX_OBJECT_NAME: usize = 128;
/// See [`MPI_MAX_OBJECT_NAME`].
pub const RSMPI_MAX_OBJECT_NAME: usize = MPI_MAX_OBJECT_NAME;

/// Upper bound over the families of the longest info key: MPICH 255 (`mpi.h.in` and `mpio.h.in`
/// at `v4.3.2`), the standard ABI 256 (`mpi-abi-stubs` `d224b2bf`), Open MPI's default 36 (a
/// configure option, `OPAL_MAX_INFO_KEY` in `mpi.h.in` at `v5.0.10`). Like the real constant it
/// is the length without the terminating NUL: a buffer takes `RSMPI_MAX_INFO_KEY + 1` bytes.
/// This is not the loaded library's own value (on the `mpi-sys-backend` the name is that); a key
/// longer than the loaded library's bound still fails at the call, like for
/// [`MPI_MAX_OBJECT_NAME`].
pub const MPI_MAX_INFO_KEY: usize = 256;
/// See [`MPI_MAX_INFO_KEY`].
pub const RSMPI_MAX_INFO_KEY: usize = MPI_MAX_INFO_KEY;

/// Upper bound over the families of the longest data representation name: MPICH 128
/// (`mpio.h.in` at `v4.3.2`), the standard ABI 128 (`mpi-abi-stubs` `d224b2bf`), Open MPI's
/// default 128 (a configure option, `OPAL_MAX_DATAREP_STRING` in `mpi.h.in` at `v5.0.10`).
/// Without the terminating NUL, like [`MPI_MAX_INFO_KEY`]; and like it an upper bound, not the
/// loaded library's own value (which the `mpi-sys-backend` name is).
pub const MPI_MAX_DATAREP_STRING: usize = 128;
/// See [`MPI_MAX_DATAREP_STRING`].
pub const RSMPI_MAX_DATAREP_STRING: usize = MPI_MAX_DATAREP_STRING;

/// `RSMPI_Wtime`.
pub unsafe fn RSMPI_Wtime() -> std::os::raw::c_double {
    crate::functions::MPI_Wtime()
}
/// `RSMPI_Wtick`.
pub unsafe fn RSMPI_Wtick() -> std::os::raw::c_double {
    crate::functions::MPI_Wtick()
}
