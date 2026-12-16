//! Per-family predefined constants (docs/design/mpi-native-abi.md §2 and §4).
//!
//! MPICH ABI and standard ABI: integer literals from the family's `mpi.h`. Open MPI: the
//! **addresses** of exported `ompi_*` data symbols, read once. Each row of the table names its
//! sources, one per family (the `cite:` entry, shown as `Sources:` in the rustdoc of the field).
//!
//! The pointer sentinels `MPI_IN_PLACE`, `MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` are the family's
//! own values too. `MPI_STATUS_IGNORE` is the neutral null for callers; `status_ignore` is the
//! value the thunks substitute.
//!
//! MPICH's `configure` writes the size of many datatypes into the handle (`0x4c00<size><index>`),
//! and `MPI_DATATYPE_NULL` when the size is 0 or unknown (`PAC_SET_MPI_TYPE` in
//! `confdb/aclocal_datatype.m4`). The MPICH table pins the values of an LP64 Linux build with
//! default-kind `gfortran`; the pair types and `MPI_CHAR`, `MPI_BYTE`, `MPI_PACKED`,
//! `MPI_SIGNED_CHAR` and the fixed-width integers are the same in every build.
//!
//! # Support floor
//!
//! The MPICH table supports MPICH-ABI libraries (MPICH, Intel MPI, MVAPICH, ...) configured like
//! that: LP64 Linux, 4-byte default `INTEGER`/`REAL`, Fortran bindings present, and the platform's
//! `long double` and 4-byte `wchar_t`. Another configuration is not supported, and this is an
//! assumption, not something rsmpi-rt verifies: there is no load-time check. On such a library an
//! accessor can return a handle it does not have, and the failure is an MPI error (or an abort
//! under the default error handler) at the call that uses the handle. [`Consts::datatype_sizes`]
//! gives the expected `MPI_Type_size` of every carried datatype for anyone who wants to check.
//!
//! # Lanes that do not exercise these constants
//!
//! CI runs the constants on MPICH and Open MPI only, on the images and versions that the
//! `Native backend` workflow (`.github/workflows/native.yml`) describes, which is the one place
//! that does. The standard-ABI values are checked against the `mpi-abi-stubs` header and no lane
//! executes them; Intel MPI (same family as MPICH, same exposure) has no lane. The long-double
//! and complex-long-double types and `MPI_LONG_DOUBLE_INT` are checked for name and size
//! everywhere, and by reductions on Linux/x86-64 only (the `all_reduce_long_double` scenario
//! encodes the x87 layout of that target).

use std::os::raw::c_int;

use crate::detect::Family;

/// Emits one accessor pair for a row, through `constants::constant!`; an `[explicit]` row emits
/// nothing (its accessor is hand-written in `constants.rs`, or it has none).
macro_rules! const_accessor {
    ($field:ident; explicit) => {};
    ($field:ident; $plain:ident, $fnname:ident -> $ty:ty) => {
        crate::constants::constant!($plain, $fnname, $ty, $field);
    };
}

/// The accessor names of a row, for `CONST_ROWS`.
#[cfg(test)]
macro_rules! const_names {
    (explicit) => {
        &[]
    };
    ($plain:ident, $fnname:ident -> $ty:ty) => {
        &[stringify!($plain), stringify!($fnname)]
    };
}

/// The citations shared by groups of rows: one text per group, each in the format `MPICH: …;
/// Open MPI: …; standard ABI: …`. A row-specific citation is a string literal in the row.
macro_rules! sources {
    (headers) => {
        "MPICH: `pmodels/mpich` `src/include/mpi.h.in` at v5.0.2; Intel MPI 2021.19 headers; \
         Open MPI: v4.1.6 `ompi/include/mpi.h.in` and binary; \
         standard ABI: `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h`"
    };
    (error_classes) => {
        concat!(
            sources!(headers),
            "; MPICH error classes also checked at `v4.2.3`: identical"
        )
    };
    (mpi_io) => {
        "MPICH: ROMIO `src/mpi/romio/include/mpio.h.in` at tag `v4.3.2` (`pmodels/mpich`, \
         L85-L107): literals, not configure-dependent; \
         Open MPI: `open-mpi/ompi` tag `v5.0.10`, `ompi/include/mpi.h.in` (L588-L602): literals, \
         the same as MPICH's ROMIO; \
         standard ABI: `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` (L302-L310, L407-L413); the \
         same values as `src/binding/abi/mpi_abi.h` at MPICH tag `v5.0.0`"
    };
    (rma_windows) => {
        "MPICH: `pmodels/mpich` `src/include/mpi.h.in` at tag `v4.3.2` (`MPI_WIN_NULL` L268, \
         the attribute keys L357-L361, flavors L510-L513, models L518-L519, lock types L566-L567, \
         assertions L602-L606; `v4.2.0` L244, L333-L337, L481-L484, L489-L490, L533-L534, \
         L569-L573 agrees): literals; \
         Open MPI: `open-mpi/ompi` tag `v5.0.10`, `ompi/include/mpi.h.in` (assertions L610-L614, \
         lock types L616-L617, flavors L619-L622, models L624-L625, the attribute keys are the \
         enumerators `MPI_WIN_BASE` to `MPI_WIN_MODEL` of the unnamed enum at L634-L649, after \
         `MPI_TAG_UB` to `MPI_UNIVERSE_SIZE`, so their values are the ordinals 7 to 11; \
         `MPI_WIN_NULL` L921 is `&ompi_mpi_win_null`); tag `v4.1.6` L580-L584, L586-L587, \
         L589-L592, L594-L595, L604-L619 and L883 agrees; \
         standard ABI: `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` (`MPI_WIN_NULL` L74, \
         assertions L313-L317, lock types L393-L394, flavors L397-L400, models L403-L404, \
         attribute keys L430-L434)"
    };
    (rma_ops) => {
        "MPICH: `pmodels/mpich` `src/include/mpi.h.in` at tag `v4.3.2` (`MPI_REPLACE` L297 and \
         `MPI_NO_OP` L298: literals; `v4.2.0` L273-L274 agrees); \
         Open MPI: `open-mpi/ompi` tag `v5.0.10`, `ompi/include/mpi.h.in` (L1227-L1228: \
         `&ompi_mpi_op_replace` and `&ompi_mpi_op_no_op`, defined unconditionally in \
         `ompi/op/op.c` L98 and L100); tag `v4.1.6` L1182-L1183 and `op.c` L92 and L94 agree; \
         standard ABI: `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` (L61-L62)"
    };
    (pointer_sentinels) => {
        "MPICH: 4.3.2 `src/include/mpi.h.in` (`(void *) -1`; `extern int * const` variables, \
         whose **contents** are read, see [`Consts::unweighted`]); \
         Open MPI: 5.0.10 `ompi/include/mpi.h.in` (`1`, `2`, `3`); \
         standard ABI: the standard ABI header (`1`, `10`, `11`)"
    };
    (status_layout) => {
        "MPICH: `v4.3.2` `src/include/mpi.h.in` L378-384 (`v4.2.0` L425-431 agrees); \
         Open MPI: `v5.0.10` `ompi/include/mpi.h.in` L455-467 (`v4.1.6` L441-453 agrees); \
         standard ABI: Header only, no lane. `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` L40-45"
    };
}

/// The constant table: one row per constant. A row names the `Consts` field and its type, the
/// accessor pair `RSMPI_X`/`RSMPI_X_fn` with the accessor's type (or `[explicit]`: the accessor is
/// hand-written in `constants.rs`, or there is none), the value in each family, and the sources
/// of those values. The macro emits `Consts`, `Consts::for_family` (the three arms), the
/// accessors (`accessors`, re-exported by `constants.rs`) and, for tests, `CONST_ROWS`.
///
/// Rows are in the order of the `Consts` fields: `for_family` evaluates the fields in this order,
/// so the Open MPI `addr` calls, and the symbol the loader reports first when one is missing,
/// follow it. `addr` is the identifier the rows use for the symbol resolver.
macro_rules! const_table {
    ($addr:ident; $(
        $(#[doc = $doc:literal])*
        $field:ident : $fty:ty [ $($acc:tt)* ] {
            mpich: $mpich:expr, ompi: $ompi:expr, abi: $abi:expr, cite: $cite:expr $(,)?
        }
    )*) => {
        /// The constants the carried function set and rsmpi-rt's communicator path read.
        #[derive(Clone, Debug)]
        pub struct Consts {
            $(
                $(#[doc = $doc])*
                #[doc = ""]
                #[doc = concat!("Sources: ", $cite, ".")]
                pub $field: $fty,
            )*
        }

        impl Consts {
            /// The table of `family`. `addr` resolves an exported data symbol to its address; it
            /// is called only for [`Family::OpenMpi`].
            pub fn for_family(family: Family, mut $addr: impl FnMut(&str) -> usize) -> Consts {
                match family {
                    Family::Mpich => Consts { $( $field: $mpich, )* },
                    Family::StandardAbi => Consts { $( $field: $abi, )* },
                    Family::OpenMpi => Consts { $( $field: $ompi, )* },
                }
            }
        }

        /// The accessors of the rows, re-exported by `constants.rs`.
        pub(crate) mod accessors {
            // The glob gives the rows' `c_int`; a named import would change how rustdoc spells it
            // in the signature of the accessors (the public API dump is identical with the glob).
            #[allow(unused_imports)]
            use super::*;

            #[allow(unused_imports)]
            use crate::{loader::loaded_for, types::*};

            $( const_accessor!($field; $($acc)*); )*
        }

        /// `(field, accessor names, sources)` of every row.
        #[cfg(test)]
        pub(crate) const CONST_ROWS: &[(&str, &[&str], &str)] = &[
            $( (stringify!($field), const_names!($($acc)*), $cite), )*
        ];
    };
}

const_table! { addr;
    comm_world: usize [RSMPI_COMM_WORLD, RSMPI_COMM_WORLD_fn -> MPI_Comm] {
        mpich: 0x4400_0000, ompi: addr("ompi_mpi_comm_world"), abi: 0x101,
        cite: sources!(headers),
    }
    comm_self: usize [RSMPI_COMM_SELF, RSMPI_COMM_SELF_fn -> MPI_Comm] {
        mpich: 0x4400_0001, ompi: addr("ompi_mpi_comm_self"), abi: 0x102,
        cite: sources!(headers),
    }
    comm_null: usize [RSMPI_COMM_NULL, RSMPI_COMM_NULL_fn -> MPI_Comm] {
        mpich: 0x0400_0000, ompi: addr("ompi_mpi_comm_null"), abi: 0x100,
        cite: sources!(headers),
    }
    datatype_null: usize [RSMPI_DATATYPE_NULL, RSMPI_DATATYPE_NULL_fn -> MPI_Datatype] {
        mpich: 0x0c00_0000, ompi: addr("ompi_mpi_datatype_null"), abi: 0x200,
        cite: sources!(headers),
    }
    info_null: usize [RSMPI_INFO_NULL, RSMPI_INFO_NULL_fn -> MPI_Info] {
        mpich: 0x1c00_0000, ompi: addr("ompi_mpi_info_null"), abi: 0x130,
        cite: sources!(headers),
    }
    /// `MPI_INFO_ENV`, the predefined info object that describes the launch environment. The set
    /// of keys it holds is implementation-defined; it is not freed (it is a predefined object).
    info_env: usize [RSMPI_INFO_ENV, RSMPI_INFO_ENV_fn -> MPI_Info] {
        mpich: 0x5c00_0001, ompi: addr("ompi_mpi_info_env"), abi: 0x131,
        cite: sources!(headers),
    }
    message_null: usize [RSMPI_MESSAGE_NULL, RSMPI_MESSAGE_NULL_fn -> MPI_Message] {
        mpich: 0x2c00_0000, ompi: addr("ompi_message_null"), abi: 0x128,
        cite: sources!(headers),
    }
    message_no_proc: usize [RSMPI_MESSAGE_NO_PROC, RSMPI_MESSAGE_NO_PROC_fn -> MPI_Message] {
        mpich: 0x6c00_0000, ompi: addr("ompi_message_no_proc"), abi: 0x129,
        cite: sources!(headers),
    }
    request_null: usize [RSMPI_REQUEST_NULL, RSMPI_REQUEST_NULL_fn -> MPI_Request] {
        mpich: 0x2c00_0000, ompi: addr("ompi_request_null"), abi: 0x180,
        cite: sources!(headers),
    }
    group_null: usize [RSMPI_GROUP_NULL, RSMPI_GROUP_NULL_fn -> MPI_Group] {
        mpich: 0x0800_0000, ompi: addr("ompi_mpi_group_null"), abi: 0x108,
        cite: sources!(headers),
    }
    group_empty: usize [RSMPI_GROUP_EMPTY, RSMPI_GROUP_EMPTY_fn -> MPI_Group] {
        mpich: 0x4800_0000, ompi: addr("ompi_mpi_group_empty"), abi: 0x109,
        cite: sources!(headers),
    }
    /// `MPI_ERRHANDLER_NULL`, what `MPI_Errhandler_free` leaves in the handle it frees.
    errhandler_null: usize [RSMPI_ERRHANDLER_NULL, RSMPI_ERRHANDLER_NULL_fn -> MPI_Errhandler] {
        mpich: 0x1400_0000, ompi: addr("ompi_mpi_errhandler_null"), abi: 0x140,
        cite: sources!(headers),
    }
    errors_are_fatal: usize [RSMPI_ERRORS_ARE_FATAL, RSMPI_ERRORS_ARE_FATAL_fn -> MPI_Errhandler] {
        mpich: 0x5400_0000, ompi: addr("ompi_mpi_errors_are_fatal"), abi: 0x141,
        cite: sources!(headers),
    }
    errors_return: usize [RSMPI_ERRORS_RETURN, RSMPI_ERRORS_RETURN_fn -> MPI_Errhandler] {
        mpich: 0x5400_0001, ompi: addr("ompi_mpi_errors_return"), abi: 0x143,
        cite: sources!(headers),
    }
    /// `MPI_FILE_NULL`. `MPI_File` is a pointer in every family: MPICH and the standard ABI use a
    /// literal (0 and 0x118), Open MPI the address of `ompi_mpi_file_null`.
    file_null: usize [RSMPI_FILE_NULL, RSMPI_FILE_NULL_fn -> MPI_File] {
        // ROMIO's `MPI_FILE_NULL` is `((MPI_File)0)`.
        mpich: 0,
        // `MPI_FILE_NULL` is `&ompi_mpi_file_null`, defined unconditionally in
        // `ompi/file/file.c` (tags `v4.1.6` L48 and `v5.0.10` L50), so the eager lookup
        // is safe.
        ompi: addr("ompi_mpi_file_null"),
        // `((MPI_File)0x00000118)` in `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` (L77).
        abi: 0x118,
        cite: "MPICH: ROMIO `src/mpi/romio/include/mpio.h.in` at tag `v4.3.2` (`pmodels/mpich`, \
               L85-L107): literals, not configure-dependent. `MPI_FILE_NULL` is `((MPI_File)0)` \
               there (L101); Open MPI: \
               `MPI_FILE_NULL` is `&ompi_mpi_file_null`, defined unconditionally in \
               `ompi/file/file.c` (tags `v4.1.6` L48 and `v5.0.10` L50), so the eager lookup \
               is safe; standard ABI: `((MPI_File)0x00000118)` in `mpi-forum/mpi-abi-stubs` \
               `d224b2bf` `mpi.h` (L77)",
    }
    /// `MPI_STATUS_IGNORE` and `MPI_STATUSES_IGNORE` as the family's C library expects them
    /// (address value): both sentinels have one value in every family, so one field serves both.
    /// MPICH `v4.3.2` `mpi.h.in` L546-547 (`(MPI_Status *)1` twice), Open MPI `v5.0.10` `mpi.h.in`
    /// L934-935 (null twice), standard ABI `d224b2bf` `mpi.h` L280-281 (null twice).
    status_ignore: usize [explicit] {
        // `(MPI_Status *)1`: MPICH `v4.3.2` `src/include/mpi.h.in` L546-547.
        mpich: 1,
        // `((MPI_Status *) 0)`: Open MPI `v5.0.10` `ompi/include/mpi.h.in` L934-935.
        ompi: 0,
        // `((MPI_Status*)0)`: header only, no lane. `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h`
        // L280-281.
        abi: 0,
        cite: "MPICH: `(MPI_Status *)1`: MPICH `v4.3.2` `src/include/mpi.h.in` L546-547; Open MPI: \
               `((MPI_Status *) 0)`: Open MPI `v5.0.10` `ompi/include/mpi.h.in` L934-935; \
               standard ABI: \
               `((MPI_Status*)0)`: header only, no lane. `mpi-forum/mpi-abi-stubs` `d224b2bf` \
               `mpi.h` L280-281",
    }
    /// `MPI_IN_PLACE` as the family's C library expects it (pointer value).
    in_place: usize [explicit] {
        mpich: usize::MAX, ompi: 1, abi: 1,
        cite: sources!(pointer_sentinels),
    }
    /// `MPI_UNWEIGHTED` (pointer value). MPICH exports it as an `int * const` variable, so
    /// [`Consts::for_family`] leaves it 0 for MPICH and the loader fills in the variable's
    /// contents (`Consts::resolve_variable_contents`).
    unweighted: usize [explicit] {
        mpich: 0, ompi: 2, abi: 10,
        cite: sources!(pointer_sentinels),
    }
    /// `MPI_WEIGHTS_EMPTY` (pointer value; see [`Consts::unweighted`]).
    weights_empty: usize [explicit] {
        mpich: 0, ompi: 3, abi: 11,
        cite: sources!(pointer_sentinels),
    }
    any_source: c_int [RSMPI_ANY_SOURCE, RSMPI_ANY_SOURCE_fn -> c_int] {
        mpich: -2, ompi: -1, abi: -1,
        cite: sources!(headers),
    }
    any_tag: c_int [RSMPI_ANY_TAG, RSMPI_ANY_TAG_fn -> c_int] {
        mpich: -1, ompi: -1, abi: -2,
        cite: sources!(headers),
    }
    proc_null: c_int [RSMPI_PROC_NULL, RSMPI_PROC_NULL_fn -> c_int] {
        mpich: -1, ompi: -2, abi: -3,
        cite: sources!(headers),
    }
    /// `MPI_ROOT`: the `root` argument of the process that sends in an inter-communicator
    /// collective (MPI-4.1 section 6.2.3). MPICH `v4.3.2` `src/include/mpi.h.in` L537
    /// `#define MPI_ROOT (-3)`; Open MPI `v5.0.10` `ompi/include/mpi.h.in` L536
    /// `#define MPI_ROOT -4`; standard ABI `d224b2bf` `mpi.h` L327 `MPI_ROOT = -4`. All three
    /// are integer literals, no family defines it as an expression.
    root: c_int [RSMPI_ROOT, RSMPI_ROOT_fn -> c_int] {
        // MPICH `v4.3.2` `mpi.h.in` L537: `MPI_ROOT (-3)`.
        mpich: -3,
        // Open MPI `v5.0.10` `ompi/include/mpi.h.in` L536: `MPI_ROOT -4`.
        ompi: -4,
        // Standard ABI `d224b2bf` `mpi.h` L327: `MPI_ROOT = -4`.
        abi: -4,
        cite: "MPICH: `v4.3.2` `src/include/mpi.h.in` L537 `#define MPI_ROOT (-3)`; Open MPI: \
               `v5.0.10` `ompi/include/mpi.h.in` L536 `#define MPI_ROOT -4`; standard ABI: \
               `d224b2bf` `mpi.h` L327 `MPI_ROOT = -4`",
    }
    undefined: c_int [RSMPI_UNDEFINED, RSMPI_UNDEFINED_fn -> c_int] {
        mpich: -32766, ompi: -32766, abi: -32766,
        cite: sources!(headers),
    }
    thread_single: c_int [RSMPI_THREAD_SINGLE, RSMPI_THREAD_SINGLE_fn -> c_int] {
        mpich: 0, ompi: 0, abi: 0,
        cite: sources!(headers),
    }
    thread_funneled: c_int [RSMPI_THREAD_FUNNELED, RSMPI_THREAD_FUNNELED_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 1024,
        cite: sources!(headers),
    }
    thread_serialized: c_int [RSMPI_THREAD_SERIALIZED, RSMPI_THREAD_SERIALIZED_fn -> c_int] {
        mpich: 2, ompi: 2, abi: 2048,
        cite: sources!(headers),
    }
    thread_multiple: c_int [RSMPI_THREAD_MULTIPLE, RSMPI_THREAD_MULTIPLE_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 4096,
        cite: sources!(headers),
    }
    tag_ub: c_int [RSMPI_TAG_UB, RSMPI_TAG_UB_fn -> c_int] {
        mpich: 0x6440_0001,
        // Attribute keys are the enum order of `mpi.h.in`: TAG_UB, HOST, IO,
        // WTIME_IS_GLOBAL, APPNUM, LASTUSEDCODE, UNIVERSE_SIZE.
        ompi: 0,
        abi: 501,
        cite: sources!(headers),
    }
    appnum: c_int [RSMPI_APPNUM, RSMPI_APPNUM_fn -> c_int] {
        mpich: 0x6440_000d, ompi: 4, abi: 505,
        cite: sources!(headers),
    }
    universe_size: c_int [RSMPI_UNIVERSE_SIZE, RSMPI_UNIVERSE_SIZE_fn -> c_int] {
        mpich: 0x6440_0009, ompi: 6, abi: 507,
        cite: sources!(headers),
    }
    // File access modes and `MPI_SEEK_*` (MPI-IO).
    mode_create: c_int [RSMPI_MODE_CREATE, RSMPI_MODE_CREATE_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 2,
        cite: sources!(mpi_io),
    }
    mode_rdonly: c_int [RSMPI_MODE_RDONLY, RSMPI_MODE_RDONLY_fn -> c_int] {
        mpich: 2, ompi: 2, abi: 16,
        cite: sources!(mpi_io),
    }
    mode_rdwr: c_int [RSMPI_MODE_RDWR, RSMPI_MODE_RDWR_fn -> c_int] {
        mpich: 8, ompi: 8, abi: 32,
        cite: sources!(mpi_io),
    }
    mode_excl: c_int [RSMPI_MODE_EXCL, RSMPI_MODE_EXCL_fn -> c_int] {
        mpich: 64, ompi: 64, abi: 8,
        cite: sources!(mpi_io),
    }
    mode_delete_on_close: c_int [RSMPI_MODE_DELETE_ON_CLOSE, RSMPI_MODE_DELETE_ON_CLOSE_fn -> c_int] {
        mpich: 16, ompi: 16, abi: 4,
        cite: sources!(mpi_io),
    }
    mode_append: c_int [RSMPI_MODE_APPEND, RSMPI_MODE_APPEND_fn -> c_int] {
        mpich: 128, ompi: 128, abi: 1,
        cite: sources!(mpi_io),
    }
    mode_wronly: c_int [RSMPI_MODE_WRONLY, RSMPI_MODE_WRONLY_fn -> c_int] {
        mpich: 4, ompi: 4, abi: 256,
        cite: sources!(mpi_io),
    }
    mode_unique_open: c_int [RSMPI_MODE_UNIQUE_OPEN, RSMPI_MODE_UNIQUE_OPEN_fn -> c_int] {
        mpich: 32, ompi: 32, abi: 128,
        cite: sources!(mpi_io),
    }
    mode_sequential: c_int [RSMPI_MODE_SEQUENTIAL, RSMPI_MODE_SEQUENTIAL_fn -> c_int] {
        mpich: 256, ompi: 256, abi: 64,
        cite: sources!(mpi_io),
    }
    // `MPI_DISPLACEMENT_CURRENT` is an `MPI_Offset`: a literal in MPICH's ROMIO and Open MPI, `-1`
    // in the standard ABI header.
    displacement_current: i64 [RSMPI_DISPLACEMENT_CURRENT, RSMPI_DISPLACEMENT_CURRENT_fn -> MPI_Offset] {
        mpich: -54_278_278, ompi: -54_278_278, abi: -1,
        cite: sources!(mpi_io),
    }
    seek_set: c_int [RSMPI_SEEK_SET, RSMPI_SEEK_SET_fn -> c_int] {
        mpich: 600, ompi: 600, abi: 403,
        cite: sources!(mpi_io),
    }
    seek_cur: c_int [RSMPI_SEEK_CUR, RSMPI_SEEK_CUR_fn -> c_int] {
        mpich: 602, ompi: 602, abi: 401,
        cite: sources!(mpi_io),
    }
    seek_end: c_int [RSMPI_SEEK_END, RSMPI_SEEK_END_fn -> c_int] {
        mpich: 604, ompi: 604, abi: 402,
        cite: sources!(mpi_io),
    }
    /// `MPI_WIN_NULL`, what `MPI_Win_free` leaves in the handle it frees. `MPI_Win` is an `int`
    /// in MPICH and a pointer elsewhere: MPICH and the standard ABI use a literal, Open MPI the
    /// address of `ompi_mpi_win_null`.
    win_null: usize [RSMPI_WIN_NULL, RSMPI_WIN_NULL_fn -> MPI_Win] {
        mpich: 0x2000_0000,
        // `MPI_WIN_NULL` is `&ompi_mpi_win_null`, defined unconditionally in `ompi/win/win.c`
        // (tags `v4.1.6` L49 and `v5.0.10` L52), so the eager lookup is safe.
        ompi: addr("ompi_mpi_win_null"),
        abi: 0x110,
        cite: sources!(rma_windows),
    }
    // The window attribute keys (`int` keyvals). MPICH and the standard ABI give them literals,
    // Open MPI the ordinal of an enumerator: TAG_UB, HOST, IO, WTIME_IS_GLOBAL, APPNUM,
    // LASTUSEDCODE, UNIVERSE_SIZE, then WIN_BASE, WIN_SIZE, WIN_DISP_UNIT, WIN_CREATE_FLAVOR and
    // WIN_MODEL.
    win_base: c_int [RSMPI_WIN_BASE, RSMPI_WIN_BASE_fn -> c_int] {
        mpich: 0x6600_0001, ompi: 7, abi: 601,
        cite: sources!(rma_windows),
    }
    win_size: c_int [RSMPI_WIN_SIZE, RSMPI_WIN_SIZE_fn -> c_int] {
        mpich: 0x6600_0003, ompi: 8, abi: 603,
        cite: sources!(rma_windows),
    }
    win_disp_unit: c_int [RSMPI_WIN_DISP_UNIT, RSMPI_WIN_DISP_UNIT_fn -> c_int] {
        mpich: 0x6600_0005, ompi: 9, abi: 602,
        cite: sources!(rma_windows),
    }
    win_create_flavor: c_int [RSMPI_WIN_CREATE_FLAVOR, RSMPI_WIN_CREATE_FLAVOR_fn -> c_int] {
        mpich: 0x6600_0007, ompi: 10, abi: 604,
        cite: sources!(rma_windows),
    }
    win_model: c_int [RSMPI_WIN_MODEL, RSMPI_WIN_MODEL_fn -> c_int] {
        mpich: 0x6600_0009, ompi: 11, abi: 605,
        cite: sources!(rma_windows),
    }
    win_flavor_create: c_int [RSMPI_WIN_FLAVOR_CREATE, RSMPI_WIN_FLAVOR_CREATE_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 311,
        cite: sources!(rma_windows),
    }
    win_flavor_allocate: c_int [RSMPI_WIN_FLAVOR_ALLOCATE, RSMPI_WIN_FLAVOR_ALLOCATE_fn -> c_int] {
        mpich: 2, ompi: 2, abi: 312,
        cite: sources!(rma_windows),
    }
    win_flavor_dynamic: c_int [RSMPI_WIN_FLAVOR_DYNAMIC, RSMPI_WIN_FLAVOR_DYNAMIC_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 313,
        cite: sources!(rma_windows),
    }
    win_flavor_shared: c_int [RSMPI_WIN_FLAVOR_SHARED, RSMPI_WIN_FLAVOR_SHARED_fn -> c_int] {
        mpich: 4, ompi: 4, abi: 314,
        cite: sources!(rma_windows),
    }
    // The memory models: MPICH numbers SEPARATE 1 and UNIFIED 2, Open MPI UNIFIED 0 and SEPARATE
    // 1, the standard ABI UNIFIED 321 and SEPARATE 322.
    win_separate: c_int [RSMPI_WIN_SEPARATE, RSMPI_WIN_SEPARATE_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 322,
        cite: sources!(rma_windows),
    }
    win_unified: c_int [RSMPI_WIN_UNIFIED, RSMPI_WIN_UNIFIED_fn -> c_int] {
        mpich: 2, ompi: 0, abi: 321,
        cite: sources!(rma_windows),
    }
    // The assertions of `MPI_Win_fence`, `_post`, `_start` and `_lock`: single bits, OR-ed
    // together. The three families number them differently.
    win_mode_nocheck: c_int [RSMPI_MODE_NOCHECK, RSMPI_MODE_NOCHECK_fn -> c_int] {
        mpich: 1024, ompi: 1, abi: 1024,
        cite: sources!(rma_windows),
    }
    win_mode_nostore: c_int [RSMPI_MODE_NOSTORE, RSMPI_MODE_NOSTORE_fn -> c_int] {
        mpich: 2048, ompi: 8, abi: 8192,
        cite: sources!(rma_windows),
    }
    win_mode_noput: c_int [RSMPI_MODE_NOPUT, RSMPI_MODE_NOPUT_fn -> c_int] {
        mpich: 4096, ompi: 4, abi: 4096,
        cite: sources!(rma_windows),
    }
    win_mode_noprecede: c_int [RSMPI_MODE_NOPRECEDE, RSMPI_MODE_NOPRECEDE_fn -> c_int] {
        mpich: 8192, ompi: 2, abi: 2048,
        cite: sources!(rma_windows),
    }
    win_mode_nosucceed: c_int [RSMPI_MODE_NOSUCCEED, RSMPI_MODE_NOSUCCEED_fn -> c_int] {
        mpich: 16384, ompi: 16, abi: 16384,
        cite: sources!(rma_windows),
    }
    lock_exclusive: c_int [RSMPI_LOCK_EXCLUSIVE, RSMPI_LOCK_EXCLUSIVE_fn -> c_int] {
        mpich: 234, ompi: 1, abi: 301,
        cite: sources!(rma_windows),
    }
    lock_shared: c_int [RSMPI_LOCK_SHARED, RSMPI_LOCK_SHARED_fn -> c_int] {
        mpich: 235, ompi: 2, abi: 302,
        cite: sources!(rma_windows),
    }
    ident: c_int [RSMPI_IDENT, RSMPI_IDENT_fn -> c_int] {
        mpich: 0, ompi: 0, abi: 201,
        cite: sources!(headers),
    }
    congruent: c_int [RSMPI_CONGRUENT, RSMPI_CONGRUENT_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 202,
        cite: sources!(headers),
    }
    similar: c_int [RSMPI_SIMILAR, RSMPI_SIMILAR_fn -> c_int] {
        mpich: 2, ompi: 2, abi: 203,
        cite: sources!(headers),
    }
    unequal: c_int [RSMPI_UNEQUAL, RSMPI_UNEQUAL_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 204,
        cite: sources!(headers),
    }
    cart: c_int [RSMPI_CART, RSMPI_CART_fn -> c_int] {
        mpich: 2, ompi: 1, abi: 211,
        cite: sources!(headers),
    }
    graph: c_int [RSMPI_GRAPH, RSMPI_GRAPH_fn -> c_int] {
        mpich: 1, ompi: 2, abi: 212,
        cite: sources!(headers),
    }
    dist_graph: c_int [RSMPI_DIST_GRAPH, RSMPI_DIST_GRAPH_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 213,
        cite: sources!(headers),
    }
    comm_type_shared: c_int [RSMPI_COMM_TYPE_SHARED, RSMPI_COMM_TYPE_SHARED_fn -> c_int] {
        mpich: 1, ompi: 0, abi: 221,
        cite: sources!(headers),
    }
    /// `MPI_BSEND_OVERHEAD`: the bytes a buffered send adds to its message in the attached buffer
    /// (MPI-4.1 section 3.6.1). MPICH `v4.3.2` `src/include/mpi.h.in` L523 defines it as
    /// `@BSEND_OVERHEAD@`, filled in by `configure.ac` L3733-L3761 with
    /// `sizeof(MPII_Bsend_data_t)`, so it is a build-time value of the library: the table carries
    /// 96, the value the standard ABI header's comment names for MPICH (`mpi.h` L297). Open MPI
    /// `v5.0.10` `ompi/include/mpi.h.in` L555 is the literal 128 (`size of bsend header + ptr`);
    /// standard ABI `d224b2bf` `mpi.h` L297 is the literal 512. A value larger than the library's
    /// own is safe for a caller (it only attaches more bytes), a smaller one is not.
    bsend_overhead: c_int [RSMPI_BSEND_OVERHEAD, RSMPI_BSEND_OVERHEAD_fn -> c_int] {
        // MPICH `v4.3.2` `mpi.h.in` L523 `@BSEND_OVERHEAD@` (`sizeof(MPII_Bsend_data_t)`, a
        // build-time value; see the field doc), 96 per `d224b2bf` `mpi.h` L297.
        mpich: 96,
        // Open MPI `v5.0.10` `ompi/include/mpi.h.in` L555: the literal 128.
        ompi: 128,
        // Standard ABI `d224b2bf` `mpi.h` L297: the literal 512.
        abi: 512,
        cite: "MPICH: `v4.3.2` `src/include/mpi.h.in` L523 defines it as `@BSEND_OVERHEAD@`, \
               filled in by `configure.ac` L3733-L3761 with `sizeof(MPII_Bsend_data_t)`, so it \
               is a build-time value of the library: the table carries 96, the value the \
               standard ABI header's comment names for MPICH (`mpi.h` L297); Open MPI: \
               `v5.0.10` `ompi/include/mpi.h.in` L555 is the literal 128 (`size of bsend \
               header + ptr`); standard ABI: `d224b2bf` `mpi.h` L297 is the literal 512",
    }
    max_processor_name: c_int [RSMPI_MAX_PROCESSOR_NAME, RSMPI_MAX_PROCESSOR_NAME_fn -> c_int] {
        mpich: 128, ompi: 256, abi: 256,
        cite: sources!(headers),
    }
    max_library_version_string: c_int [RSMPI_MAX_LIBRARY_VERSION_STRING, RSMPI_MAX_LIBRARY_VERSION_STRING_fn -> c_int] {
        mpich: 8192, ompi: 256, abi: 8192,
        cite: sources!(headers),
    }
    // Error classes (predefined, not the MPI-4 additions), predefined attribute keys, the type
    // classes of `MPI_Type_match_size` and `MPI_COMBINER_NAMED`.
    err_access: c_int [RSMPI_ERR_ACCESS, RSMPI_ERR_ACCESS_fn -> c_int] {
        mpich: 20, ompi: 20, abi: 20,
        cite: sources!(error_classes),
    }
    err_amode: c_int [RSMPI_ERR_AMODE, RSMPI_ERR_AMODE_fn -> c_int] {
        mpich: 21, ompi: 21, abi: 21,
        cite: sources!(error_classes),
    }
    err_arg: c_int [RSMPI_ERR_ARG, RSMPI_ERR_ARG_fn -> c_int] {
        mpich: 12, ompi: 13, abi: 13,
        cite: sources!(error_classes),
    }
    err_assert: c_int [RSMPI_ERR_ASSERT, RSMPI_ERR_ASSERT_fn -> c_int] {
        mpich: 53, ompi: 22, abi: 22,
        cite: sources!(error_classes),
    }
    err_bad_file: c_int [RSMPI_ERR_BAD_FILE, RSMPI_ERR_BAD_FILE_fn -> c_int] {
        mpich: 22, ompi: 23, abi: 23,
        cite: sources!(error_classes),
    }
    err_base: c_int [RSMPI_ERR_BASE, RSMPI_ERR_BASE_fn -> c_int] {
        mpich: 46, ompi: 24, abi: 24,
        cite: sources!(error_classes),
    }
    err_buffer: c_int [RSMPI_ERR_BUFFER, RSMPI_ERR_BUFFER_fn -> c_int] {
        mpich: 1, ompi: 1, abi: 1,
        cite: sources!(error_classes),
    }
    err_comm: c_int [RSMPI_ERR_COMM, RSMPI_ERR_COMM_fn -> c_int] {
        mpich: 5, ompi: 5, abi: 5,
        cite: sources!(error_classes),
    }
    err_conversion: c_int [RSMPI_ERR_CONVERSION, RSMPI_ERR_CONVERSION_fn -> c_int] {
        mpich: 23, ompi: 25, abi: 25,
        cite: sources!(error_classes),
    }
    err_count: c_int [RSMPI_ERR_COUNT, RSMPI_ERR_COUNT_fn -> c_int] {
        mpich: 2, ompi: 2, abi: 2,
        cite: sources!(error_classes),
    }
    err_dims: c_int [RSMPI_ERR_DIMS, RSMPI_ERR_DIMS_fn -> c_int] {
        mpich: 11, ompi: 12, abi: 12,
        cite: sources!(error_classes),
    }
    err_disp: c_int [RSMPI_ERR_DISP, RSMPI_ERR_DISP_fn -> c_int] {
        mpich: 52, ompi: 26, abi: 26,
        cite: sources!(error_classes),
    }
    err_dup_datarep: c_int [RSMPI_ERR_DUP_DATAREP, RSMPI_ERR_DUP_DATAREP_fn -> c_int] {
        mpich: 24, ompi: 27, abi: 27,
        cite: sources!(error_classes),
    }
    err_file: c_int [RSMPI_ERR_FILE, RSMPI_ERR_FILE_fn -> c_int] {
        mpich: 27, ompi: 30, abi: 30,
        cite: sources!(error_classes),
    }
    err_file_exists: c_int [RSMPI_ERR_FILE_EXISTS, RSMPI_ERR_FILE_EXISTS_fn -> c_int] {
        mpich: 25, ompi: 28, abi: 28,
        cite: sources!(error_classes),
    }
    err_file_in_use: c_int [RSMPI_ERR_FILE_IN_USE, RSMPI_ERR_FILE_IN_USE_fn -> c_int] {
        mpich: 26, ompi: 29, abi: 29,
        cite: sources!(error_classes),
    }
    err_group: c_int [RSMPI_ERR_GROUP, RSMPI_ERR_GROUP_fn -> c_int] {
        mpich: 8, ompi: 9, abi: 9,
        cite: sources!(error_classes),
    }
    err_info: c_int [RSMPI_ERR_INFO, RSMPI_ERR_INFO_fn -> c_int] {
        mpich: 28, ompi: 34, abi: 34,
        cite: sources!(error_classes),
    }
    err_info_key: c_int [RSMPI_ERR_INFO_KEY, RSMPI_ERR_INFO_KEY_fn -> c_int] {
        mpich: 29, ompi: 31, abi: 31,
        cite: sources!(error_classes),
    }
    err_info_nokey: c_int [RSMPI_ERR_INFO_NOKEY, RSMPI_ERR_INFO_NOKEY_fn -> c_int] {
        mpich: 31, ompi: 32, abi: 32,
        cite: sources!(error_classes),
    }
    err_info_value: c_int [RSMPI_ERR_INFO_VALUE, RSMPI_ERR_INFO_VALUE_fn -> c_int] {
        mpich: 30, ompi: 33, abi: 33,
        cite: sources!(error_classes),
    }
    err_intern: c_int [RSMPI_ERR_INTERN, RSMPI_ERR_INTERN_fn -> c_int] {
        mpich: 16, ompi: 17, abi: 17,
        cite: sources!(error_classes),
    }
    err_in_status: c_int [RSMPI_ERR_IN_STATUS, RSMPI_ERR_IN_STATUS_fn -> c_int] {
        mpich: 17, ompi: 18, abi: 19,
        cite: sources!(error_classes),
    }
    err_io: c_int [RSMPI_ERR_IO, RSMPI_ERR_IO_fn -> c_int] {
        mpich: 32, ompi: 35, abi: 35,
        cite: sources!(error_classes),
    }
    err_keyval: c_int [RSMPI_ERR_KEYVAL, RSMPI_ERR_KEYVAL_fn -> c_int] {
        mpich: 48, ompi: 36, abi: 36,
        cite: sources!(error_classes),
    }
    err_lastcode: c_int [RSMPI_ERR_LASTCODE, RSMPI_ERR_LASTCODE_fn -> c_int] {
        mpich: 0x3fff_ffff, ompi: 92, abi: 16383,
        cite: sources!(error_classes),
    }
    err_locktype: c_int [RSMPI_ERR_LOCKTYPE, RSMPI_ERR_LOCKTYPE_fn -> c_int] {
        mpich: 47, ompi: 37, abi: 37,
        cite: sources!(error_classes),
    }
    err_name: c_int [RSMPI_ERR_NAME, RSMPI_ERR_NAME_fn -> c_int] {
        mpich: 33, ompi: 38, abi: 38,
        cite: sources!(error_classes),
    }
    err_not_same: c_int [RSMPI_ERR_NOT_SAME, RSMPI_ERR_NOT_SAME_fn -> c_int] {
        mpich: 35, ompi: 40, abi: 40,
        cite: sources!(error_classes),
    }
    err_no_mem: c_int [RSMPI_ERR_NO_MEM, RSMPI_ERR_NO_MEM_fn -> c_int] {
        mpich: 34, ompi: 39, abi: 39,
        cite: sources!(error_classes),
    }
    err_no_space: c_int [RSMPI_ERR_NO_SPACE, RSMPI_ERR_NO_SPACE_fn -> c_int] {
        mpich: 36, ompi: 41, abi: 41,
        cite: sources!(error_classes),
    }
    err_no_such_file: c_int [RSMPI_ERR_NO_SUCH_FILE, RSMPI_ERR_NO_SUCH_FILE_fn -> c_int] {
        mpich: 37, ompi: 42, abi: 42,
        cite: sources!(error_classes),
    }
    err_op: c_int [RSMPI_ERR_OP, RSMPI_ERR_OP_fn -> c_int] {
        mpich: 9, ompi: 10, abi: 10,
        cite: sources!(error_classes),
    }
    err_other: c_int [RSMPI_ERR_OTHER, RSMPI_ERR_OTHER_fn -> c_int] {
        mpich: 15, ompi: 16, abi: 16,
        cite: sources!(error_classes),
    }
    err_pending: c_int [RSMPI_ERR_PENDING, RSMPI_ERR_PENDING_fn -> c_int] {
        mpich: 18, ompi: 19, abi: 18,
        cite: sources!(error_classes),
    }
    err_port: c_int [RSMPI_ERR_PORT, RSMPI_ERR_PORT_fn -> c_int] {
        mpich: 38, ompi: 43, abi: 43,
        cite: sources!(error_classes),
    }
    err_quota: c_int [RSMPI_ERR_QUOTA, RSMPI_ERR_QUOTA_fn -> c_int] {
        mpich: 39, ompi: 44, abi: 44,
        cite: sources!(error_classes),
    }
    err_rank: c_int [RSMPI_ERR_RANK, RSMPI_ERR_RANK_fn -> c_int] {
        mpich: 6, ompi: 6, abi: 6,
        cite: sources!(error_classes),
    }
    err_read_only: c_int [RSMPI_ERR_READ_ONLY, RSMPI_ERR_READ_ONLY_fn -> c_int] {
        mpich: 40, ompi: 45, abi: 45,
        cite: sources!(error_classes),
    }
    err_request: c_int [RSMPI_ERR_REQUEST, RSMPI_ERR_REQUEST_fn -> c_int] {
        mpich: 19, ompi: 7, abi: 7,
        cite: sources!(error_classes),
    }
    err_rma_attach: c_int [RSMPI_ERR_RMA_ATTACH, RSMPI_ERR_RMA_ATTACH_fn -> c_int] {
        mpich: 56, ompi: 69, abi: 46,
        cite: sources!(error_classes),
    }
    err_rma_conflict: c_int [RSMPI_ERR_RMA_CONFLICT, RSMPI_ERR_RMA_CONFLICT_fn -> c_int] {
        mpich: 49, ompi: 46, abi: 47,
        cite: sources!(error_classes),
    }
    err_rma_flavor: c_int [RSMPI_ERR_RMA_FLAVOR, RSMPI_ERR_RMA_FLAVOR_fn -> c_int] {
        mpich: 58, ompi: 70, abi: 57,
        cite: sources!(error_classes),
    }
    err_rma_range: c_int [RSMPI_ERR_RMA_RANGE, RSMPI_ERR_RMA_RANGE_fn -> c_int] {
        mpich: 55, ompi: 68, abi: 48,
        cite: sources!(error_classes),
    }
    err_rma_shared: c_int [RSMPI_ERR_RMA_SHARED, RSMPI_ERR_RMA_SHARED_fn -> c_int] {
        mpich: 57, ompi: 71, abi: 49,
        cite: sources!(error_classes),
    }
    err_rma_sync: c_int [RSMPI_ERR_RMA_SYNC, RSMPI_ERR_RMA_SYNC_fn -> c_int] {
        mpich: 50, ompi: 47, abi: 50,
        cite: sources!(error_classes),
    }
    err_root: c_int [RSMPI_ERR_ROOT, RSMPI_ERR_ROOT_fn -> c_int] {
        mpich: 7, ompi: 8, abi: 8,
        cite: sources!(error_classes),
    }
    err_service: c_int [RSMPI_ERR_SERVICE, RSMPI_ERR_SERVICE_fn -> c_int] {
        mpich: 41, ompi: 48, abi: 51,
        cite: sources!(error_classes),
    }
    err_size: c_int [RSMPI_ERR_SIZE, RSMPI_ERR_SIZE_fn -> c_int] {
        mpich: 51, ompi: 49, abi: 52,
        cite: sources!(error_classes),
    }
    err_spawn: c_int [RSMPI_ERR_SPAWN, RSMPI_ERR_SPAWN_fn -> c_int] {
        mpich: 42, ompi: 50, abi: 53,
        cite: sources!(error_classes),
    }
    err_tag: c_int [RSMPI_ERR_TAG, RSMPI_ERR_TAG_fn -> c_int] {
        mpich: 4, ompi: 4, abi: 4,
        cite: sources!(error_classes),
    }
    err_topology: c_int [RSMPI_ERR_TOPOLOGY, RSMPI_ERR_TOPOLOGY_fn -> c_int] {
        mpich: 10, ompi: 11, abi: 11,
        cite: sources!(error_classes),
    }
    err_truncate: c_int [RSMPI_ERR_TRUNCATE, RSMPI_ERR_TRUNCATE_fn -> c_int] {
        mpich: 14, ompi: 15, abi: 15,
        cite: sources!(error_classes),
    }
    err_type: c_int [RSMPI_ERR_TYPE, RSMPI_ERR_TYPE_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 3,
        cite: sources!(error_classes),
    }
    err_unknown: c_int [RSMPI_ERR_UNKNOWN, RSMPI_ERR_UNKNOWN_fn -> c_int] {
        mpich: 13, ompi: 14, abi: 14,
        cite: sources!(error_classes),
    }
    err_unsupported_datarep: c_int [RSMPI_ERR_UNSUPPORTED_DATAREP, RSMPI_ERR_UNSUPPORTED_DATAREP_fn -> c_int] {
        mpich: 43, ompi: 51, abi: 54,
        cite: sources!(error_classes),
    }
    err_unsupported_operation: c_int [RSMPI_ERR_UNSUPPORTED_OPERATION, RSMPI_ERR_UNSUPPORTED_OPERATION_fn -> c_int] {
        mpich: 44, ompi: 52, abi: 55,
        cite: sources!(error_classes),
    }
    err_win: c_int [RSMPI_ERR_WIN, RSMPI_ERR_WIN_fn -> c_int] {
        mpich: 45, ompi: 53, abi: 56,
        cite: sources!(error_classes),
    }
    host: c_int [RSMPI_HOST, RSMPI_HOST_fn -> c_int] {
        mpich: 0x6440_0003, ompi: 1, abi: 503,
        cite: sources!(headers),
    }
    io: c_int [RSMPI_IO, RSMPI_IO_fn -> c_int] {
        mpich: 0x6440_0005, ompi: 2, abi: 502,
        cite: sources!(headers),
    }
    wtime_is_global: c_int [RSMPI_WTIME_IS_GLOBAL, RSMPI_WTIME_IS_GLOBAL_fn -> c_int] {
        mpich: 0x6440_0007, ompi: 3, abi: 504,
        cite: sources!(headers),
    }
    lastusedcode: c_int [RSMPI_LASTUSEDCODE, RSMPI_LASTUSEDCODE_fn -> c_int] {
        mpich: 0x6440_000b, ompi: 5, abi: 506,
        cite: sources!(headers),
    }
    typeclass_integer: c_int [RSMPI_TYPECLASS_INTEGER, RSMPI_TYPECLASS_INTEGER_fn -> c_int] {
        mpich: 2, ompi: 1, abi: 192,
        cite: sources!(headers),
    }
    typeclass_real: c_int [RSMPI_TYPECLASS_REAL, RSMPI_TYPECLASS_REAL_fn -> c_int] {
        mpich: 1, ompi: 2, abi: 193,
        cite: sources!(headers),
    }
    typeclass_complex: c_int [RSMPI_TYPECLASS_COMPLEX, RSMPI_TYPECLASS_COMPLEX_fn -> c_int] {
        mpich: 3, ompi: 3, abi: 194,
        cite: sources!(headers),
    }
    combiner_named: c_int [RSMPI_COMBINER_NAMED, RSMPI_COMBINER_NAMED_fn -> c_int] {
        mpich: 1, ompi: 0, abi: 101,
        cite: sources!(headers),
    }
    // The datatype combiners. Open MPI declares them as an enum without initialisers
    // (`MPI_COMBINER_NAMED`, `MPI_COMBINER_DUP`, ...), so each `ompi` value is the enumerator's
    // ordinal and no literal appears in the header. The three removed `*_INTEGER` combiners keep
    // their slots under either arm of their `#if`, so the ordinals do not depend on the configure
    // option. Every library series of the CI matrix (the comment in `.github/workflows/native.yml`)
    // gives the same values as the headers `sources!(headers)` names.
    combiner_dup: c_int [RSMPI_COMBINER_DUP, RSMPI_COMBINER_DUP_fn -> c_int] {
        mpich: 2, ompi: 1, abi: 102,
        cite: sources!(headers),
    }
    combiner_contiguous: c_int [RSMPI_COMBINER_CONTIGUOUS, RSMPI_COMBINER_CONTIGUOUS_fn -> c_int] {
        mpich: 3, ompi: 2, abi: 103,
        cite: sources!(headers),
    }
    combiner_vector: c_int [RSMPI_COMBINER_VECTOR, RSMPI_COMBINER_VECTOR_fn -> c_int] {
        mpich: 4, ompi: 3, abi: 104,
        cite: sources!(headers),
    }
    combiner_hvector: c_int [RSMPI_COMBINER_HVECTOR, RSMPI_COMBINER_HVECTOR_fn -> c_int] {
        mpich: 6, ompi: 5, abi: 105,
        cite: sources!(headers),
    }
    combiner_indexed: c_int [RSMPI_COMBINER_INDEXED, RSMPI_COMBINER_INDEXED_fn -> c_int] {
        mpich: 7, ompi: 6, abi: 106,
        cite: sources!(headers),
    }
    combiner_hindexed: c_int [RSMPI_COMBINER_HINDEXED, RSMPI_COMBINER_HINDEXED_fn -> c_int] {
        mpich: 9, ompi: 8, abi: 107,
        cite: sources!(headers),
    }
    combiner_indexed_block: c_int [RSMPI_COMBINER_INDEXED_BLOCK, RSMPI_COMBINER_INDEXED_BLOCK_fn -> c_int] {
        mpich: 10, ompi: 9, abi: 108,
        cite: sources!(headers),
    }
    combiner_struct: c_int [RSMPI_COMBINER_STRUCT, RSMPI_COMBINER_STRUCT_fn -> c_int] {
        mpich: 12, ompi: 11, abi: 110,
        cite: sources!(headers),
    }
    combiner_subarray: c_int [RSMPI_COMBINER_SUBARRAY, RSMPI_COMBINER_SUBARRAY_fn -> c_int] {
        mpich: 13, ompi: 12, abi: 111,
        cite: sources!(headers),
    }
    combiner_darray: c_int [RSMPI_COMBINER_DARRAY, RSMPI_COMBINER_DARRAY_fn -> c_int] {
        mpich: 14, ompi: 13, abi: 112,
        cite: sources!(headers),
    }
    // `MPI_COMBINER_RESIZED` and `MPI_COMBINER_HINDEXED_BLOCK` follow the other combiners in this
    // order in the MPICH and Open MPI enums (MPICH adds `MPI_COMBINER_VALUE_INDEX` after them,
    // which no row carries). The standard ABI numbers `HINDEXED_BLOCK` (109) right after
    // `INDEXED_BLOCK` (108), before `STRUCT` (110): the values, not the order, are what each arm
    // carries.
    combiner_resized: c_int [RSMPI_COMBINER_RESIZED, RSMPI_COMBINER_RESIZED_fn -> c_int] {
        mpich: 18, ompi: 17, abi: 116,
        cite: sources!(headers),
    }
    combiner_hindexed_block: c_int [RSMPI_COMBINER_HINDEXED_BLOCK, RSMPI_COMBINER_HINDEXED_BLOCK_fn -> c_int] {
        mpich: 19, ompi: 18, abi: 109,
        cite: sources!(headers),
    }
    // The array order and distribution arguments of `MPI_Type_create_subarray` and
    // `MPI_Type_create_darray` (MPI-4.1 sections 5.1.3 and 5.1.4). Open MPI numbers `ORDER_C` and
    // `DISTRIBUTE_BLOCK` both 0, and `ORDER_FORTRAN` and `DISTRIBUTE_CYCLIC` both 1: they are
    // arguments of different parameters, so the equal values never meet in one call.
    order_c: c_int [RSMPI_ORDER_C, RSMPI_ORDER_C_fn -> c_int] {
        mpich: 56, ompi: 0, abi: 12,
        cite: sources!(headers),
    }
    order_fortran: c_int [RSMPI_ORDER_FORTRAN, RSMPI_ORDER_FORTRAN_fn -> c_int] {
        mpich: 57, ompi: 1, abi: 15,
        cite: sources!(headers),
    }
    distribute_block: c_int [RSMPI_DISTRIBUTE_BLOCK, RSMPI_DISTRIBUTE_BLOCK_fn -> c_int] {
        mpich: 121, ompi: 0, abi: 17,
        cite: sources!(headers),
    }
    distribute_cyclic: c_int [RSMPI_DISTRIBUTE_CYCLIC, RSMPI_DISTRIBUTE_CYCLIC_fn -> c_int] {
        mpich: 122, ompi: 1, abi: 18,
        cite: sources!(headers),
    }
    distribute_none: c_int [RSMPI_DISTRIBUTE_NONE, RSMPI_DISTRIBUTE_NONE_fn -> c_int] {
        mpich: 123, ompi: 2, abi: 16,
        cite: sources!(headers),
    }
    distribute_dflt_darg: c_int [RSMPI_DISTRIBUTE_DFLT_DARG, RSMPI_DISTRIBUTE_DFLT_DARG_fn -> c_int] {
        mpich: -49767, ompi: -1, abi: 19,
        cite: sources!(headers),
    }
    byte: usize [RSMPI_BYTE, RSMPI_BYTE_fn -> MPI_Datatype] {
        mpich: 0x4c00_010d, ompi: addr("ompi_mpi_byte"), abi: 0x247,
        cite: sources!(headers),
    }
    int8_t: usize [RSMPI_INT8_T, RSMPI_INT8_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_0137, ompi: addr("ompi_mpi_int8_t"), abi: 0x240,
        cite: sources!(headers),
    }
    int16_t: usize [RSMPI_INT16_T, RSMPI_INT16_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_0238, ompi: addr("ompi_mpi_int16_t"), abi: 0x248,
        cite: sources!(headers),
    }
    int32_t: usize [RSMPI_INT32_T, RSMPI_INT32_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_0439, ompi: addr("ompi_mpi_int32_t"), abi: 0x250,
        cite: sources!(headers),
    }
    int64_t: usize [RSMPI_INT64_T, RSMPI_INT64_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_083a, ompi: addr("ompi_mpi_int64_t"), abi: 0x258,
        cite: sources!(headers),
    }
    uint8_t: usize [RSMPI_UINT8_T, RSMPI_UINT8_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_013b, ompi: addr("ompi_mpi_uint8_t"), abi: 0x241,
        cite: sources!(headers),
    }
    uint16_t: usize [RSMPI_UINT16_T, RSMPI_UINT16_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_023c, ompi: addr("ompi_mpi_uint16_t"), abi: 0x249,
        cite: sources!(headers),
    }
    uint32_t: usize [RSMPI_UINT32_T, RSMPI_UINT32_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_043d, ompi: addr("ompi_mpi_uint32_t"), abi: 0x251,
        cite: sources!(headers),
    }
    uint64_t: usize [RSMPI_UINT64_T, RSMPI_UINT64_T_fn -> MPI_Datatype] {
        mpich: 0x4c00_083e, ompi: addr("ompi_mpi_uint64_t"), abi: 0x259,
        cite: sources!(headers),
    }
    float: usize [RSMPI_FLOAT, RSMPI_FLOAT_fn -> MPI_Datatype] {
        mpich: 0x4c00_040a, ompi: addr("ompi_mpi_float"), abi: 0x210,
        cite: sources!(headers),
    }
    double: usize [RSMPI_DOUBLE, RSMPI_DOUBLE_fn -> MPI_Datatype] {
        mpich: 0x4c00_080b, ompi: addr("ompi_mpi_double"), abi: 0x214,
        cite: sources!(headers),
    }
    c_bool: usize [RSMPI_C_BOOL, RSMPI_C_BOOL_fn -> MPI_Datatype] {
        mpich: 0x4c00_013f, ompi: addr("ompi_mpi_c_bool"), abi: 0x238,
        cite: sources!(headers),
    }
    op_min: usize [RSMPI_MIN, RSMPI_MIN_fn -> MPI_Op] {
        mpich: 0x5800_0002, ompi: addr("ompi_mpi_op_min"), abi: 0x22,
        cite: sources!(headers),
    }
    op_max: usize [RSMPI_MAX, RSMPI_MAX_fn -> MPI_Op] {
        mpich: 0x5800_0001, ompi: addr("ompi_mpi_op_max"), abi: 0x23,
        cite: sources!(headers),
    }
    op_sum: usize [RSMPI_SUM, RSMPI_SUM_fn -> MPI_Op] {
        mpich: 0x5800_0003, ompi: addr("ompi_mpi_op_sum"), abi: 0x21,
        cite: sources!(headers),
    }
    // C datatypes.
    char: usize [RSMPI_CHAR, RSMPI_CHAR_fn -> MPI_Datatype] {
        mpich: 0x4c000101, ompi: addr("ompi_mpi_char"), abi: 0x243,
        cite: sources!(headers),
    }
    signed_char: usize [RSMPI_SIGNED_CHAR, RSMPI_SIGNED_CHAR_fn -> MPI_Datatype] {
        mpich: 0x4c000118, ompi: addr("ompi_mpi_signed_char"), abi: 0x244,
        cite: sources!(headers),
    }
    unsigned_char: usize [RSMPI_UNSIGNED_CHAR, RSMPI_UNSIGNED_CHAR_fn -> MPI_Datatype] {
        mpich: 0x4c000102, ompi: addr("ompi_mpi_unsigned_char"), abi: 0x245,
        cite: sources!(headers),
    }
    short: usize [RSMPI_SHORT, RSMPI_SHORT_fn -> MPI_Datatype] {
        mpich: 0x4c000203, ompi: addr("ompi_mpi_short"), abi: 0x208,
        cite: sources!(headers),
    }
    unsigned_short: usize [RSMPI_UNSIGNED_SHORT, RSMPI_UNSIGNED_SHORT_fn -> MPI_Datatype] {
        mpich: 0x4c000204, ompi: addr("ompi_mpi_unsigned_short"), abi: 0x20c,
        cite: sources!(headers),
    }
    int: usize [RSMPI_INT, RSMPI_INT_fn -> MPI_Datatype] {
        mpich: 0x4c000405, ompi: addr("ompi_mpi_int"), abi: 0x209,
        cite: sources!(headers),
    }
    unsigned: usize [RSMPI_UNSIGNED, RSMPI_UNSIGNED_fn -> MPI_Datatype] {
        mpich: 0x4c000406, ompi: addr("ompi_mpi_unsigned"), abi: 0x20d,
        cite: sources!(headers),
    }
    long: usize [RSMPI_LONG, RSMPI_LONG_fn -> MPI_Datatype] {
        mpich: 0x4c000807, ompi: addr("ompi_mpi_long"), abi: 0x20a,
        cite: sources!(headers),
    }
    unsigned_long: usize [RSMPI_UNSIGNED_LONG, RSMPI_UNSIGNED_LONG_fn -> MPI_Datatype] {
        mpich: 0x4c000808, ompi: addr("ompi_mpi_unsigned_long"), abi: 0x20e,
        cite: sources!(headers),
    }
    long_long_int: usize [RSMPI_LONG_LONG_INT, RSMPI_LONG_LONG_INT_fn -> MPI_Datatype] {
        mpich: 0x4c000809, ompi: addr("ompi_mpi_long_long_int"), abi: 0x20b,
        cite: sources!(headers),
    }
    unsigned_long_long: usize [RSMPI_UNSIGNED_LONG_LONG, RSMPI_UNSIGNED_LONG_LONG_fn -> MPI_Datatype] {
        mpich: 0x4c000819, ompi: addr("ompi_mpi_unsigned_long_long"), abi: 0x20f,
        cite: sources!(headers),
    }
    long_double: usize [RSMPI_LONG_DOUBLE, RSMPI_LONG_DOUBLE_fn -> MPI_Datatype] {
        mpich: 0x4c00100c, ompi: addr("ompi_mpi_long_double"), abi: 0x220,
        cite: sources!(headers),
    }
    wchar: usize [RSMPI_WCHAR, RSMPI_WCHAR_fn -> MPI_Datatype] {
        mpich: 0x4c00040e, ompi: addr("ompi_mpi_wchar"), abi: 0x23c,
        cite: sources!(headers),
    }
    packed: usize [RSMPI_PACKED, RSMPI_PACKED_fn -> MPI_Datatype] {
        mpich: 0x4c00010f, ompi: addr("ompi_mpi_packed"), abi: 0x207,
        cite: sources!(headers),
    }
    aint: usize [RSMPI_AINT, RSMPI_AINT_fn -> MPI_Datatype] {
        mpich: 0x4c000843, ompi: addr("ompi_mpi_aint"), abi: 0x201,
        cite: sources!(headers),
    }
    count: usize [RSMPI_COUNT, RSMPI_COUNT_fn -> MPI_Datatype] {
        mpich: 0x4c000845, ompi: addr("ompi_mpi_count"), abi: 0x202,
        cite: sources!(headers),
    }
    offset: usize [RSMPI_OFFSET, RSMPI_OFFSET_fn -> MPI_Datatype] {
        mpich: 0x4c000844, ompi: addr("ompi_mpi_offset"), abi: 0x203,
        cite: sources!(headers),
    }
    c_float_complex: usize [RSMPI_C_FLOAT_COMPLEX, RSMPI_C_FLOAT_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c000840, ompi: addr("ompi_mpi_c_float_complex"), abi: 0x212,
        cite: sources!(headers),
    }
    c_double_complex: usize [RSMPI_C_DOUBLE_COMPLEX, RSMPI_C_DOUBLE_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c001041, ompi: addr("ompi_mpi_c_double_complex"), abi: 0x216,
        cite: sources!(headers),
    }
    c_long_double_complex: usize [RSMPI_C_LONG_DOUBLE_COMPLEX, RSMPI_C_LONG_DOUBLE_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c002042, ompi: addr("ompi_mpi_c_long_double_complex"), abi: 0x224,
        cite: sources!(headers),
    }
    cxx_bool: usize [RSMPI_CXX_BOOL, RSMPI_CXX_BOOL_fn -> MPI_Datatype] {
        mpich: 0x4c000133, ompi: addr("ompi_mpi_cxx_bool"), abi: 0x239,
        cite: sources!(headers),
    }
    cxx_float_complex: usize [RSMPI_CXX_FLOAT_COMPLEX, RSMPI_CXX_FLOAT_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c000834, ompi: addr("ompi_mpi_cxx_cplex"), abi: 0x213,
        cite: sources!(headers),
    }
    cxx_double_complex: usize [RSMPI_CXX_DOUBLE_COMPLEX, RSMPI_CXX_DOUBLE_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c001035, ompi: addr("ompi_mpi_cxx_dblcplex"), abi: 0x217,
        cite: sources!(headers),
    }
    cxx_long_double_complex: usize [RSMPI_CXX_LONG_DOUBLE_COMPLEX, RSMPI_CXX_LONG_DOUBLE_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c002036, ompi: addr("ompi_mpi_cxx_ldblcplex"), abi: 0x225,
        cite: sources!(headers),
    }
    // MAXLOC/MINLOC pair datatypes.
    float_int: usize [RSMPI_FLOAT_INT, RSMPI_FLOAT_INT_fn -> MPI_Datatype] {
        mpich: 0x8c000000, ompi: addr("ompi_mpi_float_int"), abi: 0x228,
        cite: sources!(headers),
    }
    double_int: usize [RSMPI_DOUBLE_INT, RSMPI_DOUBLE_INT_fn -> MPI_Datatype] {
        mpich: 0x8c000001, ompi: addr("ompi_mpi_double_int"), abi: 0x229,
        cite: sources!(headers),
    }
    long_int: usize [RSMPI_LONG_INT, RSMPI_LONG_INT_fn -> MPI_Datatype] {
        mpich: 0x8c000002, ompi: addr("ompi_mpi_long_int"), abi: 0x22a,
        cite: sources!(headers),
    }
    two_int: usize [RSMPI_2INT, RSMPI_2INT_fn -> MPI_Datatype] {
        mpich: 0x4c000816, ompi: addr("ompi_mpi_2int"), abi: 0x22b,
        cite: sources!(headers),
    }
    short_int: usize [RSMPI_SHORT_INT, RSMPI_SHORT_INT_fn -> MPI_Datatype] {
        mpich: 0x8c000003, ompi: addr("ompi_mpi_short_int"), abi: 0x22c,
        cite: sources!(headers),
    }
    long_double_int: usize [RSMPI_LONG_DOUBLE_INT, RSMPI_LONG_DOUBLE_INT_fn -> MPI_Datatype] {
        mpich: 0x8c000004, ompi: addr("ompi_mpi_longdbl_int"), abi: 0x22d,
        cite: sources!(headers),
    }
    // Fortran datatypes.
    integer: usize [RSMPI_INTEGER, RSMPI_INTEGER_fn -> MPI_Datatype] {
        mpich: 0x4c00041b, ompi: addr("ompi_mpi_integer"), abi: 0x219,
        cite: sources!(headers),
    }
    integer1: usize [RSMPI_INTEGER1, RSMPI_INTEGER1_fn -> MPI_Datatype] {
        mpich: 0x4c00012d, ompi: addr("ompi_mpi_integer1"), abi: 0x2c1,
        cite: sources!(headers),
    }
    integer2: usize [RSMPI_INTEGER2, RSMPI_INTEGER2_fn -> MPI_Datatype] {
        mpich: 0x4c00022f, ompi: addr("ompi_mpi_integer2"), abi: 0x2c9,
        cite: sources!(headers),
    }
    integer4: usize [RSMPI_INTEGER4, RSMPI_INTEGER4_fn -> MPI_Datatype] {
        mpich: 0x4c000430, ompi: addr("ompi_mpi_integer4"), abi: 0x2d1,
        cite: sources!(headers),
    }
    integer8: usize [RSMPI_INTEGER8, RSMPI_INTEGER8_fn -> MPI_Datatype] {
        mpich: 0x4c000831, ompi: addr("ompi_mpi_integer8"), abi: 0x2d9,
        cite: sources!(headers),
    }
    real: usize [RSMPI_REAL, RSMPI_REAL_fn -> MPI_Datatype] {
        mpich: 0x4c00041c, ompi: addr("ompi_mpi_real"), abi: 0x21a,
        cite: sources!(headers),
    }
    real4: usize [RSMPI_REAL4, RSMPI_REAL4_fn -> MPI_Datatype] {
        mpich: 0x4c000427, ompi: addr("ompi_mpi_real4"), abi: 0x2d2,
        cite: sources!(headers),
    }
    real8: usize [RSMPI_REAL8, RSMPI_REAL8_fn -> MPI_Datatype] {
        mpich: 0x4c000829, ompi: addr("ompi_mpi_real8"), abi: 0x2da,
        cite: sources!(headers),
    }
    double_precision: usize [RSMPI_DOUBLE_PRECISION, RSMPI_DOUBLE_PRECISION_fn -> MPI_Datatype] {
        mpich: 0x4c00081f, ompi: addr("ompi_mpi_dblprec"), abi: 0x21c,
        cite: sources!(headers),
    }
    complex: usize [RSMPI_COMPLEX, RSMPI_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c00081e, ompi: addr("ompi_mpi_cplex"), abi: 0x21b,
        cite: sources!(headers),
    }
    complex8: usize [RSMPI_COMPLEX8, RSMPI_COMPLEX8_fn -> MPI_Datatype] {
        mpich: 0x4c000828, ompi: addr("ompi_mpi_complex8"), abi: 0x2db,
        cite: sources!(headers),
    }
    complex16: usize [RSMPI_COMPLEX16, RSMPI_COMPLEX16_fn -> MPI_Datatype] {
        mpich: 0x4c00102a, ompi: addr("ompi_mpi_complex16"), abi: 0x2e3,
        cite: sources!(headers),
    }
    double_complex: usize [RSMPI_DOUBLE_COMPLEX, RSMPI_DOUBLE_COMPLEX_fn -> MPI_Datatype] {
        mpich: 0x4c001022, ompi: addr("ompi_mpi_dblcplex"), abi: 0x21d,
        cite: sources!(headers),
    }
    logical: usize [RSMPI_LOGICAL, RSMPI_LOGICAL_fn -> MPI_Datatype] {
        mpich: 0x4c00041d, ompi: addr("ompi_mpi_logical"), abi: 0x218,
        cite: sources!(headers),
    }
    character: usize [RSMPI_CHARACTER, RSMPI_CHARACTER_fn -> MPI_Datatype] {
        mpich: 0x4c00011a, ompi: addr("ompi_mpi_character"), abi: 0x21e,
        cite: sources!(headers),
    }
    two_integer: usize [RSMPI_2INTEGER, RSMPI_2INTEGER_fn -> MPI_Datatype] {
        mpich: 0x4c000820, ompi: addr("ompi_mpi_2integer"), abi: 0x232,
        cite: sources!(headers),
    }
    two_real: usize [RSMPI_2REAL, RSMPI_2REAL_fn -> MPI_Datatype] {
        mpich: 0x4c000821, ompi: addr("ompi_mpi_2real"), abi: 0x230,
        cite: sources!(headers),
    }
    two_double_precision: usize [RSMPI_2DOUBLE_PRECISION, RSMPI_2DOUBLE_PRECISION_fn -> MPI_Datatype] {
        mpich: 0x4c001023, ompi: addr("ompi_mpi_2dblprec"), abi: 0x231,
        cite: sources!(headers),
    }
    real16: usize [RSMPI_REAL16, RSMPI_REAL16_fn -> MPI_Datatype] {
        mpich: 0x4c00102b, ompi: addr("ompi_mpi_real16"), abi: 0x2e2,
        cite: sources!(headers),
    }
    complex32: usize [RSMPI_COMPLEX32, RSMPI_COMPLEX32_fn -> MPI_Datatype] {
        mpich: 0x4c00202c, ompi: addr("ompi_mpi_complex32"), abi: 0x2eb,
        cite: sources!(headers),
    }
    // Predefined reduction ops.
    op_prod: usize [RSMPI_PROD, RSMPI_PROD_fn -> MPI_Op] {
        mpich: 0x58000004, ompi: addr("ompi_mpi_op_prod"), abi: 0x24,
        cite: sources!(headers),
    }
    op_land: usize [RSMPI_LAND, RSMPI_LAND_fn -> MPI_Op] {
        mpich: 0x58000005, ompi: addr("ompi_mpi_op_land"), abi: 0x30,
        cite: sources!(headers),
    }
    op_band: usize [RSMPI_BAND, RSMPI_BAND_fn -> MPI_Op] {
        mpich: 0x58000006, ompi: addr("ompi_mpi_op_band"), abi: 0x28,
        cite: sources!(headers),
    }
    op_lor: usize [RSMPI_LOR, RSMPI_LOR_fn -> MPI_Op] {
        mpich: 0x58000007, ompi: addr("ompi_mpi_op_lor"), abi: 0x31,
        cite: sources!(headers),
    }
    op_bor: usize [RSMPI_BOR, RSMPI_BOR_fn -> MPI_Op] {
        mpich: 0x58000008, ompi: addr("ompi_mpi_op_bor"), abi: 0x29,
        cite: sources!(headers),
    }
    op_lxor: usize [RSMPI_LXOR, RSMPI_LXOR_fn -> MPI_Op] {
        mpich: 0x58000009, ompi: addr("ompi_mpi_op_lxor"), abi: 0x32,
        cite: sources!(headers),
    }
    op_bxor: usize [RSMPI_BXOR, RSMPI_BXOR_fn -> MPI_Op] {
        mpich: 0x5800000a, ompi: addr("ompi_mpi_op_bxor"), abi: 0x2a,
        cite: sources!(headers),
    }
    op_minloc: usize [RSMPI_MINLOC, RSMPI_MINLOC_fn -> MPI_Op] {
        mpich: 0x5800000b, ompi: addr("ompi_mpi_op_minloc"), abi: 0x38,
        cite: sources!(headers),
    }
    op_maxloc: usize [RSMPI_MAXLOC, RSMPI_MAXLOC_fn -> MPI_Op] {
        mpich: 0x5800000c, ompi: addr("ompi_mpi_op_maxloc"), abi: 0x39,
        cite: sources!(headers),
    }
    // The two ops that only one-sided accumulates take besides the reductions (MPI-4.1 section
    // 12.3.4): `MPI_REPLACE` stores the origin value, `MPI_NO_OP` leaves the target as it is.
    op_replace: usize [RSMPI_REPLACE, RSMPI_REPLACE_fn -> MPI_Op] {
        mpich: 0x5800000d, ompi: addr("ompi_mpi_op_replace"), abi: 0x3c,
        cite: sources!(rma_ops),
    }
    op_no_op: usize [RSMPI_NO_OP, RSMPI_NO_OP_fn -> MPI_Op] {
        mpich: 0x5800000e, ompi: addr("ompi_mpi_op_no_op"), abi: 0x3d,
        cite: sources!(rma_ops),
    }
    /// Offsets of `MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR` in the family's `MPI_Status`.
    status_offsets: (usize, usize, usize) [explicit] {
        mpich: MPICH_STATUS.offsets, ompi: OPEN_MPI_STATUS.offsets, abi: STANDARD_ABI_STATUS.offsets,
        cite: sources!(status_layout),
    }
    /// `sizeof(MPI_Status)` of the family: the stride of its status arrays. It differs from the
    /// stride of the neutral `MPI_Status` (80 bytes), which is why a status array is never passed
    /// to the library as it is.
    status_size: usize [explicit] {
        mpich: MPICH_STATUS.size, ompi: OPEN_MPI_STATUS.size, abi: STANDARD_ABI_STATUS.size,
        cite: sources!(status_layout),
    }
}

/// The layout of a family's `MPI_Status`: its size and the offsets of `MPI_SOURCE`, `MPI_TAG` and
/// `MPI_ERROR`. One table for [`Consts::for_family`] and for the const assertions in `types.rs`.
#[derive(Copy, Clone)]
pub(crate) struct StatusLayout {
    pub(crate) size: usize,
    pub(crate) offsets: (usize, usize, usize),
}

/// MPICH: `count_lo`, `count_hi_and_cancelled`, then `MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR`, five
/// `int`s. MPICH `v4.3.2` `src/include/mpi.h.in` L378-384 (`v4.2.0` L425-431 agrees).
pub(crate) const MPICH_STATUS: StatusLayout = StatusLayout {
    size: 20,
    offsets: (8, 12, 16),
};
/// Open MPI: `MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR`, `_cancelled`, then a `size_t` `_ucount` (LP64,
/// and the crate is 64-bit only): 24 bytes. Open MPI `v5.0.10` `ompi/include/mpi.h.in` L455-467
/// (`v4.1.6` L441-453 agrees).
pub(crate) const OPEN_MPI_STATUS: StatusLayout = StatusLayout {
    size: 24,
    offsets: (0, 4, 8),
};
/// Standard ABI: `MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR`, then `MPI_internal[5]`: 32 bytes. Header
/// only, no lane. `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h` L40-45.
pub(crate) const STANDARD_ABI_STATUS: StatusLayout = StatusLayout {
    size: 32,
    offsets: (0, 4, 8),
};

/// `MPI_SUCCESS` is 0 in every family.
pub const SUCCESS: c_int = 0;

/// Smaller than the largest family's value, so a buffer of this size is always enough:
/// 8192 for the version string, 1024 for the error string (twice the 512 of MPICH and the
/// standard ABI).
pub const VERSION_BUFFER: usize = 8192;
/// See [`VERSION_BUFFER`].
pub const ERROR_BUFFER: usize = 1024;

impl Consts {
    /// MPICH only: set `unweighted` and `weights_empty` to the pointer values stored in the
    /// library's `MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` variables (`extern int * const`);
    /// `addr` resolves a symbol to its address, or 0 when it is missing (the field then stays 0
    /// and the loader reports the missing symbol). A no-op for the other families, whose values
    /// are literals.
    ///
    /// # Safety
    ///
    /// For [`Family::Mpich`], `addr` must return 0 or the address of a live pointer-sized
    /// variable.
    pub(crate) unsafe fn resolve_variable_contents(
        &mut self,
        family: Family,
        mut addr: impl FnMut(&str) -> usize,
    ) {
        if family != Family::Mpich {
            return;
        }
        let read = |a: usize| if a == 0 { 0 } else { *(a as *const usize) };
        self.unweighted = read(addr("MPI_UNWEIGHTED"));
        self.weights_empty = read(addr("MPI_WEIGHTS_EMPTY"));
    }

    /// Whether `handle` may be passed to MPI as a communicator: not `0`, not the family's
    /// `MPI_COMM_NULL`. This is a check on the *encoding*, not an identity check (D4).
    pub fn comm_handle_is_plausible(&self, handle: usize) -> bool {
        handle != 0 && handle != self.comm_null
    }
}

impl Consts {
    /// Every carried predefined datatype as (field name, handle, size in bytes of the C or
    /// Fortran type it must describe). `None` is a size that differs between builds (`long
    /// double` and what contains it): such a type only has to exist. Sizes are those of an
    /// LP64 platform with default-kind Fortran, the same assumption the MPICH values make.
    pub fn datatype_sizes(&self) -> Vec<(&'static str, usize, Option<usize>)> {
        vec![
            ("char", self.char, Some(1)),
            ("signed_char", self.signed_char, Some(1)),
            ("unsigned_char", self.unsigned_char, Some(1)),
            ("short", self.short, Some(2)),
            ("unsigned_short", self.unsigned_short, Some(2)),
            ("int", self.int, Some(4)),
            ("unsigned", self.unsigned, Some(4)),
            ("long", self.long, Some(8)),
            ("unsigned_long", self.unsigned_long, Some(8)),
            ("long_long_int", self.long_long_int, Some(8)),
            ("unsigned_long_long", self.unsigned_long_long, Some(8)),
            ("long_double", self.long_double, None),
            ("wchar", self.wchar, Some(4)),
            ("packed", self.packed, Some(1)),
            ("aint", self.aint, Some(8)),
            ("count", self.count, Some(8)),
            ("offset", self.offset, Some(8)),
            ("c_float_complex", self.c_float_complex, Some(8)),
            ("c_double_complex", self.c_double_complex, Some(16)),
            ("c_long_double_complex", self.c_long_double_complex, None),
            ("cxx_bool", self.cxx_bool, Some(1)),
            ("cxx_float_complex", self.cxx_float_complex, Some(8)),
            ("cxx_double_complex", self.cxx_double_complex, Some(16)),
            (
                "cxx_long_double_complex",
                self.cxx_long_double_complex,
                None,
            ),
            ("float_int", self.float_int, Some(8)),
            ("double_int", self.double_int, Some(12)),
            ("long_int", self.long_int, Some(12)),
            ("short_int", self.short_int, Some(6)),
            ("two_int", self.two_int, Some(8)),
            ("long_double_int", self.long_double_int, None),
            ("integer", self.integer, Some(4)),
            ("integer1", self.integer1, Some(1)),
            ("integer2", self.integer2, Some(2)),
            ("integer4", self.integer4, Some(4)),
            ("integer8", self.integer8, Some(8)),
            ("real", self.real, Some(4)),
            ("real4", self.real4, Some(4)),
            ("real8", self.real8, Some(8)),
            ("double_precision", self.double_precision, Some(8)),
            ("complex", self.complex, Some(8)),
            ("complex8", self.complex8, Some(8)),
            ("real16", self.real16, Some(16)),
            ("complex16", self.complex16, Some(16)),
            ("complex32", self.complex32, Some(32)),
            ("double_complex", self.double_complex, Some(16)),
            ("logical", self.logical, Some(4)),
            ("character", self.character, Some(1)),
            ("two_integer", self.two_integer, Some(8)),
            ("two_real", self.two_real, Some(8)),
            ("two_double_precision", self.two_double_precision, Some(16)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_consistent_with_the_design() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        assert_eq!(
            (m.comm_world, m.comm_self, m.comm_null),
            (0x44000000, 0x44000001, 0x04000000)
        );
        assert_eq!(
            (a.comm_world, a.comm_self, a.comm_null),
            (0x101, 0x102, 0x100)
        );
        assert_eq!(
            (m.byte, m.uint8_t, a.byte, a.uint8_t),
            (0x4c00010d, 0x4c00013b, 0x247, 0x241)
        );
        assert_eq!(
            (m.any_source, m.proc_null, a.any_source, a.proc_null),
            (-2, -1, -1, -3)
        );
        assert_eq!((m.status_offsets.0, a.status_offsets.0), (8, 0));
        // `MPI_ROOT` (drift-resistance only, the values repeat the table's literals): the scenario
        // `intercomm` is what shows a library takes this value as the root of an inter-communicator
        // broadcast.
        let o = Consts::for_family(Family::OpenMpi, |_| 0);
        assert_eq!((m.root, o.root, a.root), (-3, -4, -4));
        // `MPI_BSEND_OVERHEAD` (drift-resistance only, the values repeat the table's literals): the
        // scenario `request_lifecycle` is what shows a library accepts a buffer of that overhead.
        let o = Consts::for_family(Family::OpenMpi, |_| 0);
        assert_eq!(
            (m.bsend_overhead, o.bsend_overhead, a.bsend_overhead),
            (96, 128, 512)
        );
        // `sizeof(MPI_Status)` (drift-resistance only: the values repeat the table's literals,
        // they do not check the library): five `int`s, four `int`s and a `size_t`, three `int`s
        // and `int[5]`.
        let o = Consts::for_family(Family::OpenMpi, |_| 0);
        assert_eq!((m.status_size, o.status_size, a.status_size), (20, 24, 32));
        assert_eq!((a.thread_serialized, a.thread_multiple), (2048, 4096));
        assert!(m.thread_single < m.thread_funneled && a.thread_funneled < a.thread_serialized);
        // Predefined ops: MPICH `mpi.h` 5.0.2 and the standard ABI `mpi.h` (`d224b2bf`).
        assert_eq!(
            (m.op_max, m.op_min, m.op_sum),
            (0x58000001, 0x58000002, 0x58000003)
        );
        assert_eq!((a.op_sum, a.op_min, a.op_max), (0x21, 0x22, 0x23));
    }

    /// Every `err_*` field of the table as `(field, value)`. The list is spelled out here, so
    /// the compiler rejects a renamed field; the `len() == 58` check in the caller catches a
    /// class added to `Consts` and not to this list.
    fn error_classes(c: &Consts) -> Vec<(&'static str, c_int)> {
        macro_rules! classes {
            ($($f:ident),+ $(,)?) => { vec![$((stringify!($f), c.$f)),+] };
        }
        classes!(
            err_access,
            err_amode,
            err_arg,
            err_assert,
            err_bad_file,
            err_base,
            err_buffer,
            err_comm,
            err_conversion,
            err_count,
            err_dims,
            err_disp,
            err_dup_datarep,
            err_file,
            err_file_exists,
            err_file_in_use,
            err_group,
            err_info,
            err_info_key,
            err_info_nokey,
            err_info_value,
            err_intern,
            err_in_status,
            err_io,
            err_keyval,
            err_lastcode,
            err_locktype,
            err_name,
            err_not_same,
            err_no_mem,
            err_no_space,
            err_no_such_file,
            err_op,
            err_other,
            err_pending,
            err_port,
            err_quota,
            err_rank,
            err_read_only,
            err_request,
            err_rma_attach,
            err_rma_conflict,
            err_rma_flavor,
            err_rma_range,
            err_rma_shared,
            err_rma_sync,
            err_root,
            err_service,
            err_size,
            err_spawn,
            err_tag,
            err_topology,
            err_truncate,
            err_type,
            err_unknown,
            err_unsupported_datarep,
            err_unsupported_operation,
            err_win
        )
    }

    #[test]
    fn error_classes_are_distinct_and_below_lastcode_in_every_family() {
        for (family, c) in [
            (Family::Mpich, Consts::for_family(Family::Mpich, |_| 0)),
            (
                Family::StandardAbi,
                Consts::for_family(Family::StandardAbi, |_| 0),
            ),
            (Family::OpenMpi, Consts::for_family(Family::OpenMpi, |_| 0)),
        ] {
            let classes = error_classes(&c);
            assert_eq!(classes.len(), 58, "{family:?}: the 58 predefined classes");
            let mut values: Vec<c_int> = classes.iter().map(|(_, v)| *v).collect();
            values.sort_unstable();
            values.dedup();
            assert_eq!(values.len(), classes.len(), "{family:?}: classes collide");
            for (name, v) in &classes {
                assert!(*v >= 1, "{family:?}: {name} = {v} is not above MPI_SUCCESS");
                if *name != "err_lastcode" {
                    assert!(*v < c.err_lastcode, "{family:?}: {name} = {v} >= LASTCODE");
                }
            }
        }
    }

    /// The families do not share class numbers: these values differ between the headers, so a
    /// table copied from another family fails here.
    #[test]
    fn error_classes_take_each_familys_own_numbers() {
        let m = Consts::for_family(Family::Mpich, |_| 0);
        let a = Consts::for_family(Family::StandardAbi, |_| 0);
        let o = Consts::for_family(Family::OpenMpi, |_| 0);
        // `MPI_ERR_COUNT`, `MPI_ERR_TYPE`, `MPI_ERR_TAG`, `MPI_ERR_RANK` agree everywhere.
        for c in [&m, &a, &o] {
            assert_eq!(
                (c.err_count, c.err_type, c.err_tag, c.err_rank),
                (2, 3, 4, 6)
            );
        }
        assert_eq!((m.err_root, a.err_root, o.err_root), (7, 8, 8));
        assert_eq!(
            (m.err_truncate, a.err_truncate, o.err_truncate),
            (14, 15, 15)
        );
        assert_eq!((m.err_pending, m.err_in_status), (18, 17));
        assert_eq!((a.err_pending, a.err_in_status), (18, 19));
        assert_eq!((o.err_pending, o.err_in_status), (19, 18));
        // The family-defining classes (sources: see the module doc). MPICH: INFO=28, INFO_KEY=29, INFO_VALUE=30, INFO_NOKEY=31 (its VALUE and NOKEY
        // are the reverse of the standard ABI's), DISP=52, ASSERT=53, KEYVAL=48, NAME=33,
        // NO_MEM=34.
        assert_eq!(
            (
                m.err_info,
                m.err_info_key,
                m.err_info_value,
                m.err_info_nokey
            ),
            (28, 29, 30, 31)
        );
        assert_eq!(
            (
                m.err_disp,
                m.err_assert,
                m.err_keyval,
                m.err_name,
                m.err_no_mem
            ),
            (52, 53, 48, 33, 34)
        );
        // Standard ABI and Open MPI (same numbers in both): INFO=34, INFO_KEY=31,
        // INFO_NOKEY=32, INFO_VALUE=33, DISP=26, ASSERT=22, KEYVAL=36, NAME=38, NO_MEM=39.
        for c in [&a, &o] {
            assert_eq!(
                (
                    c.err_info,
                    c.err_info_key,
                    c.err_info_nokey,
                    c.err_info_value
                ),
                (34, 31, 32, 33)
            );
            assert_eq!(
                (
                    c.err_disp,
                    c.err_assert,
                    c.err_keyval,
                    c.err_name,
                    c.err_no_mem
                ),
                (26, 22, 36, 38, 39)
            );
        }
        assert_eq!(
            (m.err_lastcode, a.err_lastcode, o.err_lastcode),
            (0x3fff_ffff, 16383, 92)
        );
    }

    #[test]
    fn attribute_keys_type_classes_and_combiner_take_each_familys_own_numbers() {
        let m = Consts::for_family(Family::Mpich, |_| 0);
        let a = Consts::for_family(Family::StandardAbi, |_| 0);
        let o = Consts::for_family(Family::OpenMpi, |_| 0);
        for (name, c) in [("mpich", &m), ("abi", &a), ("ompi", &o)] {
            let mut keys = [
                c.tag_ub,
                c.host,
                c.io,
                c.wtime_is_global,
                c.appnum,
                c.lastusedcode,
                c.universe_size,
            ];
            keys.sort_unstable();
            assert!(
                keys.windows(2).all(|w| w[0] != w[1]),
                "{name}: attribute keys collide"
            );
            let classes = [c.typeclass_integer, c.typeclass_real, c.typeclass_complex];
            assert!(
                classes[0] != classes[1] && classes[1] != classes[2] && classes[0] != classes[2],
                "{name}: type classes collide"
            );
        }
        // MPICH numbers REAL before INTEGER; the other two do the opposite.
        assert_eq!(
            (m.typeclass_real, m.typeclass_integer, m.typeclass_complex),
            (1, 2, 3)
        );
        assert_eq!(
            (a.typeclass_integer, a.typeclass_real, a.typeclass_complex),
            (192, 193, 194)
        );
        assert_eq!(
            (o.typeclass_integer, o.typeclass_real, o.typeclass_complex),
            (1, 2, 3)
        );
        assert_eq!(
            (m.combiner_named, a.combiner_named, o.combiner_named),
            (1, 101, 0)
        );
        assert_eq!(
            (m.io, m.host, m.wtime_is_global, m.lastusedcode),
            (0x6440_0005, 0x6440_0003, 0x6440_0007, 0x6440_000b)
        );
        assert_eq!(
            (a.io, a.host, a.wtime_is_global, a.lastusedcode),
            (502, 503, 504, 506)
        );
        assert_eq!(
            (o.io, o.host, o.wtime_is_global, o.lastusedcode),
            (2, 1, 3, 5)
        );
    }

    #[test]
    fn pointer_sentinels_hold_the_family_value() {
        // MPICH 4.3.2 `src/include/mpi.h.in`: `MPI_IN_PLACE` is `(void *) -1`;
        // `MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` are `extern int * const` variables, whose
        // contents the loader step reads (here from local variables).
        let (cell_a, cell_b) = (0x46618_usize, 0x22284_usize);
        let mut m = Consts::for_family(Family::Mpich, |_| unreachable!());
        assert_eq!(m.in_place, usize::MAX);
        let mut asked = Vec::new();
        // SAFETY: the closure returns the addresses of the live locals above.
        unsafe {
            m.resolve_variable_contents(Family::Mpich, |n| {
                asked.push(n.to_string());
                match n {
                    "MPI_UNWEIGHTED" => &cell_a as *const usize as usize,
                    _ => &cell_b as *const usize as usize,
                }
            })
        };
        assert_eq!(asked, ["MPI_UNWEIGHTED", "MPI_WEIGHTS_EMPTY"]);
        assert_eq!((m.unweighted, m.weights_empty), (cell_a, cell_b));
        // A missing symbol (address 0) is not dereferenced.
        let mut missing = Consts::for_family(Family::Mpich, |_| unreachable!());
        unsafe { missing.resolve_variable_contents(Family::Mpich, |_| 0) };
        assert_eq!((missing.unweighted, missing.weights_empty), (0, 0));
        // Open MPI 5.0.10 `ompi/include/mpi.h.in` and the standard ABI header: literals, and the
        // loader step leaves them alone.
        let mut a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        unsafe { a.resolve_variable_contents(Family::StandardAbi, |_| unreachable!()) };
        assert_eq!((a.in_place, a.unweighted, a.weights_empty), (1, 10, 11));
        let mut o = Consts::for_family(Family::OpenMpi, |_| 0x1000);
        unsafe { o.resolve_variable_contents(Family::OpenMpi, |_| unreachable!()) };
        assert_eq!((o.in_place, o.unweighted, o.weights_empty), (1, 2, 3));
    }

    /// The MPI-IO constants of each family, from the headers named in the comments of the tables.
    #[test]
    fn file_modes_and_seek_whence_follow_the_family_headers() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        let o = Consts::for_family(Family::OpenMpi, |_| 0x1000);
        let modes = |c: &Consts| {
            [
                c.mode_create,
                c.mode_rdonly,
                c.mode_rdwr,
                c.mode_excl,
                c.mode_delete_on_close,
                c.mode_append,
                c.mode_wronly,
                c.mode_unique_open,
                c.mode_sequential,
            ]
        };
        assert_eq!(modes(&m), [1, 2, 8, 64, 16, 128, 4, 32, 256]);
        assert_eq!(
            modes(&o),
            modes(&m),
            "Open MPI and ROMIO share their values"
        );
        assert_eq!(modes(&a), [2, 16, 32, 8, 4, 1, 256, 128, 64]);
        for (family, c) in [("mpich", &m), ("open mpi", &o), ("standard abi", &a)] {
            // The modes are OR-ed together, so each is a distinct single bit.
            let bits = modes(c);
            for (i, x) in bits.iter().enumerate() {
                assert_eq!(x.count_ones(), 1, "{family}: mode {x} is not one bit");
                for y in &bits[i + 1..] {
                    assert_ne!(x, y, "{family}: two modes share a value");
                }
            }
            let whence = [c.seek_set, c.seek_cur, c.seek_end];
            assert!(
                whence[0] != whence[1] && whence[1] != whence[2] && whence[0] != whence[2],
                "{family}: SEEK_* must be distinct"
            );
        }
        assert_eq!((m.seek_set, m.seek_cur, m.seek_end), (600, 602, 604));
        assert_eq!((o.seek_set, o.seek_cur, o.seek_end), (600, 602, 604));
        assert_eq!((a.seek_set, a.seek_cur, a.seek_end), (403, 401, 402));
        // `MPI_DISPLACEMENT_CURRENT`: a literal in ROMIO and Open MPI, `-1` in the standard ABI.
        assert_eq!(
            (
                m.displacement_current,
                o.displacement_current,
                a.displacement_current
            ),
            (-54_278_278, -54_278_278, -1)
        );
        // `MPI_FILE_NULL`: a literal in MPICH (a null pointer) and in the standard ABI, an
        // address in Open MPI.
        assert_eq!((m.file_null, a.file_null), (0, 0x118));
        assert_eq!(o.file_null, 0x1000);
    }

    /// The one-sided window constants of each family, from the headers named in the `rma_windows`
    /// citation. The values are pinned per family and the invariants that a swap or a copy from
    /// another family would break are checked on their own.
    #[test]
    fn window_constants_follow_the_family_headers() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        let o = Consts::for_family(Family::OpenMpi, |_| 0x1000);
        let assertions = |c: &Consts| {
            [
                c.win_mode_nocheck,
                c.win_mode_nostore,
                c.win_mode_noput,
                c.win_mode_noprecede,
                c.win_mode_nosucceed,
            ]
        };
        // NOCHECK, NOSTORE, NOPUT, NOPRECEDE, NOSUCCEED.
        assert_eq!(assertions(&m), [1024, 2048, 4096, 8192, 16384]);
        assert_eq!(assertions(&o), [1, 8, 4, 2, 16]);
        assert_eq!(assertions(&a), [1024, 8192, 4096, 2048, 16384]);
        for (family, c) in [("mpich", &m), ("open mpi", &o), ("standard abi", &a)] {
            // The assertions are OR-ed together, so each is a distinct single bit.
            let bits = assertions(c);
            assert!(
                bits.iter().all(|b| b.count_ones() == 1),
                "{family}: an assertion is not a single bit"
            );
            assert_eq!(
                bits.iter().fold(0, |all, b| all | b).count_ones(),
                5,
                "{family}: assertions overlap"
            );
            assert_ne!(c.lock_exclusive, c.lock_shared, "{family}: lock types");
            let mut flavors = [
                c.win_flavor_create,
                c.win_flavor_allocate,
                c.win_flavor_dynamic,
                c.win_flavor_shared,
            ];
            flavors.sort_unstable();
            assert!(
                flavors.windows(2).all(|w| w[0] != w[1]),
                "{family}: window flavors"
            );
            assert_ne!(c.win_separate, c.win_unified, "{family}: memory models");
            // The five window keys differ from each other and from the other predefined keys.
            let mut keys = vec![
                c.win_base,
                c.win_size,
                c.win_disp_unit,
                c.win_create_flavor,
                c.win_model,
                c.tag_ub,
                c.host,
                c.io,
                c.wtime_is_global,
                c.appnum,
                c.lastusedcode,
                c.universe_size,
            ];
            keys.sort_unstable();
            assert!(
                keys.windows(2).all(|w| w[0] != w[1]),
                "{family}: attribute keys collide"
            );
        }
        let keys = |c: &Consts| {
            [
                c.win_base,
                c.win_size,
                c.win_disp_unit,
                c.win_create_flavor,
                c.win_model,
            ]
        };
        assert_eq!(
            keys(&m),
            [
                0x6600_0001,
                0x6600_0003,
                0x6600_0005,
                0x6600_0007,
                0x6600_0009
            ]
        );
        // Open MPI numbers the keys by enumerator, after the seven that precede them.
        assert_eq!(keys(&o), [7, 8, 9, 10, 11]);
        assert_eq!(keys(&a), [601, 603, 602, 604, 605]);
        let others = |c: &Consts| {
            [
                c.lock_exclusive,
                c.lock_shared,
                c.win_flavor_create,
                c.win_flavor_allocate,
                c.win_flavor_dynamic,
                c.win_flavor_shared,
                c.win_separate,
                c.win_unified,
            ]
        };
        assert_eq!(others(&m), [234, 235, 1, 2, 3, 4, 1, 2]);
        // Open MPI numbers UNIFIED 0 and SEPARATE 1, MPICH the other way round and from 1.
        assert_eq!(others(&o), [1, 2, 1, 2, 3, 4, 1, 0]);
        assert_eq!(others(&a), [301, 302, 311, 312, 313, 314, 322, 321]);
        // `MPI_WIN_NULL`: a literal in MPICH and in the standard ABI, an address in Open MPI.
        assert_eq!((m.win_null, a.win_null), (0x2000_0000, 0x110));
        assert_eq!(o.win_null, 0x1000);
    }

    /// `MPI_REPLACE` and `MPI_NO_OP`, from the headers named in the `rma_ops` citation. They are
    /// pinned per family and must be distinct from each other and from the reductions: a row set
    /// to another op's value would turn an accumulate into a different operation.
    #[test]
    fn replace_and_no_op_follow_the_family_headers() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        let mut next = 0x1000;
        let o = Consts::for_family(Family::OpenMpi, |_| {
            next += 0x100;
            next
        });
        assert_eq!((m.op_replace, m.op_no_op), (0x5800_000d, 0x5800_000e));
        assert_eq!((a.op_replace, a.op_no_op), (0x3c, 0x3d));
        for (family, c) in [("mpich", &m), ("open mpi", &o), ("standard abi", &a)] {
            let ops = [
                c.op_max,
                c.op_min,
                c.op_sum,
                c.op_prod,
                c.op_land,
                c.op_band,
                c.op_lor,
                c.op_bor,
                c.op_lxor,
                c.op_bxor,
                c.op_minloc,
                c.op_maxloc,
                c.op_replace,
                c.op_no_op,
            ];
            let mut sorted = ops;
            sorted.sort_unstable();
            assert!(
                sorted.windows(2).all(|w| w[0] != w[1]),
                "{family}: an op shares a handle with another"
            );
        }
        // Open MPI: the two are the addresses of their own symbols, read once each.
        let mut seen = Vec::new();
        let _ = Consts::for_family(Family::OpenMpi, |n| {
            seen.push(n.to_string());
            0x1000 + seen.len()
        });
        for symbol in ["ompi_mpi_op_replace", "ompi_mpi_op_no_op"] {
            assert_eq!(seen.iter().filter(|n| *n == symbol).count(), 1, "{symbol}");
        }
    }

    #[test]
    fn open_mpi_constants_are_addresses_read_once() {
        let mut seen = Vec::new();
        let o = Consts::for_family(Family::OpenMpi, |n| {
            seen.push(n.to_string());
            0x1000 + seen.len()
        });
        assert!(seen.contains(&"ompi_mpi_comm_world".to_string()));
        assert_eq!(
            seen.iter().filter(|n| *n == "ompi_mpi_file_null").count(),
            1,
            "MPI_FILE_NULL is the address of `ompi_mpi_file_null`, read once"
        );
        for op in ["ompi_mpi_op_min", "ompi_mpi_op_max", "ompi_mpi_op_sum"] {
            assert_eq!(seen.iter().filter(|n| *n == op).count(), 1, "{op}");
        }
        // No symbol is read twice (the aliases `LONG_LONG` and `C_COMPLEX` share a field) and
        // every one is an `ompi_` data symbol.
        let mut unique = seen.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), seen.len(), "a symbol was resolved twice");
        assert!(seen.iter().all(|n| n.starts_with("ompi_")));
        for symbol in [
            "ompi_mpi_long",
            "ompi_mpi_op_prod",
            "ompi_mpi_op_maxloc",
            "ompi_mpi_op_minloc",
            "ompi_mpi_op_replace",
            "ompi_mpi_op_no_op",
            "ompi_mpi_longdbl_int",
            "ompi_mpi_2int",
            "ompi_mpi_integer4",
            "ompi_mpi_dblprec",
            "ompi_mpi_2dblprec",
            "ompi_mpi_real16",
            "ompi_mpi_complex32",
        ] {
            assert!(seen.iter().any(|n| n == symbol), "{symbol} not resolved");
        }
        assert_ne!(o.comm_world, o.comm_self);
        assert!(o.op_min != o.op_max && o.op_max != o.op_sum && o.op_min != o.op_sum);
        assert_eq!((o.tag_ub, o.status_ignore, o.proc_null), (0, 0, -2));
    }

    /// Every datatype field added with the C, C++ and Fortran constants, with the size in
    /// bytes of the C or Fortran type it names (pair types: the two members, no padding;
    /// `None` where the size depends on the platform).
    macro_rules! carried_datatypes {
        ($c:expr) => {{
            $c.datatype_sizes()
        }};
    }

    /// The reduction ops added with the datatypes.
    macro_rules! carried_ops {
        ($c:expr) => {{
            let c = &$c;
            vec![
                ("op_prod", c.op_prod),
                ("op_land", c.op_land),
                ("op_band", c.op_band),
                ("op_lor", c.op_lor),
                ("op_bor", c.op_bor),
                ("op_lxor", c.op_lxor),
                ("op_bxor", c.op_bxor),
                ("op_minloc", c.op_minloc),
                ("op_maxloc", c.op_maxloc),
                ("op_replace", c.op_replace),
                ("op_no_op", c.op_no_op),
            ]
        }};
    }

    #[test]
    fn mpich_scalar_datatype_handles_encode_their_size() {
        // `0x4c00ssnn`: builtin datatype, `ss` the size in bytes. The pair types are the
        // "direct" kind (`0x8c...`) and carry no size.
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        for (name, h, size) in carried_datatypes!(m) {
            let h = h as u32;
            let pair = [
                "float_int",
                "double_int",
                "long_int",
                "short_int",
                "long_double_int",
            ];
            if pair.contains(&name) {
                assert_eq!(
                    h >> 24,
                    0x8c,
                    "{name} = {h:#x}: pair types are direct handles"
                );
                continue;
            }
            assert_eq!(h >> 24, 0x4c, "{name} = {h:#x}: not a builtin datatype");
            if let Some(size) = size {
                assert_eq!(((h >> 8) & 0xff) as usize, size, "{name} = {h:#x}");
            }
        }
    }

    #[test]
    fn standard_abi_datatype_and_op_handles_are_in_their_ranges() {
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        for (name, h, _) in carried_datatypes!(a) {
            // `0x200` is MPI_DATATYPE_NULL; the predefined datatypes are `0x201..=0x2ff`.
            assert!((0x201..=0x2ff).contains(&h), "{name} = {h:#x}");
        }
        for (name, h) in carried_ops!(a) {
            assert!((0x21..=0x3f).contains(&h), "{name} = {h:#x}");
        }
    }

    #[test]
    fn carried_datatype_and_op_handles_are_distinct_in_every_family() {
        for family in [Family::Mpich, Family::StandardAbi, Family::OpenMpi] {
            let mut next = 0x1000;
            let c = Consts::for_family(family, |_| {
                next += 0x100;
                next
            });
            let mut all: Vec<(&str, usize)> = carried_datatypes!(c)
                .into_iter()
                .map(|(n, h, _)| (n, h))
                .collect();
            all.extend(carried_ops!(c));
            // The handles that were carried before.
            all.extend([
                ("byte", c.byte),
                ("int8_t", c.int8_t),
                ("int16_t", c.int16_t),
                ("int32_t", c.int32_t),
                ("int64_t", c.int64_t),
                ("uint8_t", c.uint8_t),
                ("uint16_t", c.uint16_t),
                ("uint32_t", c.uint32_t),
                ("uint64_t", c.uint64_t),
                ("float", c.float),
                ("double", c.double),
                ("c_bool", c.c_bool),
                ("op_min", c.op_min),
                ("op_max", c.op_max),
                ("op_sum", c.op_sum),
                ("datatype_null", c.datatype_null),
            ]);
            let mut seen = std::collections::HashMap::new();
            for (name, h) in all {
                if let Some(other) = seen.insert(h, name) {
                    panic!("{family:?}: {name} and {other} share the handle {h:#x}");
                }
            }
        }
    }

    #[test]
    fn null_and_zero_handles_are_not_plausible() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        assert!(!m.comm_handle_is_plausible(0));
        assert!(!m.comm_handle_is_plausible(m.comm_null));
        assert!(m.comm_handle_is_plausible(m.comm_world));
    }

    /// The MPICH builtin handles with the object class of their field: comm = 1, group = 2,
    /// datatype = 3, errhandler = 5, op = 6.
    fn mpich_builtin_handles(c: &Consts) -> Vec<(&'static str, usize, u32)> {
        vec![
            ("comm_world", c.comm_world, 1),
            ("comm_self", c.comm_self, 1),
            ("group_empty", c.group_empty, 2),
            ("byte", c.byte, 3),
            ("int8_t", c.int8_t, 3),
            ("int16_t", c.int16_t, 3),
            ("int32_t", c.int32_t, 3),
            ("int64_t", c.int64_t, 3),
            ("uint8_t", c.uint8_t, 3),
            ("uint16_t", c.uint16_t, 3),
            ("uint32_t", c.uint32_t, 3),
            ("uint64_t", c.uint64_t, 3),
            ("float", c.float, 3),
            ("double", c.double, 3),
            ("c_bool", c.c_bool, 3),
            ("errors_are_fatal", c.errors_are_fatal, 5),
            ("errors_return", c.errors_return, 5),
            ("op_min", c.op_min, 6),
            ("op_max", c.op_max, 6),
            ("op_sum", c.op_sum, 6),
            ("op_replace", c.op_replace, 6),
            ("op_no_op", c.op_no_op, 6),
        ]
    }

    #[test]
    fn mpich_handles_have_the_builtin_kind_and_the_object_class_of_their_field() {
        let m = Consts::for_family(Family::Mpich, |_| unreachable!());
        for (name, h, class) in mpich_builtin_handles(&m) {
            let h = h as u32;
            assert_eq!(h >> 30, 0b01, "{name} = {h:#x}: not a builtin handle");
            assert_eq!(
                (h >> 26) & 0xf,
                class,
                "{name} = {h:#x}: wrong object class"
            );
        }
        // Negative witness: the null handles are of the invalid kind.
        for (name, h) in [
            ("comm_null", m.comm_null),
            ("datatype_null", m.datatype_null),
            ("group_null", m.group_null),
            ("info_null", m.info_null),
            ("message_null", m.message_null),
            ("request_null", m.request_null),
            ("win_null", m.win_null),
        ] {
            assert_eq!(
                (h as u32) >> 30,
                0b00,
                "{name} = {h:#x}: not an invalid handle"
            );
        }
    }

    #[test]
    fn standard_abi_op_handles_are_in_the_op_range() {
        let a = Consts::for_family(Family::StandardAbi, |_| unreachable!());
        let ops = [a.op_min, a.op_max, a.op_sum];
        for op in ops {
            // 0x20 is MPI_OP_NULL; the predefined ops start above it.
            assert!((0x21..=0x2f).contains(&op), "{op:#x}");
        }
        assert!(ops[0] != ops[1] && ops[1] != ops[2] && ops[0] != ops[2]);
        let others = [
            a.comm_world,
            a.comm_self,
            a.comm_null,
            a.datatype_null,
            a.info_null,
            a.message_null,
            a.message_no_proc,
            a.request_null,
            a.group_null,
            a.group_empty,
            a.errors_are_fatal,
            a.errors_return,
            a.file_null,
            a.win_null,
            a.byte,
            a.int8_t,
            a.int16_t,
            a.int32_t,
            a.int64_t,
            a.uint8_t,
            a.uint16_t,
            a.uint32_t,
            a.uint64_t,
            a.float,
            a.double,
            a.c_bool,
        ];
        for h in others {
            assert!(!ops.contains(&h), "handle {h:#x} collides with an op");
        }
    }
}
