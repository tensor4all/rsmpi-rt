//! Per-family predefined constants (docs/design/mpi-native-abi.md §2 and §4).
//!
//! MPICH ABI and standard ABI: integer literals from the family's `mpi.h`. Open MPI: the
//! **addresses** of exported `ompi_*` data symbols, read once. Sources, one per family:
//! MPICH `pmodels/mpich` `src/include/mpi.h.in` at v5.0.2 (error classes also checked at
//! v4.2.3: identical); Intel MPI 2021.19 headers; Open MPI v4.1.6 `ompi/include/mpi.h.in` and
//! binary; standard ABI `mpi-forum/mpi-abi-stubs` `d224b2bf` `mpi.h`.
//!
//! The pointer sentinels `MPI_IN_PLACE`, `MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` are the family's
//! own values too: MPICH 4.3.2 `src/include/mpi.h.in` (`(void *) -1`; `extern int * const`
//! variables, whose **contents** are read, see [`Consts::unweighted`]), Open MPI 5.0.10
//! `ompi/include/mpi.h.in` (`1`, `2`, `3`) and the standard ABI header (`1`, `10`, `11`).
//! `MPI_STATUS_IGNORE` is the neutral null for callers; `status_ignore` is the value the thunks
//! substitute.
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

/// The constants the carried function set and rsmpi-rt's communicator path read.
#[derive(Clone, Debug)]
pub struct Consts {
    pub comm_world: usize,
    pub comm_self: usize,
    pub comm_null: usize,
    pub datatype_null: usize,
    pub info_null: usize,
    pub message_null: usize,
    pub message_no_proc: usize,
    pub request_null: usize,
    pub group_null: usize,
    pub group_empty: usize,
    pub errors_are_fatal: usize,
    pub errors_return: usize,
    /// `MPI_STATUS_IGNORE` as the family's C library expects it (address value).
    pub status_ignore: usize,
    /// `MPI_IN_PLACE` as the family's C library expects it (pointer value).
    pub in_place: usize,
    /// `MPI_UNWEIGHTED` (pointer value). MPICH exports it as an `int * const` variable, so
    /// [`Consts::for_family`] leaves it 0 for MPICH and the loader fills in the variable's
    /// contents (`Consts::resolve_variable_contents`).
    pub unweighted: usize,
    /// `MPI_WEIGHTS_EMPTY` (pointer value; see [`Consts::unweighted`]).
    pub weights_empty: usize,
    pub any_source: c_int,
    pub any_tag: c_int,
    pub proc_null: c_int,
    pub undefined: c_int,
    pub thread_single: c_int,
    pub thread_funneled: c_int,
    pub thread_serialized: c_int,
    pub thread_multiple: c_int,
    pub tag_ub: c_int,
    pub appnum: c_int,
    pub universe_size: c_int,
    pub ident: c_int,
    pub congruent: c_int,
    pub similar: c_int,
    pub unequal: c_int,
    pub cart: c_int,
    pub graph: c_int,
    pub dist_graph: c_int,
    pub comm_type_shared: c_int,
    pub max_processor_name: c_int,
    pub max_library_version_string: c_int,
    // Error classes (predefined, not the MPI-4 additions), predefined attribute keys, the type
    // classes of `MPI_Type_match_size` and `MPI_COMBINER_NAMED`.
    pub err_access: c_int,
    pub err_amode: c_int,
    pub err_arg: c_int,
    pub err_assert: c_int,
    pub err_bad_file: c_int,
    pub err_base: c_int,
    pub err_buffer: c_int,
    pub err_comm: c_int,
    pub err_conversion: c_int,
    pub err_count: c_int,
    pub err_dims: c_int,
    pub err_disp: c_int,
    pub err_dup_datarep: c_int,
    pub err_file: c_int,
    pub err_file_exists: c_int,
    pub err_file_in_use: c_int,
    pub err_group: c_int,
    pub err_info: c_int,
    pub err_info_key: c_int,
    pub err_info_nokey: c_int,
    pub err_info_value: c_int,
    pub err_intern: c_int,
    pub err_in_status: c_int,
    pub err_io: c_int,
    pub err_keyval: c_int,
    pub err_lastcode: c_int,
    pub err_locktype: c_int,
    pub err_name: c_int,
    pub err_not_same: c_int,
    pub err_no_mem: c_int,
    pub err_no_space: c_int,
    pub err_no_such_file: c_int,
    pub err_op: c_int,
    pub err_other: c_int,
    pub err_pending: c_int,
    pub err_port: c_int,
    pub err_quota: c_int,
    pub err_rank: c_int,
    pub err_read_only: c_int,
    pub err_request: c_int,
    pub err_rma_attach: c_int,
    pub err_rma_conflict: c_int,
    pub err_rma_flavor: c_int,
    pub err_rma_range: c_int,
    pub err_rma_shared: c_int,
    pub err_rma_sync: c_int,
    pub err_root: c_int,
    pub err_service: c_int,
    pub err_size: c_int,
    pub err_spawn: c_int,
    pub err_tag: c_int,
    pub err_topology: c_int,
    pub err_truncate: c_int,
    pub err_type: c_int,
    pub err_unknown: c_int,
    pub err_unsupported_datarep: c_int,
    pub err_unsupported_operation: c_int,
    pub err_win: c_int,
    pub host: c_int,
    pub io: c_int,
    pub wtime_is_global: c_int,
    pub lastusedcode: c_int,
    pub typeclass_integer: c_int,
    pub typeclass_real: c_int,
    pub typeclass_complex: c_int,
    pub combiner_named: c_int,
    pub byte: usize,
    pub int8_t: usize,
    pub int16_t: usize,
    pub int32_t: usize,
    pub int64_t: usize,
    pub uint8_t: usize,
    pub uint16_t: usize,
    pub uint32_t: usize,
    pub uint64_t: usize,
    pub float: usize,
    pub double: usize,
    pub c_bool: usize,
    pub op_min: usize,
    pub op_max: usize,
    pub op_sum: usize,
    // C datatypes.
    pub char: usize,
    pub signed_char: usize,
    pub unsigned_char: usize,
    pub short: usize,
    pub unsigned_short: usize,
    pub int: usize,
    pub unsigned: usize,
    pub long: usize,
    pub unsigned_long: usize,
    pub long_long_int: usize,
    pub unsigned_long_long: usize,
    pub long_double: usize,
    pub wchar: usize,
    pub packed: usize,
    pub aint: usize,
    pub count: usize,
    pub offset: usize,
    pub c_float_complex: usize,
    pub c_double_complex: usize,
    pub c_long_double_complex: usize,
    pub cxx_bool: usize,
    pub cxx_float_complex: usize,
    pub cxx_double_complex: usize,
    pub cxx_long_double_complex: usize,
    // MAXLOC/MINLOC pair datatypes.
    pub float_int: usize,
    pub double_int: usize,
    pub long_int: usize,
    pub two_int: usize,
    pub short_int: usize,
    pub long_double_int: usize,
    // Fortran datatypes.
    pub integer: usize,
    pub integer1: usize,
    pub integer2: usize,
    pub integer4: usize,
    pub integer8: usize,
    pub real: usize,
    pub real4: usize,
    pub real8: usize,
    pub double_precision: usize,
    pub complex: usize,
    pub complex8: usize,
    pub complex16: usize,
    pub double_complex: usize,
    pub logical: usize,
    pub character: usize,
    pub two_integer: usize,
    pub two_real: usize,
    pub two_double_precision: usize,
    pub real16: usize,
    pub complex32: usize,
    // Predefined reduction ops.
    pub op_prod: usize,
    pub op_land: usize,
    pub op_band: usize,
    pub op_lor: usize,
    pub op_bor: usize,
    pub op_lxor: usize,
    pub op_bxor: usize,
    pub op_minloc: usize,
    pub op_maxloc: usize,
    /// Offsets of `MPI_SOURCE`, `MPI_TAG`, `MPI_ERROR` in the family's `MPI_Status`.
    pub status_offsets: (usize, usize, usize),
}

/// `MPI_SUCCESS` is 0 in every family.
pub const SUCCESS: c_int = 0;

/// Smaller than the largest family's value, so a buffer of this size is always enough:
/// 8192 for the version string, 1024 for the error string (twice the 512 of MPICH and the
/// standard ABI).
pub const VERSION_BUFFER: usize = 8192;
/// See [`VERSION_BUFFER`].
pub const ERROR_BUFFER: usize = 1024;

impl Consts {
    /// The table of `family`. `addr` resolves an exported data symbol to its address; it
    /// is called only for [`Family::OpenMpi`].
    pub fn for_family(family: Family, mut addr: impl FnMut(&str) -> usize) -> Consts {
        match family {
            Family::Mpich => Consts {
                comm_world: 0x4400_0000,
                comm_self: 0x4400_0001,
                comm_null: 0x0400_0000,
                datatype_null: 0x0c00_0000,
                info_null: 0x1c00_0000,
                message_null: 0x2c00_0000,
                message_no_proc: 0x6c00_0000,
                request_null: 0x2c00_0000,
                group_null: 0x0800_0000,
                group_empty: 0x4800_0000,
                errors_are_fatal: 0x5400_0000,
                errors_return: 0x5400_0001,
                status_ignore: 1,
                in_place: usize::MAX,
                unweighted: 0,
                weights_empty: 0,
                any_source: -2,
                any_tag: -1,
                proc_null: -1,
                undefined: -32766,
                thread_single: 0,
                thread_funneled: 1,
                thread_serialized: 2,
                thread_multiple: 3,
                tag_ub: 0x6440_0001,
                appnum: 0x6440_000d,
                universe_size: 0x6440_0009,
                ident: 0,
                congruent: 1,
                similar: 2,
                unequal: 3,
                graph: 1,
                cart: 2,
                dist_graph: 3,
                comm_type_shared: 1,
                max_processor_name: 128,
                max_library_version_string: 8192,
                err_access: 20,
                err_amode: 21,
                err_arg: 12,
                err_assert: 53,
                err_bad_file: 22,
                err_base: 46,
                err_buffer: 1,
                err_comm: 5,
                err_conversion: 23,
                err_count: 2,
                err_dims: 11,
                err_disp: 52,
                err_dup_datarep: 24,
                err_file: 27,
                err_file_exists: 25,
                err_file_in_use: 26,
                err_group: 8,
                err_info: 28,
                err_info_key: 29,
                err_info_nokey: 31,
                err_info_value: 30,
                err_intern: 16,
                err_in_status: 17,
                err_io: 32,
                err_keyval: 48,
                err_lastcode: 0x3fff_ffff,
                err_locktype: 47,
                err_name: 33,
                err_not_same: 35,
                err_no_mem: 34,
                err_no_space: 36,
                err_no_such_file: 37,
                err_op: 9,
                err_other: 15,
                err_pending: 18,
                err_port: 38,
                err_quota: 39,
                err_rank: 6,
                err_read_only: 40,
                err_request: 19,
                err_rma_attach: 56,
                err_rma_conflict: 49,
                err_rma_flavor: 58,
                err_rma_range: 55,
                err_rma_shared: 57,
                err_rma_sync: 50,
                err_root: 7,
                err_service: 41,
                err_size: 51,
                err_spawn: 42,
                err_tag: 4,
                err_topology: 10,
                err_truncate: 14,
                err_type: 3,
                err_unknown: 13,
                err_unsupported_datarep: 43,
                err_unsupported_operation: 44,
                err_win: 45,
                host: 0x6440_0003,
                io: 0x6440_0005,
                wtime_is_global: 0x6440_0007,
                lastusedcode: 0x6440_000b,
                typeclass_integer: 2,
                typeclass_real: 1,
                typeclass_complex: 3,
                combiner_named: 1,
                byte: 0x4c00_010d,
                int8_t: 0x4c00_0137,
                int16_t: 0x4c00_0238,
                int32_t: 0x4c00_0439,
                int64_t: 0x4c00_083a,
                uint8_t: 0x4c00_013b,
                uint16_t: 0x4c00_023c,
                uint32_t: 0x4c00_043d,
                uint64_t: 0x4c00_083e,
                float: 0x4c00_040a,
                double: 0x4c00_080b,
                c_bool: 0x4c00_013f,
                op_max: 0x5800_0001,
                op_min: 0x5800_0002,
                op_sum: 0x5800_0003,
                // C datatypes.
                char: 0x4c000101,
                signed_char: 0x4c000118,
                unsigned_char: 0x4c000102,
                short: 0x4c000203,
                unsigned_short: 0x4c000204,
                int: 0x4c000405,
                unsigned: 0x4c000406,
                long: 0x4c000807,
                unsigned_long: 0x4c000808,
                long_long_int: 0x4c000809,
                unsigned_long_long: 0x4c000819,
                long_double: 0x4c00100c,
                wchar: 0x4c00040e,
                packed: 0x4c00010f,
                aint: 0x4c000843,
                count: 0x4c000845,
                offset: 0x4c000844,
                c_float_complex: 0x4c000840,
                c_double_complex: 0x4c001041,
                c_long_double_complex: 0x4c002042,
                cxx_bool: 0x4c000133,
                cxx_float_complex: 0x4c000834,
                cxx_double_complex: 0x4c001035,
                cxx_long_double_complex: 0x4c002036,
                // MAXLOC/MINLOC pair datatypes.
                float_int: 0x8c000000,
                double_int: 0x8c000001,
                long_int: 0x8c000002,
                two_int: 0x4c000816,
                short_int: 0x8c000003,
                long_double_int: 0x8c000004,
                // Fortran datatypes.
                integer: 0x4c00041b,
                integer1: 0x4c00012d,
                integer2: 0x4c00022f,
                integer4: 0x4c000430,
                integer8: 0x4c000831,
                real: 0x4c00041c,
                real4: 0x4c000427,
                real8: 0x4c000829,
                double_precision: 0x4c00081f,
                complex: 0x4c00081e,
                complex8: 0x4c000828,
                complex16: 0x4c00102a,
                double_complex: 0x4c001022,
                logical: 0x4c00041d,
                character: 0x4c00011a,
                two_integer: 0x4c000820,
                two_real: 0x4c000821,
                two_double_precision: 0x4c001023,
                real16: 0x4c00102b,
                complex32: 0x4c00202c,
                // Predefined reduction ops.
                op_prod: 0x58000004,
                op_land: 0x58000005,
                op_band: 0x58000006,
                op_lor: 0x58000007,
                op_bor: 0x58000008,
                op_lxor: 0x58000009,
                op_bxor: 0x5800000a,
                op_minloc: 0x5800000b,
                op_maxloc: 0x5800000c,
                status_offsets: (8, 12, 16),
            },
            Family::StandardAbi => Consts {
                comm_world: 0x101,
                comm_self: 0x102,
                comm_null: 0x100,
                datatype_null: 0x200,
                info_null: 0x130,
                message_null: 0x128,
                message_no_proc: 0x129,
                request_null: 0x180,
                group_null: 0x108,
                group_empty: 0x109,
                errors_are_fatal: 0x141,
                errors_return: 0x143,
                status_ignore: 0,
                in_place: 1,
                unweighted: 10,
                weights_empty: 11,
                any_source: -1,
                any_tag: -2,
                proc_null: -3,
                undefined: -32766,
                thread_single: 0,
                thread_funneled: 1024,
                thread_serialized: 2048,
                thread_multiple: 4096,
                tag_ub: 501,
                appnum: 505,
                universe_size: 507,
                ident: 201,
                congruent: 202,
                similar: 203,
                unequal: 204,
                cart: 211,
                graph: 212,
                dist_graph: 213,
                comm_type_shared: 221,
                max_processor_name: 256,
                max_library_version_string: 8192,
                err_access: 20,
                err_amode: 21,
                err_arg: 13,
                err_assert: 22,
                err_bad_file: 23,
                err_base: 24,
                err_buffer: 1,
                err_comm: 5,
                err_conversion: 25,
                err_count: 2,
                err_dims: 12,
                err_disp: 26,
                err_dup_datarep: 27,
                err_file: 30,
                err_file_exists: 28,
                err_file_in_use: 29,
                err_group: 9,
                err_info: 34,
                err_info_key: 31,
                err_info_nokey: 32,
                err_info_value: 33,
                err_intern: 17,
                err_in_status: 19,
                err_io: 35,
                err_keyval: 36,
                err_lastcode: 16383,
                err_locktype: 37,
                err_name: 38,
                err_not_same: 40,
                err_no_mem: 39,
                err_no_space: 41,
                err_no_such_file: 42,
                err_op: 10,
                err_other: 16,
                err_pending: 18,
                err_port: 43,
                err_quota: 44,
                err_rank: 6,
                err_read_only: 45,
                err_request: 7,
                err_rma_attach: 46,
                err_rma_conflict: 47,
                err_rma_flavor: 57,
                err_rma_range: 48,
                err_rma_shared: 49,
                err_rma_sync: 50,
                err_root: 8,
                err_service: 51,
                err_size: 52,
                err_spawn: 53,
                err_tag: 4,
                err_topology: 11,
                err_truncate: 15,
                err_type: 3,
                err_unknown: 14,
                err_unsupported_datarep: 54,
                err_unsupported_operation: 55,
                err_win: 56,
                host: 503,
                io: 502,
                wtime_is_global: 504,
                lastusedcode: 506,
                typeclass_integer: 192,
                typeclass_real: 193,
                typeclass_complex: 194,
                combiner_named: 101,
                byte: 0x247,
                int8_t: 0x240,
                int16_t: 0x248,
                int32_t: 0x250,
                int64_t: 0x258,
                uint8_t: 0x241,
                uint16_t: 0x249,
                uint32_t: 0x251,
                uint64_t: 0x259,
                float: 0x210,
                double: 0x214,
                c_bool: 0x238,
                op_sum: 0x21,
                op_min: 0x22,
                op_max: 0x23,
                // C datatypes.
                char: 0x243,
                signed_char: 0x244,
                unsigned_char: 0x245,
                short: 0x208,
                unsigned_short: 0x20c,
                int: 0x209,
                unsigned: 0x20d,
                long: 0x20a,
                unsigned_long: 0x20e,
                long_long_int: 0x20b,
                unsigned_long_long: 0x20f,
                long_double: 0x220,
                wchar: 0x23c,
                packed: 0x207,
                aint: 0x201,
                count: 0x202,
                offset: 0x203,
                c_float_complex: 0x212,
                c_double_complex: 0x216,
                c_long_double_complex: 0x224,
                cxx_bool: 0x239,
                cxx_float_complex: 0x213,
                cxx_double_complex: 0x217,
                cxx_long_double_complex: 0x225,
                // MAXLOC/MINLOC pair datatypes.
                float_int: 0x228,
                double_int: 0x229,
                long_int: 0x22a,
                two_int: 0x22b,
                short_int: 0x22c,
                long_double_int: 0x22d,
                // Fortran datatypes.
                integer: 0x219,
                integer1: 0x2c1,
                integer2: 0x2c9,
                integer4: 0x2d1,
                integer8: 0x2d9,
                real: 0x21a,
                real4: 0x2d2,
                real8: 0x2da,
                double_precision: 0x21c,
                complex: 0x21b,
                complex8: 0x2db,
                complex16: 0x2e3,
                double_complex: 0x21d,
                logical: 0x218,
                character: 0x21e,
                two_integer: 0x232,
                two_real: 0x230,
                two_double_precision: 0x231,
                real16: 0x2e2,
                complex32: 0x2eb,
                // Predefined reduction ops.
                op_prod: 0x24,
                op_land: 0x30,
                op_band: 0x28,
                op_lor: 0x31,
                op_bor: 0x29,
                op_lxor: 0x32,
                op_bxor: 0x2a,
                op_minloc: 0x38,
                op_maxloc: 0x39,
                status_offsets: (0, 4, 8),
            },
            Family::OpenMpi => Consts {
                comm_world: addr("ompi_mpi_comm_world"),
                comm_self: addr("ompi_mpi_comm_self"),
                comm_null: addr("ompi_mpi_comm_null"),
                datatype_null: addr("ompi_mpi_datatype_null"),
                info_null: addr("ompi_mpi_info_null"),
                message_null: addr("ompi_message_null"),
                message_no_proc: addr("ompi_message_no_proc"),
                request_null: addr("ompi_request_null"),
                group_null: addr("ompi_mpi_group_null"),
                group_empty: addr("ompi_mpi_group_empty"),
                errors_are_fatal: addr("ompi_mpi_errors_are_fatal"),
                errors_return: addr("ompi_mpi_errors_return"),
                status_ignore: 0,
                in_place: 1,
                unweighted: 2,
                weights_empty: 3,
                any_source: -1,
                any_tag: -1,
                proc_null: -2,
                undefined: -32766,
                thread_single: 0,
                thread_funneled: 1,
                thread_serialized: 2,
                thread_multiple: 3,
                // Attribute keys are the enum order of `mpi.h.in`: TAG_UB, HOST, IO,
                // WTIME_IS_GLOBAL, APPNUM, LASTUSEDCODE, UNIVERSE_SIZE.
                tag_ub: 0,
                appnum: 4,
                universe_size: 6,
                ident: 0,
                congruent: 1,
                similar: 2,
                unequal: 3,
                cart: 1,
                graph: 2,
                dist_graph: 3,
                comm_type_shared: 0,
                max_processor_name: 256,
                max_library_version_string: 256,
                err_access: 20,
                err_amode: 21,
                err_arg: 13,
                err_assert: 22,
                err_bad_file: 23,
                err_base: 24,
                err_buffer: 1,
                err_comm: 5,
                err_conversion: 25,
                err_count: 2,
                err_dims: 12,
                err_disp: 26,
                err_dup_datarep: 27,
                err_file: 30,
                err_file_exists: 28,
                err_file_in_use: 29,
                err_group: 9,
                err_info: 34,
                err_info_key: 31,
                err_info_nokey: 32,
                err_info_value: 33,
                err_intern: 17,
                err_in_status: 18,
                err_io: 35,
                err_keyval: 36,
                err_lastcode: 92,
                err_locktype: 37,
                err_name: 38,
                err_not_same: 40,
                err_no_mem: 39,
                err_no_space: 41,
                err_no_such_file: 42,
                err_op: 10,
                err_other: 16,
                err_pending: 19,
                err_port: 43,
                err_quota: 44,
                err_rank: 6,
                err_read_only: 45,
                err_request: 7,
                err_rma_attach: 69,
                err_rma_conflict: 46,
                err_rma_flavor: 70,
                err_rma_range: 68,
                err_rma_shared: 71,
                err_rma_sync: 47,
                err_root: 8,
                err_service: 48,
                err_size: 49,
                err_spawn: 50,
                err_tag: 4,
                err_topology: 11,
                err_truncate: 15,
                err_type: 3,
                err_unknown: 14,
                err_unsupported_datarep: 51,
                err_unsupported_operation: 52,
                err_win: 53,
                host: 1,
                io: 2,
                wtime_is_global: 3,
                lastusedcode: 5,
                typeclass_integer: 1,
                typeclass_real: 2,
                typeclass_complex: 3,
                combiner_named: 0,
                byte: addr("ompi_mpi_byte"),
                int8_t: addr("ompi_mpi_int8_t"),
                int16_t: addr("ompi_mpi_int16_t"),
                int32_t: addr("ompi_mpi_int32_t"),
                int64_t: addr("ompi_mpi_int64_t"),
                uint8_t: addr("ompi_mpi_uint8_t"),
                uint16_t: addr("ompi_mpi_uint16_t"),
                uint32_t: addr("ompi_mpi_uint32_t"),
                uint64_t: addr("ompi_mpi_uint64_t"),
                float: addr("ompi_mpi_float"),
                double: addr("ompi_mpi_double"),
                c_bool: addr("ompi_mpi_c_bool"),
                op_min: addr("ompi_mpi_op_min"),
                op_max: addr("ompi_mpi_op_max"),
                op_sum: addr("ompi_mpi_op_sum"),
                // C datatypes.
                char: addr("ompi_mpi_char"),
                signed_char: addr("ompi_mpi_signed_char"),
                unsigned_char: addr("ompi_mpi_unsigned_char"),
                short: addr("ompi_mpi_short"),
                unsigned_short: addr("ompi_mpi_unsigned_short"),
                int: addr("ompi_mpi_int"),
                unsigned: addr("ompi_mpi_unsigned"),
                long: addr("ompi_mpi_long"),
                unsigned_long: addr("ompi_mpi_unsigned_long"),
                long_long_int: addr("ompi_mpi_long_long_int"),
                unsigned_long_long: addr("ompi_mpi_unsigned_long_long"),
                long_double: addr("ompi_mpi_long_double"),
                wchar: addr("ompi_mpi_wchar"),
                packed: addr("ompi_mpi_packed"),
                aint: addr("ompi_mpi_aint"),
                count: addr("ompi_mpi_count"),
                offset: addr("ompi_mpi_offset"),
                c_float_complex: addr("ompi_mpi_c_float_complex"),
                c_double_complex: addr("ompi_mpi_c_double_complex"),
                c_long_double_complex: addr("ompi_mpi_c_long_double_complex"),
                cxx_bool: addr("ompi_mpi_cxx_bool"),
                cxx_float_complex: addr("ompi_mpi_cxx_cplex"),
                cxx_double_complex: addr("ompi_mpi_cxx_dblcplex"),
                cxx_long_double_complex: addr("ompi_mpi_cxx_ldblcplex"),
                // MAXLOC/MINLOC pair datatypes.
                float_int: addr("ompi_mpi_float_int"),
                double_int: addr("ompi_mpi_double_int"),
                long_int: addr("ompi_mpi_long_int"),
                two_int: addr("ompi_mpi_2int"),
                short_int: addr("ompi_mpi_short_int"),
                long_double_int: addr("ompi_mpi_longdbl_int"),
                // Fortran datatypes.
                integer: addr("ompi_mpi_integer"),
                integer1: addr("ompi_mpi_integer1"),
                integer2: addr("ompi_mpi_integer2"),
                integer4: addr("ompi_mpi_integer4"),
                integer8: addr("ompi_mpi_integer8"),
                real: addr("ompi_mpi_real"),
                real4: addr("ompi_mpi_real4"),
                real8: addr("ompi_mpi_real8"),
                double_precision: addr("ompi_mpi_dblprec"),
                complex: addr("ompi_mpi_cplex"),
                complex8: addr("ompi_mpi_complex8"),
                complex16: addr("ompi_mpi_complex16"),
                double_complex: addr("ompi_mpi_dblcplex"),
                logical: addr("ompi_mpi_logical"),
                character: addr("ompi_mpi_character"),
                two_integer: addr("ompi_mpi_2integer"),
                two_real: addr("ompi_mpi_2real"),
                two_double_precision: addr("ompi_mpi_2dblprec"),
                real16: addr("ompi_mpi_real16"),
                complex32: addr("ompi_mpi_complex32"),
                // Predefined reduction ops.
                op_prod: addr("ompi_mpi_op_prod"),
                op_land: addr("ompi_mpi_op_land"),
                op_band: addr("ompi_mpi_op_band"),
                op_lor: addr("ompi_mpi_op_lor"),
                op_bor: addr("ompi_mpi_op_bor"),
                op_lxor: addr("ompi_mpi_op_lxor"),
                op_bxor: addr("ompi_mpi_op_bxor"),
                op_minloc: addr("ompi_mpi_op_minloc"),
                op_maxloc: addr("ompi_mpi_op_maxloc"),
                status_offsets: (0, 4, 8),
            },
        }
    }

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

    #[test]
    fn open_mpi_constants_are_addresses_read_once() {
        let mut seen = Vec::new();
        let o = Consts::for_family(Family::OpenMpi, |n| {
            seen.push(n.to_string());
            0x1000 + seen.len()
        });
        assert!(seen.contains(&"ompi_mpi_comm_world".to_string()));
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
