//! The carried constant accessors. Each exists as `RSMPI_X()` and `RSMPI_X_fn()`, the two
//! spellings rsmpi-rt's `ffi` module uses. Values come from the identified family's table.

use std::os::raw::c_int;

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

constant!(RSMPI_COMM_WORLD, RSMPI_COMM_WORLD_fn, MPI_Comm, comm_world);
constant!(RSMPI_COMM_SELF, RSMPI_COMM_SELF_fn, MPI_Comm, comm_self);
constant!(RSMPI_COMM_NULL, RSMPI_COMM_NULL_fn, MPI_Comm, comm_null);
constant!(
    RSMPI_DATATYPE_NULL,
    RSMPI_DATATYPE_NULL_fn,
    MPI_Datatype,
    datatype_null
);
constant!(RSMPI_INFO_NULL, RSMPI_INFO_NULL_fn, MPI_Info, info_null);
constant!(
    RSMPI_MESSAGE_NULL,
    RSMPI_MESSAGE_NULL_fn,
    MPI_Message,
    message_null
);
constant!(
    RSMPI_MESSAGE_NO_PROC,
    RSMPI_MESSAGE_NO_PROC_fn,
    MPI_Message,
    message_no_proc
);
constant!(
    RSMPI_REQUEST_NULL,
    RSMPI_REQUEST_NULL_fn,
    MPI_Request,
    request_null
);
constant!(RSMPI_GROUP_NULL, RSMPI_GROUP_NULL_fn, MPI_Group, group_null);
constant!(
    RSMPI_GROUP_EMPTY,
    RSMPI_GROUP_EMPTY_fn,
    MPI_Group,
    group_empty
);
constant!(
    RSMPI_ERRORS_ARE_FATAL,
    RSMPI_ERRORS_ARE_FATAL_fn,
    MPI_Errhandler,
    errors_are_fatal
);
constant!(
    RSMPI_ERRORS_RETURN,
    RSMPI_ERRORS_RETURN_fn,
    MPI_Errhandler,
    errors_return
);
constant!(RSMPI_FILE_NULL, RSMPI_FILE_NULL_fn, MPI_File, file_null);

constant!(RSMPI_ANY_SOURCE, RSMPI_ANY_SOURCE_fn, c_int, any_source);
constant!(RSMPI_ANY_TAG, RSMPI_ANY_TAG_fn, c_int, any_tag);
constant!(RSMPI_PROC_NULL, RSMPI_PROC_NULL_fn, c_int, proc_null);
constant!(RSMPI_ROOT, RSMPI_ROOT_fn, c_int, root);
constant!(
    RSMPI_BSEND_OVERHEAD,
    RSMPI_BSEND_OVERHEAD_fn,
    c_int,
    bsend_overhead
);
constant!(RSMPI_UNDEFINED, RSMPI_UNDEFINED_fn, c_int, undefined);
constant!(
    RSMPI_THREAD_SINGLE,
    RSMPI_THREAD_SINGLE_fn,
    c_int,
    thread_single
);
constant!(
    RSMPI_THREAD_FUNNELED,
    RSMPI_THREAD_FUNNELED_fn,
    c_int,
    thread_funneled
);
constant!(
    RSMPI_THREAD_SERIALIZED,
    RSMPI_THREAD_SERIALIZED_fn,
    c_int,
    thread_serialized
);
constant!(
    RSMPI_THREAD_MULTIPLE,
    RSMPI_THREAD_MULTIPLE_fn,
    c_int,
    thread_multiple
);
constant!(RSMPI_TAG_UB, RSMPI_TAG_UB_fn, c_int, tag_ub);
constant!(RSMPI_APPNUM, RSMPI_APPNUM_fn, c_int, appnum);
constant!(
    RSMPI_UNIVERSE_SIZE,
    RSMPI_UNIVERSE_SIZE_fn,
    c_int,
    universe_size
);
constant!(RSMPI_MODE_CREATE, RSMPI_MODE_CREATE_fn, c_int, mode_create);
constant!(RSMPI_MODE_RDONLY, RSMPI_MODE_RDONLY_fn, c_int, mode_rdonly);
constant!(RSMPI_MODE_RDWR, RSMPI_MODE_RDWR_fn, c_int, mode_rdwr);
constant!(RSMPI_MODE_EXCL, RSMPI_MODE_EXCL_fn, c_int, mode_excl);
constant!(
    RSMPI_MODE_DELETE_ON_CLOSE,
    RSMPI_MODE_DELETE_ON_CLOSE_fn,
    c_int,
    mode_delete_on_close
);
constant!(RSMPI_MODE_APPEND, RSMPI_MODE_APPEND_fn, c_int, mode_append);
constant!(RSMPI_SEEK_SET, RSMPI_SEEK_SET_fn, c_int, seek_set);
constant!(RSMPI_SEEK_CUR, RSMPI_SEEK_CUR_fn, c_int, seek_cur);
constant!(RSMPI_SEEK_END, RSMPI_SEEK_END_fn, c_int, seek_end);
constant!(RSMPI_IDENT, RSMPI_IDENT_fn, c_int, ident);
constant!(RSMPI_CONGRUENT, RSMPI_CONGRUENT_fn, c_int, congruent);
constant!(RSMPI_SIMILAR, RSMPI_SIMILAR_fn, c_int, similar);
constant!(RSMPI_UNEQUAL, RSMPI_UNEQUAL_fn, c_int, unequal);
constant!(RSMPI_CART, RSMPI_CART_fn, c_int, cart);
constant!(RSMPI_GRAPH, RSMPI_GRAPH_fn, c_int, graph);
constant!(RSMPI_DIST_GRAPH, RSMPI_DIST_GRAPH_fn, c_int, dist_graph);
constant!(
    RSMPI_COMM_TYPE_SHARED,
    RSMPI_COMM_TYPE_SHARED_fn,
    c_int,
    comm_type_shared
);
constant!(
    RSMPI_MAX_PROCESSOR_NAME,
    RSMPI_MAX_PROCESSOR_NAME_fn,
    c_int,
    max_processor_name
);
constant!(
    RSMPI_MAX_LIBRARY_VERSION_STRING,
    RSMPI_MAX_LIBRARY_VERSION_STRING_fn,
    c_int,
    max_library_version_string
);

// Error classes.
constant!(RSMPI_ERR_ACCESS, RSMPI_ERR_ACCESS_fn, c_int, err_access);
constant!(RSMPI_ERR_AMODE, RSMPI_ERR_AMODE_fn, c_int, err_amode);
constant!(RSMPI_ERR_ARG, RSMPI_ERR_ARG_fn, c_int, err_arg);
constant!(RSMPI_ERR_ASSERT, RSMPI_ERR_ASSERT_fn, c_int, err_assert);
constant!(
    RSMPI_ERR_BAD_FILE,
    RSMPI_ERR_BAD_FILE_fn,
    c_int,
    err_bad_file
);
constant!(RSMPI_ERR_BASE, RSMPI_ERR_BASE_fn, c_int, err_base);
constant!(RSMPI_ERR_BUFFER, RSMPI_ERR_BUFFER_fn, c_int, err_buffer);
constant!(RSMPI_ERR_COMM, RSMPI_ERR_COMM_fn, c_int, err_comm);
constant!(
    RSMPI_ERR_CONVERSION,
    RSMPI_ERR_CONVERSION_fn,
    c_int,
    err_conversion
);
constant!(RSMPI_ERR_COUNT, RSMPI_ERR_COUNT_fn, c_int, err_count);
constant!(RSMPI_ERR_DIMS, RSMPI_ERR_DIMS_fn, c_int, err_dims);
constant!(RSMPI_ERR_DISP, RSMPI_ERR_DISP_fn, c_int, err_disp);
constant!(
    RSMPI_ERR_DUP_DATAREP,
    RSMPI_ERR_DUP_DATAREP_fn,
    c_int,
    err_dup_datarep
);
constant!(RSMPI_ERR_FILE, RSMPI_ERR_FILE_fn, c_int, err_file);
constant!(
    RSMPI_ERR_FILE_EXISTS,
    RSMPI_ERR_FILE_EXISTS_fn,
    c_int,
    err_file_exists
);
constant!(
    RSMPI_ERR_FILE_IN_USE,
    RSMPI_ERR_FILE_IN_USE_fn,
    c_int,
    err_file_in_use
);
constant!(RSMPI_ERR_GROUP, RSMPI_ERR_GROUP_fn, c_int, err_group);
constant!(RSMPI_ERR_INFO, RSMPI_ERR_INFO_fn, c_int, err_info);
constant!(
    RSMPI_ERR_INFO_KEY,
    RSMPI_ERR_INFO_KEY_fn,
    c_int,
    err_info_key
);
constant!(
    RSMPI_ERR_INFO_NOKEY,
    RSMPI_ERR_INFO_NOKEY_fn,
    c_int,
    err_info_nokey
);
constant!(
    RSMPI_ERR_INFO_VALUE,
    RSMPI_ERR_INFO_VALUE_fn,
    c_int,
    err_info_value
);
constant!(RSMPI_ERR_INTERN, RSMPI_ERR_INTERN_fn, c_int, err_intern);
constant!(
    RSMPI_ERR_IN_STATUS,
    RSMPI_ERR_IN_STATUS_fn,
    c_int,
    err_in_status
);
constant!(RSMPI_ERR_IO, RSMPI_ERR_IO_fn, c_int, err_io);
constant!(RSMPI_ERR_KEYVAL, RSMPI_ERR_KEYVAL_fn, c_int, err_keyval);
constant!(
    RSMPI_ERR_LASTCODE,
    RSMPI_ERR_LASTCODE_fn,
    c_int,
    err_lastcode
);
constant!(
    RSMPI_ERR_LOCKTYPE,
    RSMPI_ERR_LOCKTYPE_fn,
    c_int,
    err_locktype
);
constant!(RSMPI_ERR_NAME, RSMPI_ERR_NAME_fn, c_int, err_name);
constant!(
    RSMPI_ERR_NOT_SAME,
    RSMPI_ERR_NOT_SAME_fn,
    c_int,
    err_not_same
);
constant!(RSMPI_ERR_NO_MEM, RSMPI_ERR_NO_MEM_fn, c_int, err_no_mem);
constant!(
    RSMPI_ERR_NO_SPACE,
    RSMPI_ERR_NO_SPACE_fn,
    c_int,
    err_no_space
);
constant!(
    RSMPI_ERR_NO_SUCH_FILE,
    RSMPI_ERR_NO_SUCH_FILE_fn,
    c_int,
    err_no_such_file
);
constant!(RSMPI_ERR_OP, RSMPI_ERR_OP_fn, c_int, err_op);
constant!(RSMPI_ERR_OTHER, RSMPI_ERR_OTHER_fn, c_int, err_other);
constant!(RSMPI_ERR_PENDING, RSMPI_ERR_PENDING_fn, c_int, err_pending);
constant!(RSMPI_ERR_PORT, RSMPI_ERR_PORT_fn, c_int, err_port);
constant!(RSMPI_ERR_QUOTA, RSMPI_ERR_QUOTA_fn, c_int, err_quota);
constant!(RSMPI_ERR_RANK, RSMPI_ERR_RANK_fn, c_int, err_rank);
constant!(
    RSMPI_ERR_READ_ONLY,
    RSMPI_ERR_READ_ONLY_fn,
    c_int,
    err_read_only
);
constant!(RSMPI_ERR_REQUEST, RSMPI_ERR_REQUEST_fn, c_int, err_request);
constant!(
    RSMPI_ERR_RMA_ATTACH,
    RSMPI_ERR_RMA_ATTACH_fn,
    c_int,
    err_rma_attach
);
constant!(
    RSMPI_ERR_RMA_CONFLICT,
    RSMPI_ERR_RMA_CONFLICT_fn,
    c_int,
    err_rma_conflict
);
constant!(
    RSMPI_ERR_RMA_FLAVOR,
    RSMPI_ERR_RMA_FLAVOR_fn,
    c_int,
    err_rma_flavor
);
constant!(
    RSMPI_ERR_RMA_RANGE,
    RSMPI_ERR_RMA_RANGE_fn,
    c_int,
    err_rma_range
);
constant!(
    RSMPI_ERR_RMA_SHARED,
    RSMPI_ERR_RMA_SHARED_fn,
    c_int,
    err_rma_shared
);
constant!(
    RSMPI_ERR_RMA_SYNC,
    RSMPI_ERR_RMA_SYNC_fn,
    c_int,
    err_rma_sync
);
constant!(RSMPI_ERR_ROOT, RSMPI_ERR_ROOT_fn, c_int, err_root);
constant!(RSMPI_ERR_SERVICE, RSMPI_ERR_SERVICE_fn, c_int, err_service);
constant!(RSMPI_ERR_SIZE, RSMPI_ERR_SIZE_fn, c_int, err_size);
constant!(RSMPI_ERR_SPAWN, RSMPI_ERR_SPAWN_fn, c_int, err_spawn);
constant!(RSMPI_ERR_TAG, RSMPI_ERR_TAG_fn, c_int, err_tag);
constant!(
    RSMPI_ERR_TOPOLOGY,
    RSMPI_ERR_TOPOLOGY_fn,
    c_int,
    err_topology
);
constant!(
    RSMPI_ERR_TRUNCATE,
    RSMPI_ERR_TRUNCATE_fn,
    c_int,
    err_truncate
);
constant!(RSMPI_ERR_TYPE, RSMPI_ERR_TYPE_fn, c_int, err_type);
constant!(RSMPI_ERR_UNKNOWN, RSMPI_ERR_UNKNOWN_fn, c_int, err_unknown);
constant!(
    RSMPI_ERR_UNSUPPORTED_DATAREP,
    RSMPI_ERR_UNSUPPORTED_DATAREP_fn,
    c_int,
    err_unsupported_datarep
);
constant!(
    RSMPI_ERR_UNSUPPORTED_OPERATION,
    RSMPI_ERR_UNSUPPORTED_OPERATION_fn,
    c_int,
    err_unsupported_operation
);
constant!(RSMPI_ERR_WIN, RSMPI_ERR_WIN_fn, c_int, err_win);

// Predefined attribute keys (`MPI_TAG_UB`, `MPI_APPNUM` and `MPI_UNIVERSE_SIZE` are above).
constant!(RSMPI_HOST, RSMPI_HOST_fn, c_int, host);
constant!(RSMPI_IO, RSMPI_IO_fn, c_int, io);
constant!(
    RSMPI_WTIME_IS_GLOBAL,
    RSMPI_WTIME_IS_GLOBAL_fn,
    c_int,
    wtime_is_global
);
constant!(
    RSMPI_LASTUSEDCODE,
    RSMPI_LASTUSEDCODE_fn,
    c_int,
    lastusedcode
);

// Type classes of `MPI_Type_match_size` and the combiner of a predefined datatype.
constant!(
    RSMPI_TYPECLASS_INTEGER,
    RSMPI_TYPECLASS_INTEGER_fn,
    c_int,
    typeclass_integer
);
constant!(
    RSMPI_TYPECLASS_REAL,
    RSMPI_TYPECLASS_REAL_fn,
    c_int,
    typeclass_real
);
constant!(
    RSMPI_TYPECLASS_COMPLEX,
    RSMPI_TYPECLASS_COMPLEX_fn,
    c_int,
    typeclass_complex
);
constant!(
    RSMPI_COMBINER_NAMED,
    RSMPI_COMBINER_NAMED_fn,
    c_int,
    combiner_named
);

constant!(RSMPI_BYTE, RSMPI_BYTE_fn, MPI_Datatype, byte);
constant!(RSMPI_INT8_T, RSMPI_INT8_T_fn, MPI_Datatype, int8_t);
constant!(RSMPI_INT16_T, RSMPI_INT16_T_fn, MPI_Datatype, int16_t);
constant!(RSMPI_INT32_T, RSMPI_INT32_T_fn, MPI_Datatype, int32_t);
constant!(RSMPI_INT64_T, RSMPI_INT64_T_fn, MPI_Datatype, int64_t);
constant!(RSMPI_UINT8_T, RSMPI_UINT8_T_fn, MPI_Datatype, uint8_t);
constant!(RSMPI_UINT16_T, RSMPI_UINT16_T_fn, MPI_Datatype, uint16_t);
constant!(RSMPI_UINT32_T, RSMPI_UINT32_T_fn, MPI_Datatype, uint32_t);
constant!(RSMPI_UINT64_T, RSMPI_UINT64_T_fn, MPI_Datatype, uint64_t);
constant!(RSMPI_FLOAT, RSMPI_FLOAT_fn, MPI_Datatype, float);
constant!(RSMPI_DOUBLE, RSMPI_DOUBLE_fn, MPI_Datatype, double);
constant!(RSMPI_C_BOOL, RSMPI_C_BOOL_fn, MPI_Datatype, c_bool);

constant!(RSMPI_MIN, RSMPI_MIN_fn, MPI_Op, op_min);
constant!(RSMPI_MAX, RSMPI_MAX_fn, MPI_Op, op_max);
constant!(RSMPI_SUM, RSMPI_SUM_fn, MPI_Op, op_sum);

// C datatypes.
constant!(RSMPI_CHAR, RSMPI_CHAR_fn, MPI_Datatype, char);
constant!(
    RSMPI_SIGNED_CHAR,
    RSMPI_SIGNED_CHAR_fn,
    MPI_Datatype,
    signed_char
);
constant!(
    RSMPI_UNSIGNED_CHAR,
    RSMPI_UNSIGNED_CHAR_fn,
    MPI_Datatype,
    unsigned_char
);
constant!(RSMPI_SHORT, RSMPI_SHORT_fn, MPI_Datatype, short);
constant!(
    RSMPI_UNSIGNED_SHORT,
    RSMPI_UNSIGNED_SHORT_fn,
    MPI_Datatype,
    unsigned_short
);
constant!(RSMPI_INT, RSMPI_INT_fn, MPI_Datatype, int);
constant!(RSMPI_UNSIGNED, RSMPI_UNSIGNED_fn, MPI_Datatype, unsigned);
constant!(RSMPI_LONG, RSMPI_LONG_fn, MPI_Datatype, long);
constant!(
    RSMPI_UNSIGNED_LONG,
    RSMPI_UNSIGNED_LONG_fn,
    MPI_Datatype,
    unsigned_long
);
constant!(
    RSMPI_LONG_LONG,
    RSMPI_LONG_LONG_fn,
    MPI_Datatype,
    long_long_int
);
constant!(
    RSMPI_LONG_LONG_INT,
    RSMPI_LONG_LONG_INT_fn,
    MPI_Datatype,
    long_long_int
);
constant!(
    RSMPI_UNSIGNED_LONG_LONG,
    RSMPI_UNSIGNED_LONG_LONG_fn,
    MPI_Datatype,
    unsigned_long_long
);
constant!(
    RSMPI_LONG_DOUBLE,
    RSMPI_LONG_DOUBLE_fn,
    MPI_Datatype,
    long_double
);
constant!(RSMPI_WCHAR, RSMPI_WCHAR_fn, MPI_Datatype, wchar);
constant!(RSMPI_PACKED, RSMPI_PACKED_fn, MPI_Datatype, packed);
constant!(RSMPI_AINT, RSMPI_AINT_fn, MPI_Datatype, aint);
constant!(RSMPI_COUNT, RSMPI_COUNT_fn, MPI_Datatype, count);
constant!(RSMPI_OFFSET, RSMPI_OFFSET_fn, MPI_Datatype, offset);
constant!(
    RSMPI_C_COMPLEX,
    RSMPI_C_COMPLEX_fn,
    MPI_Datatype,
    c_float_complex
);
constant!(
    RSMPI_C_FLOAT_COMPLEX,
    RSMPI_C_FLOAT_COMPLEX_fn,
    MPI_Datatype,
    c_float_complex
);
constant!(
    RSMPI_C_DOUBLE_COMPLEX,
    RSMPI_C_DOUBLE_COMPLEX_fn,
    MPI_Datatype,
    c_double_complex
);
constant!(
    RSMPI_C_LONG_DOUBLE_COMPLEX,
    RSMPI_C_LONG_DOUBLE_COMPLEX_fn,
    MPI_Datatype,
    c_long_double_complex
);
constant!(RSMPI_CXX_BOOL, RSMPI_CXX_BOOL_fn, MPI_Datatype, cxx_bool);
constant!(
    RSMPI_CXX_FLOAT_COMPLEX,
    RSMPI_CXX_FLOAT_COMPLEX_fn,
    MPI_Datatype,
    cxx_float_complex
);
constant!(
    RSMPI_CXX_DOUBLE_COMPLEX,
    RSMPI_CXX_DOUBLE_COMPLEX_fn,
    MPI_Datatype,
    cxx_double_complex
);
constant!(
    RSMPI_CXX_LONG_DOUBLE_COMPLEX,
    RSMPI_CXX_LONG_DOUBLE_COMPLEX_fn,
    MPI_Datatype,
    cxx_long_double_complex
);

// MAXLOC/MINLOC pair datatypes.
constant!(RSMPI_FLOAT_INT, RSMPI_FLOAT_INT_fn, MPI_Datatype, float_int);
constant!(
    RSMPI_DOUBLE_INT,
    RSMPI_DOUBLE_INT_fn,
    MPI_Datatype,
    double_int
);
constant!(RSMPI_LONG_INT, RSMPI_LONG_INT_fn, MPI_Datatype, long_int);
constant!(RSMPI_2INT, RSMPI_2INT_fn, MPI_Datatype, two_int);
constant!(RSMPI_SHORT_INT, RSMPI_SHORT_INT_fn, MPI_Datatype, short_int);
constant!(
    RSMPI_LONG_DOUBLE_INT,
    RSMPI_LONG_DOUBLE_INT_fn,
    MPI_Datatype,
    long_double_int
);

// Fortran datatypes.
constant!(RSMPI_INTEGER, RSMPI_INTEGER_fn, MPI_Datatype, integer);
constant!(RSMPI_INTEGER1, RSMPI_INTEGER1_fn, MPI_Datatype, integer1);
constant!(RSMPI_INTEGER2, RSMPI_INTEGER2_fn, MPI_Datatype, integer2);
constant!(RSMPI_INTEGER4, RSMPI_INTEGER4_fn, MPI_Datatype, integer4);
constant!(RSMPI_INTEGER8, RSMPI_INTEGER8_fn, MPI_Datatype, integer8);
constant!(RSMPI_REAL, RSMPI_REAL_fn, MPI_Datatype, real);
constant!(RSMPI_REAL4, RSMPI_REAL4_fn, MPI_Datatype, real4);
constant!(RSMPI_REAL8, RSMPI_REAL8_fn, MPI_Datatype, real8);
constant!(
    RSMPI_DOUBLE_PRECISION,
    RSMPI_DOUBLE_PRECISION_fn,
    MPI_Datatype,
    double_precision
);
constant!(RSMPI_COMPLEX, RSMPI_COMPLEX_fn, MPI_Datatype, complex);
constant!(RSMPI_COMPLEX8, RSMPI_COMPLEX8_fn, MPI_Datatype, complex8);
constant!(RSMPI_COMPLEX16, RSMPI_COMPLEX16_fn, MPI_Datatype, complex16);
constant!(
    RSMPI_DOUBLE_COMPLEX,
    RSMPI_DOUBLE_COMPLEX_fn,
    MPI_Datatype,
    double_complex
);
constant!(RSMPI_LOGICAL, RSMPI_LOGICAL_fn, MPI_Datatype, logical);
constant!(RSMPI_CHARACTER, RSMPI_CHARACTER_fn, MPI_Datatype, character);
constant!(RSMPI_2INTEGER, RSMPI_2INTEGER_fn, MPI_Datatype, two_integer);
constant!(RSMPI_2REAL, RSMPI_2REAL_fn, MPI_Datatype, two_real);
constant!(
    RSMPI_2DOUBLE_PRECISION,
    RSMPI_2DOUBLE_PRECISION_fn,
    MPI_Datatype,
    two_double_precision
);
constant!(RSMPI_REAL16, RSMPI_REAL16_fn, MPI_Datatype, real16);
constant!(RSMPI_COMPLEX32, RSMPI_COMPLEX32_fn, MPI_Datatype, complex32);

// Predefined reduction ops.
constant!(RSMPI_PROD, RSMPI_PROD_fn, MPI_Op, op_prod);
constant!(RSMPI_LAND, RSMPI_LAND_fn, MPI_Op, op_land);
constant!(RSMPI_BAND, RSMPI_BAND_fn, MPI_Op, op_band);
constant!(RSMPI_LOR, RSMPI_LOR_fn, MPI_Op, op_lor);
constant!(RSMPI_BOR, RSMPI_BOR_fn, MPI_Op, op_bor);
constant!(RSMPI_LXOR, RSMPI_LXOR_fn, MPI_Op, op_lxor);
constant!(RSMPI_BXOR, RSMPI_BXOR_fn, MPI_Op, op_bxor);
constant!(RSMPI_MINLOC, RSMPI_MINLOC_fn, MPI_Op, op_minloc);
constant!(RSMPI_MAXLOC, RSMPI_MAXLOC_fn, MPI_Op, op_maxloc);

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
