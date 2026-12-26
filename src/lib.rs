#![deny(missing_docs)]
#![warn(missing_copy_implementations)]
#![warn(trivial_casts)]
#![warn(trivial_numeric_casts)]
#![warn(unused_extern_crates)]
#![warn(unused_import_braces)]
#![warn(unused_qualifications)]
#![allow(unknown_lints)]
#![allow(renamed_and_removed_lints)]
#![allow(clippy::needless_doctest_main)]
#![warn(clippy::cast_possible_truncation)]
#![warn(clippy::cast_possible_wrap)]
#![warn(clippy::cast_precision_loss)]
#![warn(clippy::cast_sign_loss)]
#![warn(clippy::enum_glob_use)]
#![warn(clippy::mut_mut)]
#![warn(clippy::mutex_integer)]
#![warn(clippy::non_ascii_literal)]
#![warn(clippy::nonminimal_bool)]
#![warn(clippy::option_unwrap_used)]
#![warn(clippy::result_unwrap_used)]
#![warn(clippy::single_match_else)]
#![warn(clippy::string_add)]
#![warn(clippy::string_add_assign)]
#![warn(clippy::unicode_not_nfc)]
#![warn(clippy::wrong_pub_self_convention)]
//#![allow(clippy::cast_possible_truncation)]
//#![allow(clippy::missing_safety_doc)]

//! Message Passing Interface bindings for Rust
//!
//! The [Message Passing Interface][MPI] (MPI) is a specification for a
//! message-passing style concurrency library. Implementations of MPI are often used to structure
//! parallel computation on High Performance Computing systems. The MPI specification describes
//! bindings for the C programming language (and through it C++) as well as for the Fortran
//! programming language. This library tries to bridge the gap into a more rustic world.
//!
//! [MPI]: http://www.mpi-forum.org
//!
//! # Usage
//!
//! Add the `mpi` crate as a dependency in your `Cargo.toml`:
//!
//! ```toml
//! [dependencies]
//! mpi = "0.8.2"
//! ```
//!
//! Then use it in your program like this:
//!
//! ```no_run
//! use mpi::traits::*;
//!
//! fn main() {
//!     let universe = mpi::initialize().unwrap();
//!     let world = universe.world();
//!     let size = world.size();
//!     let rank = world.rank();
//!
//!     if size != 2 {
//!         panic!("Size of MPI_COMM_WORLD must be 2, but is {}!", size);
//!     }
//!
//!     match rank {
//!         0 => {
//!             let msg = vec![4.0f64, 8.0, 15.0];
//!             world.process_at_rank(rank + 1).send(&msg[..]);
//!         }
//!         1 => {
//!             let (msg, status) = world.any_process().receive_vec::<f64>();
//!             println!(
//!                 "Process {} got message {:?}.\nStatus is: {:?}",
//!                 rank, msg, status
//!             );
//!         }
//!         _ => unreachable!(),
//!     }
//! }
//! ```
//!
//! # Features
//!
//! The bindings follow the MPI 3.1 specification.
//!
//! Currently supported:
//!
//! - **Groups, Contexts, Communicators**:
//!   - Group and (Intra-)Communicator management from section 6 is mostly complete.
//!   - no Inter-Communicators
//!   - no process topologies
//! - **Point to point communication**:
//!   - standard, buffered, synchronous and ready mode send in blocking and non-blocking variants
//!   - receive in blocking and non-blocking variants
//!   - send-receive
//!   - probe
//!   - matched probe/receive
//! - **Collective communication**:
//!   - barrier
//!   - broadcast
//!   - (all) gather
//!   - scatter
//!   - all to all
//!   - varying counts operations
//!   - reductions/scans
//!   - blocking and non-blocking variants
//! - **Datatypes**: Bridging between Rust types and MPI basic types as well as custom MPI datatypes
//!   which can act as views into buffers.
//!
//! Not supported (yet):
//!
//! - One-sided communication (RMA)
//! - MPI parallel I/O
//! - A million small things
//!
//! The sub-modules contain a more detailed description of which features are and are not
//! supported.
//!
//! # Further Reading
//!
//! While every publicly defined item in this crate should have some documentation attached to it,
//! most of the descriptions are quite terse for now and to the uninitiated will only make sense in
//! combination with the [MPI specification][MPIspec].
//!
//! [MPIspec]: https://www.mpi-forum.org/docs/

use std::{mem::MaybeUninit, os::raw::c_int};

#[cfg(all(feature = "mpi-sys-backend", feature = "mpi-native-sys-backend"))]
compile_error!(
    "Features `mpi-sys-backend` and `mpi-native-sys-backend` are mutually exclusive. Enable only one."
);

#[cfg(not(any(feature = "mpi-sys-backend", feature = "mpi-native-sys-backend")))]
compile_error!("Either `mpi-sys-backend` or `mpi-native-sys-backend` feature must be enabled.");

/// The raw C language MPI API
///
/// Documented in the [Message Passing Interface specification][spec]
///
/// [spec]: https://www.mpi-forum.org/docs/
#[allow(missing_docs, dead_code, non_snake_case, non_camel_case_types)]
#[macro_use]
pub mod ffi {
    #[cfg(feature = "mpi-native-sys-backend")]
    pub use mpi_native_sys::*;
    #[cfg(feature = "mpi-sys-backend")]
    pub use mpi_sys::constant_accessors::*;
    #[cfg(feature = "mpi-sys-backend")]
    pub use mpi_sys::*;
}

pub mod attribute;
pub mod collective;
pub mod datatype;
pub mod environment;
pub mod point_to_point;
pub mod raw;
pub mod request;
pub mod topology;

/// Re-exports all traits.
pub mod traits {
    // Re-export derives
    #[cfg(feature = "derive")]
    pub use mpi_derive::Equivalence;

    pub use crate::{
        attribute::traits::*, collective::traits::*, datatype::traits::*,
        point_to_point::traits::*, raw::traits::*, topology::traits::*,
    };
}

/// These crates are used by mpi-derive, and so must be public, but shouldn't be used by dependent
/// crates
#[doc(hidden)]
pub mod internal {
    pub use once_cell;
}

#[doc(inline)]
pub use crate::environment::{
    initialize, initialize_with_threading, is_finalized, is_initialized, time, time_resolution,
    Threading,
};
use crate::ffi::MPI_Aint;

/// Encodes error values returned by MPI functions.
pub type Error = c_int;
/// Encodes number of values in multi-value messages.
pub type Count = c_int;
/// Can be used to tag messages on the sender side and match on the receiver side.
pub type Tag = c_int;
/// An address in memory
pub type Address = MPI_Aint;
/// Reexport the Rank type
pub use crate::topology::Rank;

/// IntArray is used to translate Rust bool values to and from the int-bool types preferred by MPI
/// without incurring allocation in the common case.
type IntArray = smallvec::SmallVec<[c_int; 8]>;

/// Calls `f` with a pointer to an output value and returns the value with `f`'s result.
///
/// The value starts zero-filled, not uninitialized: with `MPI_ERRORS_RETURN` an MPI call that
/// fails may write nothing, and `assume_init` on an unwritten value is undefined behaviour. The
/// result then reads as zero / a null handle. Callers that need to tell failure from success must
/// check the return code themselves.
///
/// # Safety
///
/// `U` must be a C type for which all-zero bytes are a valid value: `c_int` and the other plain
/// integers (`MPI_Aint`, `MPI_Count`), MPI handles (an `int` in MPICH and the native backend, a
/// pointer or a pointer newtype in Open MPI) and `MPI_Status`. Never use it for generic user
/// types (enums, `bool`, references, ...). A marker trait would enforce this, but the handle
/// types are aliases in some backends and newtypes in others, so one impl list cannot cover both.
unsafe fn with_uninitialized<F, U, R>(f: F) -> (R, U)
where
    F: FnOnce(*mut U) -> R,
{
    let mut output = MaybeUninit::zeroed();
    let res = f(output.as_mut_ptr());
    (res, output.assume_init())
}

/// Like [`with_uninitialized`] with two output values; the same contract applies to both.
unsafe fn with_uninitialized2<F, U1, U2, R>(f: F) -> (R, U1, U2)
where
    F: FnOnce(*mut U1, *mut U2) -> R,
{
    let mut output1 = MaybeUninit::zeroed();
    let mut output2 = MaybeUninit::zeroed();
    let res = f(output1.as_mut_ptr(), output2.as_mut_ptr());
    (res, output1.assume_init(), output2.assume_init())
}

/// Panics, naming the MPI function and the error code, when `rc` is not `MPI_SUCCESS`.
///
/// Used where the output is a generic user type that cannot be zero-filled, so an output that
/// MPI did not write must never be read. A panic is the only defined outcome there: the public
/// signatures cannot carry an error.
fn assert_mpi_success(rc: c_int, function: &str) {
    if rc != ffi::RSMPI_SUCCESS_fn() {
        panic!("{function} failed with MPI error code {rc}");
    }
}

/// Errors
///
/// RSMPI is currently configured with MPI_ERRORS_ARE_FATAL, but:
///
/// 1. we intend to remove this restriction at some point
///
/// 2. we need to be able to return parse errors and it seems better to make a
///    stable error type than to propagate raw types like ``std::ffi::NulError` in
///    our public interface.
///
/// # Standard section(s)
///
/// 9.3
#[derive(thiserror::Error, Debug)]
pub enum MpiError {
    /// Failed to spawn some processes
    #[error("Failed to spawn {0} of {1} processes")]
    Spawn(Rank, Rank),
    /// CString::new fails if a Rust string contains interior 0 bytes
    #[error("An interior 0 byte was found in string")]
    StringNul(#[from] std::ffi::NulError),
}
