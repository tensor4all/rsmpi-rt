//! Low-level MPI bindings through the **host's native handles**, resolved at run time.
//!
//! This is the backend behind rsmpi-rt's `mpi-native-sys-backend` feature. It replaces the
//! MPItrampoline/MPIwrapper path: there is no wrapper library and no `MPI_RT_LIB`. The MPI
//! library already loaded in the process (or, for a standalone Rust program, one found by
//! soname or `MPI_NATIVE_LIB`) is identified by [`detect`], and every call goes to that very
//! library object with that family's handles and constants.
//!
//! Families: the MPICH ABI, the Open MPI ABI, and the MPI 5.0 standard ABI.
//!
//! Above this crate every handle is a `usize`; [`functions`] converts to the family's real
//! `int` or pointer. The carried function set is real; every other name rsmpi-rt's `ffi`
//! module references is a panic stub ([`stubs`]) that a C boundary must catch.

#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub mod callback_types;
pub mod capability;
pub mod constants;
pub mod consts;
pub mod detect;
pub mod functions;
mod held;
pub mod loader;
mod stubs;
pub mod types;

use std::sync::atomic::{AtomicUsize, Ordering};

pub use callback_types::*;
pub use constants::*;
pub use functions::*;
pub use stubs::*;
pub use types::*;

/// The panic payload of an unsupported call: the named MPI function cannot be used, and
/// [`reason`](UnsupportedMpiCall::reason) says why.
///
/// ```
/// use mpi_native_sys::{UnsupportedMpiCall, UnsupportedReason};
///
/// let stub = UnsupportedMpiCall::new("Alltoall", UnsupportedReason::Stub);
/// assert_eq!(
///     stub.to_string(),
///     "MPI_Alltoall is outside tenferro's native MPI surface"
/// );
/// let refused = UnsupportedMpiCall::new("Abort", UnsupportedReason::Refused);
/// assert_eq!(
///     refused.to_string(),
///     "MPI_Abort is refused while a host owns MPI"
/// );
/// let missing = UnsupportedMpiCall::new("Cart_rank", UnsupportedReason::NotExported);
/// assert_eq!(
///     missing.to_string(),
///     "MPI_Cart_rank is not exported by the loaded MPI library"
/// );
/// let unloaded = UnsupportedMpiCall::new("Comm_rank", UnsupportedReason::NotLoaded);
/// assert_eq!(
///     unloaded.to_string(),
///     "MPI_Comm_rank cannot run: no MPI library is loaded"
/// );
/// let pending = UnsupportedMpiCall::new("Request_free", UnsupportedReason::PendingCollective);
/// assert_eq!(
///     pending.to_string(),
///     "MPI_Request_free is refused on a pending MPI_Ialltoallw or MPI_Ineighbor_alltoallw request: \
///      MPI-4.1 section 6.12 makes it erroneous, and the backend keeps the request's datatype arrays \
///      until a completion call reports it complete; the request is unchanged and must still be \
///      completed with MPI_Wait, MPI_Test or their array forms"
/// );
/// ```
///
/// `#[non_exhaustive]`, so other crates build one with [`UnsupportedMpiCall::new`] and fields
/// can be added without a breaking change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct UnsupportedMpiCall {
    /// The function's name without the `MPI_` prefix where it has one.
    pub name: &'static str,
    /// Why the call is unsupported.
    pub reason: UnsupportedReason,
}

/// Why an [`UnsupportedMpiCall`] was raised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedReason {
    /// A generated stub: the name is outside the carried surface.
    Stub,
    /// Refused on purpose while a host owns MPI (today only `MPI_Abort`).
    Refused,
    /// A carried name that the loaded library does not export. Raised at the call, by the
    /// symbol lookup.
    NotExported,
    /// No MPI family is loaded and loading one failed: the call needed the library and the
    /// first lookup (`MPI_NATIVE_LIB` or the soname search) found none it could use. The
    /// `LoadError` text goes to stderr once; [`loader::standalone`] returns it as its `Err`.
    NotLoaded,
    /// `MPI_Request_free` on a pending `MPI_Ialltoallw` or `MPI_Ineighbor_alltoallw` request whose
    /// narrowed datatype arrays the backend still holds (MPICH ABI only). The library is not
    /// called and the request is unchanged: complete it with `MPI_Wait`, `MPI_Test` or their array
    /// forms.
    PendingCollective,
}

impl UnsupportedMpiCall {
    /// A payload for `name` (without the `MPI_` prefix) with the given reason.
    pub const fn new(name: &'static str, reason: UnsupportedReason) -> Self {
        Self { name, reason }
    }
}

impl std::fmt::Display for UnsupportedMpiCall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.reason {
            UnsupportedReason::Stub => write!(
                f,
                "MPI_{} is outside tenferro's native MPI surface",
                self.name
            ),
            UnsupportedReason::Refused => {
                write!(f, "MPI_{} is refused while a host owns MPI", self.name)
            }
            UnsupportedReason::NotExported => write!(
                f,
                "MPI_{} is not exported by the loaded MPI library",
                self.name
            ),
            UnsupportedReason::NotLoaded => {
                write!(f, "MPI_{} cannot run: no MPI library is loaded", self.name)
            }
            UnsupportedReason::PendingCollective => write!(
                f,
                "MPI_{} is refused on a pending MPI_Ialltoallw or MPI_Ineighbor_alltoallw request: MPI-4.1 section 6.12 makes it erroneous, and the backend keeps the request's datatype arrays until a completion call reports it complete; the request is unchanged and must still be completed with MPI_Wait, MPI_Test or their array forms",
                self.name
            ),
        }
    }
}

static STUB_HITS: AtomicUsize = AtomicUsize::new(0);

/// How many unsupported calls have been raised in this process, of every
/// [`UnsupportedReason`]. The scenarios assert this stays zero, so a tenferro path that
/// reaches a stub fails CI instead of a user's session.
pub fn stub_hits() -> usize {
    STUB_HITS.load(Ordering::SeqCst)
}

/// How many MPICH-ABI `MPI_Ialltoallw`/`MPI_Ineighbor_alltoallw` requests still hold the
/// backend's narrowed datatype arrays: posted, not yet reported complete by a completion call.
/// Always 0 on the Open MPI ABI and the standard ABI. The scenarios check that it returns to 0;
/// a non-zero value at the end of a program means a request was completed outside this backend
/// (for example by the host's own `MPI_Wait`), or never completed.
pub fn held_datatype_arrays() -> usize {
    held::HELD.len()
}

/// The one place that counts and panics with a typed payload.
fn raise(name: &'static str, reason: UnsupportedReason) -> ! {
    STUB_HITS.fetch_add(1, Ordering::SeqCst);
    let short = name
        .strip_prefix("MPI_")
        .or_else(|| name.strip_prefix("RSMPI_"))
        .unwrap_or(name);
    std::panic::panic_any(UnsupportedMpiCall::new(short, reason))
}

/// Enter a stub.
pub(crate) fn stub(name: &'static str) -> ! {
    raise(name, UnsupportedReason::Stub)
}

/// Raise the refusal of `name`.
pub(crate) fn refuse(name: &'static str) -> ! {
    raise(name, UnsupportedReason::Refused)
}

/// Raise the miss of the carried name `name`: the loaded library does not export it.
pub(crate) fn not_exported(name: &'static str) -> ! {
    raise(name, UnsupportedReason::NotExported)
}

/// Raise the failed load for the carried call `name`: no MPI library is loaded.
pub(crate) fn not_loaded(name: &'static str) -> ! {
    raise(name, UnsupportedReason::NotLoaded)
}

/// Raise the refusal of `MPI_Request_free` on a pending collective request that holds datatype
/// arrays.
pub(crate) fn refuse_pending_collective(name: &'static str) -> ! {
    raise(name, UnsupportedReason::PendingCollective)
}

/// The calls refused while a host owns MPI.
const REFUSED_WHILE_HOST_OWNS: &[&str] = &["MPI_Abort"];

/// Whether `name` is refused on `lib`. It works on the library it is given and never loads
/// one, so a query cannot switch the refusal off by loading a library itself.
pub(crate) fn refused(lib: &loader::Loaded, name: &str) -> bool {
    lib.host_owned() && REFUSED_WHILE_HOST_OWNS.contains(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One stub call: the expected `UnsupportedMpiCall::name`, and a call with literal `0`
    /// handles and null pointers (never a handle that would load a library).
    macro_rules! stub_cases {
        ($($name:literal => $call:expr),* $(,)?) => {
            [$(($name, {
                fn call() {
                    #[allow(unused_unsafe)]
                    unsafe {
                        let _ = $call;
                    }
                }
                call as fn()
            })),*]
        };
    }

    /// The carried-set boundary: each nearest non-carried neighbour of a carried function is
    /// still a stub. `stub_hits` is a process-global counter and cargo runs tests on parallel
    /// threads, so the count is checked as "at least one more": exact only while this is the
    /// sole test that enters a stub, and still correct once another one does.
    #[test]
    fn stubs_panic_with_a_typed_payload_and_are_counted() {
        let cases = stub_cases! {
            // Neighbours of `MPI_Allreduce`.
            // The ops of one-sided accumulate stay stubs (windows are not carried).
            "REPLACE_fn" => RSMPI_REPLACE_fn(),
            "NO_OP_fn" => RSMPI_NO_OP_fn(),
            // Neighbours of `MPI_Wait` and `MPI_Test`: the Fortran request conversions stay stubs.
            "Request_c2f" => MPI_Request_c2f(0),
            // No case for `MPI_Alltoallv` or the `w` forms (blocking and nonblocking): all are
            // carried, so none has a stub neighbour left to check here.
        };
        for (name, call) in cases {
            let before = stub_hits();
            let err = std::panic::catch_unwind(call).unwrap_err();
            let hit = err.downcast::<UnsupportedMpiCall>().expect("typed payload");
            assert_eq!(hit.name, name);
            assert_eq!(hit.reason, UnsupportedReason::Stub, "MPI_{name}");
            assert!(stub_hits() > before, "MPI_{name} was not counted");
        }
    }
}
