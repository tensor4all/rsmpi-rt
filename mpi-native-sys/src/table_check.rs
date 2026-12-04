//! Load-time check of the MPICH predefined-datatype table (rsmpi-rt#17).
//!
//! The MPICH values in [`crate::consts`] are those of one `configure` (LP64 Linux, default-kind
//! `gfortran`). On an MPICH built without Fortran, with `-fdefault-integer-8`, or with another
//! `long double` or `wchar_t`, an accessor can return a handle the library does not have.
//! [`check_datatype_table`] asks the library, once MPI is initialized, for `MPI_Type_size` of
//! every carried datatype and reports the first one that is invalid or has another size than
//! the table expects. rsmpi-rt calls it right after `MPI_Init_thread`.
//!
//! Only the MPICH family is checked: the other two families name their datatypes by symbol
//! or by the standard ABI's fixed values, which do not depend on how the library was built.
//! Only sizes are compared, not `MPI_Type_get_name`: two names are shared by C aliases and
//! the size already separates every kind that a build can change.

use std::{fmt, os::raw::c_int};

use crate::{consts::Consts, detect::Family, loader::loaded, types::MPI_Datatype};

/// A predefined datatype the library does not describe the way the table expects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatatypeTableError {
    /// The library, as `MPI_Get_library_version` reports it.
    pub library: String,
    /// The table entry (field name of [`Consts`], for example `integer8`).
    pub datatype: &'static str,
    /// The handle the table holds.
    pub handle: usize,
    /// What the library said.
    pub found: Found,
    /// The size the table expects.
    pub expected: Option<usize>,
}

/// The library's answer to `MPI_Type_size` for one handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// The call failed with this error code (the handle is not a datatype of this build).
    Error(c_int),
    /// The call succeeded with this size.
    Size(usize),
}

impl fmt::Display for DatatypeTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the MPICH predefined-datatype table does not match this MPI library: `{}` \
             (handle {:#x}) ",
            self.datatype, self.handle
        )?;
        match self.found {
            Found::Error(rc) => write!(f, "is not a datatype here (MPI_Type_size returned {rc})")?,
            Found::Size(n) => write!(f, "has size {n}")?,
        }
        if let Some(n) = self.expected {
            write!(f, ", expected {n}")?;
        }
        write!(
            f,
            ". The table assumes an LP64 Linux build with default-kind Fortran; \
             library: {}",
            self.library
        )
    }
}

impl std::error::Error for DatatypeTableError {}

/// Compare `consts`' datatype table with `size_of`, which answers `MPI_Type_size` (`Err` is
/// the error code). Returns the first mismatch.
pub fn check_table(
    consts: &Consts,
    library: &str,
    mut size_of: impl FnMut(usize) -> Result<usize, c_int>,
) -> Result<(), DatatypeTableError> {
    for (datatype, handle, expected) in consts.datatype_sizes() {
        let found = match size_of(handle) {
            Err(rc) => Found::Error(rc),
            Ok(n) => Found::Size(n),
        };
        let ok = match (found, expected) {
            (Found::Error(_), _) => false,
            (Found::Size(n), Some(e)) => n == e,
            (Found::Size(n), None) => n > 0,
        };
        if !ok {
            return Err(DatatypeTableError {
                library: library.to_string(),
                datatype,
                handle,
                found,
                expected,
            });
        }
    }
    Ok(())
}

/// Check the loaded library's datatype table. Call after `MPI_Init`/`MPI_Init_thread`.
///
/// `Ok` without a call for the Open MPI and standard ABI families. For MPICH the library is
/// asked for each datatype with `MPI_ERRORS_RETURN` set on `MPI_COMM_WORLD` for the duration
/// (the default handler would abort on a handle the build does not have); the previous
/// handler is put back.
pub fn check_datatype_table() -> Result<(), DatatypeTableError> {
    let lib = loaded();
    if lib.family != Family::Mpich {
        return Ok(());
    }
    // SAFETY: plain calls on MPI_COMM_WORLD of an initialized library.
    unsafe {
        let world = lib.consts.comm_world;
        let mut previous: usize = 0;
        let have_previous = crate::MPI_Comm_get_errhandler(world, &mut previous) == 0;
        crate::MPI_Comm_set_errhandler(world, lib.consts.errors_return);
        let result = check_table(&lib.consts, &lib.version, |h| {
            let mut size: c_int = -1;
            match crate::MPI_Type_size(h as MPI_Datatype, &mut size) {
                0 => Ok(size.max(0) as usize),
                rc => Err(rc),
            }
        });
        if have_previous {
            crate::MPI_Comm_set_errhandler(world, previous);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mpich() -> Consts {
        Consts::for_family(Family::Mpich, |_| unreachable!())
    }

    /// A library that agrees with the table: every size as expected (16 for `long double`).
    fn honest(c: &Consts) -> impl FnMut(usize) -> Result<usize, c_int> {
        let sizes: Vec<_> = c.datatype_sizes();
        move |h| {
            let (_, _, e) = sizes.iter().find(|(_, x, _)| *x == h).unwrap();
            Ok(e.unwrap_or(16))
        }
    }

    #[test]
    fn a_matching_library_passes() {
        let c = mpich();
        assert_eq!(check_table(&c, "x", honest(&c)), Ok(()));
    }

    #[test]
    fn an_integer8_default_build_is_a_typed_error() {
        // `-fdefault-integer-8`: MPI_INTEGER has 8 bytes.
        let c = mpich();
        let mut ok = honest(&c);
        let err = check_table(
            &c,
            "MPICH test",
            |h| {
                if h == c.integer {
                    Ok(8)
                } else {
                    ok(h)
                }
            },
        )
        .unwrap_err();
        assert_eq!(err.datatype, "integer");
        assert_eq!(err.found, Found::Size(8));
        assert_eq!(err.expected, Some(4));
        assert!(err.to_string().contains("MPICH test"));
    }

    #[test]
    fn a_build_without_fortran_is_a_typed_error() {
        let c = mpich();
        let mut ok = honest(&c);
        let err =
            check_table(&c, "x", |h| if h == c.real16 { Err(13) } else { ok(h) }).unwrap_err();
        assert_eq!(err.datatype, "real16");
        assert_eq!(err.found, Found::Error(13));
    }

    #[test]
    fn a_long_double_of_size_zero_is_rejected() {
        let c = mpich();
        let mut ok = honest(&c);
        let err =
            check_table(&c, "x", |h| if h == c.long_double { Ok(0) } else { ok(h) }).unwrap_err();
        assert_eq!(err.datatype, "long_double");
    }
}
