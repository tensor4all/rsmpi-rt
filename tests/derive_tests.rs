#![cfg(feature = "derive")]

use mpi::traits::Equivalence;

/// We test that #[derive(Equivalence)] correctly casts CONSTANT to a i32 for the
/// C interop. For defining a rust array, CONSTANT must be usize.
#[test]
fn derive_equivalence() {
    #[allow(dead_code)] // compile-only derive test; the items are never used
    const CONSTANT: usize = 7;
    #[derive(Equivalence)]
    #[allow(dead_code)] // compile-only derive test; the type is never used
    struct ArrayWrapper {
        // Size is a variable
        field: [f32; CONSTANT],
    }
    #[derive(Equivalence)]
    #[allow(dead_code)] // compile-only derive test; the type is never used
    struct ArrayWrapper2 {
        // Size is a {number}
        field: [usize; 7],
    }
}
