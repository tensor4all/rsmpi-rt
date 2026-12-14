//! `#[derive(Equivalence)]` in a process whose host initialized MPI.
//!
//! The binary loads the MPI library itself (`MPI_NATIVE_LIB`, else the default sonames) before
//! the first `ffi` call and initializes MPI through `ffi`, never through `mpi::initialize*`,
//! the way MPI.jl or mpi4py would. Run it under `mpiexec -n 2` and `-n 4`
//! (`ci/run-native-scenarios.sh` does and checks the `ok` lines). It needs the `derive` feature.
//!
//! In order, on every rank:
//!
//! 1. before `MPI_Init_thread`, a derived type panics with the pre-init text;
//! 2. after it, a derived struct `{ i32, f64, [u8; 3] }` (with padding) goes through a
//!    point-to-point exchange and an all-gather, and every field is checked;
//! 3. at a threading level below `Multiple`, a derived type first used on a thread other than
//!    the one that initialized MPI panics with the threaded-initialization text, while a type
//!    already built on the main thread can be used from another thread;
//! 4. after `MPI_Finalize` (through `ffi`), a derived type panics with the post-finalize text.

use std::{
    ffi::CString,
    mem::ManuallyDrop,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

use mpi::{
    ffi,
    topology::SimpleCommunicator,
    traits::{Communicator, CommunicatorCollectives, Destination, Equivalence, FromRaw, Source},
};

/// The one line `ci/run-native-scenarios.sh` accepts as "no MPI library here, skip". It is
/// matched exactly, and only when no `MPI library:` record was printed and no family is
/// expected.
const SKIP_MARKER: &str = "NATIVE-DERIVE-HOST-SKIPPED: no MPI library found";

/// The struct of the exchange: fields of three types, with padding between `a` and `b` and
/// after `c`.
#[derive(Equivalence, Clone, Copy, Debug, PartialEq, Default)]
#[repr(C)]
struct Mixed {
    a: i32,
    b: f64,
    c: [u8; 3],
}

/// What rank `r` holds: values that differ per field and per rank.
fn value_of(r: i32) -> Mixed {
    Mixed {
        a: 1000 + r,
        b: 0.5 + f64::from(r) * 8.0,
        c: [r as u8, 10 + r as u8, 20 + r as u8],
    }
}

// One type per step: a derived type builds its datatype once, and a panic poisons that once.
#[derive(Equivalence)]
struct BeforeInit(i32);
#[derive(Equivalence)]
struct OffMainThread(i32);
#[derive(Equivalence)]
struct BuiltOnMain(i32);
#[derive(Equivalence)]
struct AfterFinalize(i32);

/// The panic text of `f`; a failure of the caller if it did not panic.
fn panic_text(what: &str, f: impl FnOnce()) -> String {
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = catch_unwind(AssertUnwindSafe(f));
    let _ = std::panic::take_hook();
    match outcome {
        Ok(()) => panic!("{what}: expected a panic, got none"),
        Err(payload) => match payload.downcast::<String>() {
            Ok(text) => *text,
            Err(_) => panic!("{what}: the panic payload is not a String"),
        },
    }
}

fn check(code: i32, what: &str) {
    assert_eq!(code, 0, "{what} returned {code}");
}

fn main() {
    let expected_family = std::env::var("RSMPI_NATIVE_EXPECT_FAMILY")
        .ok()
        .filter(|f| !f.is_empty());
    load_like_a_host();
    let library = match ffi::loader::library() {
        Ok(library) => library,
        Err(error) if error.is_not_found() && expected_family.is_none() => {
            println!("no MPI library found ({error})");
            println!("{SKIP_MARKER}");
            return;
        }
        Err(error) => panic!("{error}"),
    };
    if let Some(expected) = &expected_family {
        assert_eq!(
            library.family.name(),
            expected,
            "the loader resolved {} ({}), not the expected family",
            library.path,
            library.family.name()
        );
    }

    // 1. Before the host initialized MPI.
    let text = panic_text("derived type before MPI_Init", || {
        BeforeInit::equivalent_datatype();
    });
    assert!(
        text.contains("Pre-MPI_Init datatype initialization"),
        "wrong pre-init panic: {text}"
    );

    // The host initializes MPI. FUNNELED, so a non-main thread must be refused.
    let mut raw: ffi::MPI_Comm = 0;
    unsafe {
        let mut provided = 0;
        check(
            ffi::MPI_Init_thread(
                ptr::null_mut(),
                ptr::null_mut(),
                ffi::RSMPI_THREAD_FUNNELED(),
                &mut provided,
            ),
            "MPI_Init_thread",
        );
        assert_ne!(
            provided,
            ffi::RSMPI_THREAD_MULTIPLE(),
            "the library provided THREAD_MULTIPLE, so the non-main-thread step would test nothing"
        );
        check(
            ffi::MPI_Comm_dup(ffi::RSMPI_COMM_WORLD(), &mut raw),
            "MPI_Comm_dup",
        );
    }
    let comm = ManuallyDrop::new(unsafe { SimpleCommunicator::from_raw(raw) });
    let rank = comm.rank();
    let size = comm.size();
    if rank == 0 {
        println!(
            "MPI library: {} ({}), {} ranks, derive host mode",
            library.path,
            library.family.name(),
            size
        );
    }
    assert!(size >= 2, "run with at least 2 ranks");
    assert!(
        mpi::environment::is_initialized(),
        "a host-initialized MPI must read as initialized"
    );

    // 2. A derived struct, first built on the main thread: a point-to-point exchange between
    // ranks 0 and 1 in both directions, and an all-gather over every rank.
    if rank == 0 {
        comm.process_at_rank(1).send(&value_of(0));
        let (got, _) = comm.process_at_rank(1).receive::<Mixed>();
        assert_eq!(got, value_of(1), "rank 0 received a wrong struct from 1");
    } else if rank == 1 {
        let (got, _) = comm.process_at_rank(0).receive::<Mixed>();
        assert_eq!(got, value_of(0), "rank 1 received a wrong struct from 0");
        comm.process_at_rank(0).send(&value_of(1));
    }
    let mut all = vec![Mixed::default(); size as usize];
    comm.all_gather_into(&value_of(rank), &mut all[..]);
    for (r, got) in all.iter().enumerate() {
        assert_eq!(
            *got,
            value_of(r as i32),
            "all_gather: wrong struct of rank {r}"
        );
    }
    comm.barrier();
    println!("rank {rank}: derive_host: ok: point-to-point and all-gather of a derived struct, every field checked");

    // 3. Threads below `Multiple`.
    assert_ne!(
        mpi::environment::threading_support(),
        mpi::Threading::Multiple
    );
    BuiltOnMain::equivalent_datatype();
    std::thread::spawn(|| {
        BuiltOnMain::equivalent_datatype();
    })
    .join()
    .expect("a type built on the main thread must be usable from another thread");
    let text = std::thread::spawn(|| {
        panic_text("derived type first used off the main thread", || {
            OffMainThread::equivalent_datatype();
        })
    })
    .join()
    .expect("the panic is caught on the thread");
    assert!(
        text.contains("Invalid threaded datatype initialization"),
        "wrong off-main-thread panic: {text}"
    );
    comm.barrier();
    println!("rank {rank}: derive_host: ok: a non-main thread is refused below Multiple, a built type is usable");

    // 4. After the host finalized MPI.
    unsafe {
        check(ffi::MPI_Comm_free(&mut raw), "MPI_Comm_free");
        check(ffi::MPI_Finalize(), "MPI_Finalize");
    }
    let text = panic_text("derived type after MPI_Finalize", || {
        AfterFinalize::equivalent_datatype();
    });
    assert!(
        text.contains("Post-MPI_Finalize datatype initialization"),
        "wrong post-finalize panic: {text}"
    );
    println!("rank {rank}: derive_host: ok: the pre-init and post-finalize panics are unchanged");
}

/// Load the MPI library into the process the way a host does: `RTLD_GLOBAL`, by
/// `MPI_NATIVE_LIB` or else the default sonames.
fn load_like_a_host() {
    let names: Vec<String> = match std::env::var("MPI_NATIVE_LIB") {
        Ok(p) if !p.is_empty() => vec![p],
        _ => ffi::loader::default_sonames()
            .iter()
            .map(|s| s.to_string())
            .collect(),
    };
    for name in names {
        let Ok(name) = CString::new(name) else {
            continue;
        };
        // SAFETY: loading the MPI library the way a host would.
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        if !handle.is_null() {
            return;
        }
    }
}
