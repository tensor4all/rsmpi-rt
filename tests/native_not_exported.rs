//! A carried function the loaded library does not export raises `UnsupportedMpiCall` with
//! `reason: NotExported` (`mpi-native-sys-backend`), at the call and not cached.
//!
//! Run under `mpiexec -n 2` (`ci/run-native-scenarios.sh` does and checks the outcome). The
//! backend loads the library itself (`ffi::loader::standalone()`). The setup uses raw `ffi` only
//! and never calls the two functions under test. The mode comes from
//! `RSMPI_NATIVE_EXPECT_MISSING`, a space-separated list of C names:
//!
//! * **patched** (`MPI_Comm_get_name MPI_Iprobe`): the script points
//!   `MPI_NATIVE_LIB` at a copy of the library in which `ci/hide-symbol.py` hid exactly these
//!   names, so `dlsym` misses. `MPI_Comm_get_name` is a `thunk!` function, `MPI_Iprobe`
//!   a hand-written one (its own `resolve` call): the two lookup forms. Each call goes through `catch_unwind`, which
//!   stands in for the embedding library's C boundary (nothing in this repository catches at an
//!   `extern "C"` boundary); the payload must be an `UnsupportedMpiCall` with `NotExported`,
//!   counted once, and the same again at a second call (the miss is not cached). Then the
//!   neighbours of the carried set still work.
//! * **control** (unset or empty): the same two functions are called for real on the library
//!   the loader finds, so the patched run differs from this one only by the hidden names.
//!
//! Each mode also asks the run-time query (`ffi::capability::availability`, and
//! `mpi::environment::is_supported`) about the two names, before the first call and after the
//! calls, and about their neighbours, a constant and a stub.
//!
//! Every counter assertion is exact because `harness = false` makes the process
//! single-threaded: nothing else can raise in between. `MPI_NATIVE_LIB` and
//! `RSMPI_NATIVE_EXPECT_FAMILY` behave as in `native_collectives`.

use std::{
    ffi::CStr,
    os::raw::{c_char, c_int},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

use mpi::{
    environment::is_supported,
    ffi::{
        self,
        capability::{availability, Availability},
        UnsupportedReason,
    },
};

/// The one line `ci/run-native-scenarios.sh` would accept as "no MPI library here, skip". The
/// script's section never reads it: it skips on the shared decision before it runs this binary.
const SKIP_MARKER: &str = "NATIVE-NOT-EXPORTED-SKIPPED: no MPI library found";

/// The two names the test knows: the `thunk!` form and the hand-written form of `resolve`.
const THUNK: &str = "MPI_Comm_get_name";
const HAND_WRITTEN: &str = "MPI_Iprobe";

fn main() {
    let expected_family = std::env::var("RSMPI_NATIVE_EXPECT_FAMILY")
        .ok()
        .filter(|f| !f.is_empty());
    let missing_var = std::env::var("RSMPI_NATIVE_EXPECT_MISSING").unwrap_or_default();
    let missing: Vec<&str> = missing_var.split_whitespace().collect();
    for name in &missing {
        assert!(
            *name == THUNK || *name == HAND_WRITTEN,
            "RSMPI_NATIVE_EXPECT_MISSING names {name}, which this test does not know \
             (expected {THUNK} or {HAND_WRITTEN})"
        );
    }

    let library = match ffi::loader::standalone() {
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

    let (rank, size) = unsafe {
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
        let (mut rank, mut size) = (0, 0);
        check(
            ffi::MPI_Comm_rank(ffi::RSMPI_COMM_WORLD(), &mut rank),
            "MPI_Comm_rank",
        );
        check(
            ffi::MPI_Comm_size(ffi::RSMPI_COMM_WORLD(), &mut size),
            "MPI_Comm_size",
        );
        (rank, size)
    };
    if rank == 0 {
        println!(
            "MPI library: {} ({}), {size} ranks",
            library.path,
            library.family.name()
        );
    }
    assert!(size >= 2, "run with at least 2 ranks");
    assert_eq!(
        ffi::stub_hits(),
        0,
        "the setup raised an unsupported call before the test began"
    );

    if missing.is_empty() {
        control(rank);
    } else {
        patched(&missing, rank);
    }
    println!(
        "rank {rank}: not_exported: availability: {} ({})",
        if missing.is_empty() {
            "control"
        } else {
            "patched"
        },
        if missing.is_empty() {
            "both Available"
        } else {
            "both NotExported before and after the calls"
        }
    );
    unsafe {
        check(ffi::MPI_Barrier(ffi::RSMPI_COMM_WORLD()), "MPI_Barrier");
        check(ffi::MPI_Finalize(), "MPI_Finalize");
    }
}

/// One call of `name` with arguments that are valid for the real function. In the patched run
/// the lookup fails before any argument is read.
unsafe fn call(name: &str) -> c_int {
    if name == THUNK {
        let mut buf: [c_char; ffi::RSMPI_MAX_OBJECT_NAME] = [0; ffi::RSMPI_MAX_OBJECT_NAME];
        let mut len = 0;
        ffi::MPI_Comm_get_name(ffi::RSMPI_COMM_WORLD(), buf.as_mut_ptr(), &mut len)
    } else {
        probe_nothing()
    }
}

/// `MPI_Iprobe` for any message on `MPI_COMM_WORLD`; the test sends none, so it finds none.
unsafe fn probe_with(flag: &mut c_int) -> c_int {
    let mut status = std::mem::MaybeUninit::<ffi::MPI_Status>::zeroed();
    ffi::MPI_Iprobe(
        ffi::RSMPI_ANY_SOURCE(),
        ffi::RSMPI_ANY_TAG(),
        ffi::RSMPI_COMM_WORLD(),
        flag,
        status.as_mut_ptr(),
    )
}

unsafe fn probe_nothing() -> c_int {
    probe_with(&mut 0)
}

/// Call `name` once; assert it raised `NotExported` for `short`, counted exactly once.
fn assert_raises_not_exported(name: &str, short: &str, attempt: &str) {
    let before = ffi::stub_hits();
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { call(name) }));
    let payload = match outcome {
        Ok(rc) => panic!("{name} ({attempt} call) returned {rc} although the library lacks it"),
        Err(payload) => payload,
    };
    let miss = payload
        .downcast_ref::<ffi::UnsupportedMpiCall>()
        .unwrap_or_else(|| {
            panic!("{name} ({attempt} call): the payload is not UnsupportedMpiCall")
        });
    assert_eq!(miss.name, short, "{name} ({attempt} call): payload name");
    assert_eq!(
        miss.reason,
        ffi::UnsupportedReason::NotExported,
        "{name} ({attempt} call): a miss is NotExported, not a stub"
    );
    assert_eq!(
        ffi::stub_hits(),
        before + 1,
        "{name} ({attempt} call): counted exactly once"
    );
}

/// What the query says about `name`, and that `is_supported` agrees (`true` only for `Available`).
fn assert_availability(name: &str, expected: Availability, when: &str) {
    assert_eq!(
        availability(name).ok(),
        Some(expected),
        "availability({name}) {when}"
    );
    assert_eq!(
        is_supported(name),
        expected == Availability::Available,
        "is_supported({name}) {when}"
    );
}

/// The answers that do not depend on the mode: a constant, a stub, a neighbour of the two names.
fn assert_unchanged_answers(when: &str) {
    assert_availability("RSMPI_COMM_WORLD", Availability::Available, when);
    assert_availability(
        "MPI_Comm_spawn_multiple",
        Availability::Unsupported(UnsupportedReason::Stub),
        when,
    );
    for neighbour in [
        "MPI_Comm_size",
        "MPI_Comm_dup",
        "MPI_Errhandler_free",
        "MPI_Comm_get_errhandler",
    ] {
        assert_availability(neighbour, Availability::Available, when);
    }
}

fn patched(missing: &[&str], rank: i32) {
    // Before any call of the two names: the answer comes from the lookup alone.
    for name in missing {
        assert_availability(
            name,
            Availability::Unsupported(UnsupportedReason::NotExported),
            "before the call",
        );
    }
    assert_unchanged_answers("in the patched run, before the calls");
    assert_eq!(ffi::stub_hits(), 0, "the query raised an unsupported call");
    // The expected panics are silent and the previous hook comes back afterwards. An assertion
    // that fails in between is caught here, so the hook is restored, and reported (the silent
    // hook would hide its message) before the unwind goes on.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        for name in missing {
            let short = name.strip_prefix("MPI_").unwrap_or(name);
            assert_raises_not_exported(name, short, "first");
            // The miss is not cached: the second call looks up again and raises again.
            assert_raises_not_exported(name, short, "second");
            println!("rank {rank}: not_exported: {name}: raised NotExported twice, counted");
        }
    }));
    std::panic::set_hook(previous);
    if let Err(failure) = outcome {
        let message = failure
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| failure.downcast_ref::<&str>().copied())
            .unwrap_or("a non-string panic payload");
        eprintln!("rank {rank}: not_exported: FAILED: {message}");
        std::panic::resume_unwind(failure);
    }

    for name in missing {
        assert_availability(
            name,
            Availability::Unsupported(UnsupportedReason::NotExported),
            "after the calls",
        );
    }
    assert_unchanged_answers("in the patched run, after the calls");

    // The carried neighbours still work, and one other hand-written function runs for real.
    unsafe {
        let mut size = 0;
        check(
            ffi::MPI_Comm_size(ffi::RSMPI_COMM_WORLD(), &mut size),
            "MPI_Comm_size",
        );
        assert!(size >= 2);
        check(ffi::MPI_Barrier(ffi::RSMPI_COMM_WORLD()), "MPI_Barrier");
        if missing.contains(&HAND_WRITTEN) {
            let mut dup = 0;
            check(
                ffi::MPI_Comm_dup(ffi::RSMPI_COMM_WORLD(), &mut dup),
                "MPI_Comm_dup",
            );
            check(ffi::MPI_Comm_free(&mut dup), "MPI_Comm_free");
        }
    }
}

fn control(rank: i32) {
    for name in [THUNK, HAND_WRITTEN] {
        assert_availability(
            name,
            Availability::Available,
            "in the control run, before the call",
        );
    }
    assert_unchanged_answers("in the control run, before the calls");
    unsafe {
        let mut buf: [c_char; ffi::RSMPI_MAX_OBJECT_NAME] = [0; ffi::RSMPI_MAX_OBJECT_NAME];
        let mut len = 0;
        check(
            ffi::MPI_Comm_get_name(ffi::RSMPI_COMM_WORLD(), buf.as_mut_ptr(), &mut len),
            THUNK,
        );
        // The MPI standard fixes the default name of the predefined communicators: MPI-4.1,
        // section 8.8 "Naming Objects" (https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node211.htm):
        // "the names of MPI_COMM_WORLD, MPI_COMM_SELF, [...] will have the default of "MPI_COMM_WORLD", [...]"
        let name = CStr::from_ptr(buf.as_ptr())
            .to_str()
            .expect("name is UTF-8");
        assert_eq!(name, "MPI_COMM_WORLD");
        assert_eq!(usize::try_from(len).ok(), Some(name.len()));

        let mut flag = -1;
        check(probe_with(&mut flag), HAND_WRITTEN);
        assert_eq!(flag, 0, "no message is pending, so Iprobe reports none");
    }
    for name in [THUNK, HAND_WRITTEN] {
        assert_availability(
            name,
            Availability::Available,
            "in the control run, after the call",
        );
    }
    assert_unchanged_answers("in the control run, after the calls");
    assert_eq!(
        ffi::stub_hits(),
        0,
        "the control run raised an unsupported call"
    );
    println!("rank {rank}: not_exported: control: {THUNK} {HAND_WRITTEN} ran");
}

fn check(rc: c_int, what: &str) {
    assert_eq!(rc, ffi::RSMPI_SUCCESS(), "{what} returned {rc}");
}
