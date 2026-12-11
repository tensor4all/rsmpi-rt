//! A carried call made while no MPI library can be loaded raises `UnsupportedMpiCall` with
//! `reason: NotLoaded` and its own name (`mpi-native-sys-backend`), counted by `stub_hits()`,
//! and the `LoadError` text is on stderr.
//!
//! No MPI library and no launcher are needed: the test makes the load fail. It runs itself as a
//! child process with `MPI_NATIVE_LIB` set to a path that does not exist, so
//! `ffi::loader::standalone()` returns `LoadError::NotFound` on every platform and the child's
//! calls reach the real failed-load path (nothing is injected). An environment variable is
//! process-global, so it is set on the child only, never in this process.
//!
//! * The **child** (`RSMPI_NATIVE_NOT_LOADED_CHILD` set) calls one carried function of each
//!   form, and one constant of each form, under `catch_unwind` (which stands in for the
//!   embedding library's C boundary): a `thunk!` function, a hand-written function, `MPI_Abort`
//!   (hand-written, and refused only under a host), a `constant!` accessor and a hand-written
//!   pointer constant. Each must raise `UnsupportedMpiCall::new(<its own name>, NotLoaded)` and
//!   `stub_hits()` must rise by exactly one (the child is single-threaded: `harness = false`).
//! * The **parent** runs the child and checks that it exited 0, that each case reported `ok`,
//!   and that the `LoadError` text is on the child's stderr exactly once (it is written once
//!   per process, not once per call).

use std::{
    os::raw::c_int,
    panic::{catch_unwind, AssertUnwindSafe},
    process::Command,
    ptr,
};

use mpi::ffi::{self, detect::LoadError, UnsupportedMpiCall, UnsupportedReason};

const CHILD_VAR: &str = "RSMPI_NATIVE_NOT_LOADED_CHILD";
/// A library path that cannot exist, so the load fails the same way on every machine.
const MISSING_LIBRARY: &str = "/nonexistent/rsmpi-rt-not-loaded/libmpi.so";

fn main() {
    if std::env::var_os(CHILD_VAR).is_some() {
        child();
    } else {
        parent();
    }
}

/// Run `call`, which must raise `UnsupportedMpiCall`; check it is `name` with `NotLoaded` and
/// that the counter rose by one.
fn expect_not_loaded(name: &'static str, call: impl FnOnce()) {
    let before = ffi::stub_hits();
    let caught = catch_unwind(AssertUnwindSafe(call));
    let payload = match caught {
        Ok(()) => panic!("{name}: returned instead of raising"),
        Err(payload) => payload,
    };
    let hit = payload
        .downcast_ref::<UnsupportedMpiCall>()
        .unwrap_or_else(|| panic!("{name}: the payload is not an UnsupportedMpiCall"));
    assert_eq!(
        *hit,
        UnsupportedMpiCall::new(name, UnsupportedReason::NotLoaded),
        "{name}"
    );
    assert_eq!(ffi::stub_hits(), before + 1, "{name}: not counted once");
    println!("not_loaded: {name}: raised NotLoaded, counted");
}

fn child() {
    // The unchanged `Err` of `standalone()`: the `LoadError`.
    // On Linux it names the path that was tried; on other platforms `detect_in_process` fails
    // first with the same variant and its own text.
    let error = match ffi::loader::standalone() {
        Err(error @ LoadError::NotFound { .. }) => error,
        Err(other) => panic!("expected LoadError::NotFound, got {other}"),
        Ok(library) => panic!("the load succeeded with {}", library.path),
    };
    #[cfg(target_os = "linux")]
    assert!(
        matches!(&error, LoadError::NotFound { tried } if *tried == [MISSING_LIBRARY]),
        "{error}"
    );
    // The text the parent looks for on stderr: one line per newline, so it is printed whole.
    println!(
        "not_loaded: load error text: {}",
        error.to_string().replace('\n', "\\n")
    );
    assert_eq!(
        ffi::stub_hits(),
        0,
        "standalone() alone must not count a hit"
    );

    // Literal 0 handles and null pointers: nothing is read before the library is asked for.
    expect_not_loaded("Comm_rank", || unsafe {
        let mut rank: c_int = 0;
        let _ = ffi::MPI_Comm_rank(0, &mut rank);
    });
    expect_not_loaded("Iprobe", || unsafe {
        let _ = ffi::MPI_Iprobe(0, 0, 0, ptr::null_mut(), ptr::null_mut());
    });
    expect_not_loaded("Abort", || unsafe {
        let _ = ffi::MPI_Abort(0, 7);
    });
    expect_not_loaded("COMM_WORLD", || {
        let _ = ffi::RSMPI_COMM_WORLD();
    });
    expect_not_loaded("IN_PLACE", || {
        let _ = ffi::RSMPI_IN_PLACE();
    });
    println!("not_loaded: child done: 5 calls raised NotLoaded");
}

fn parent() {
    let exe = std::env::current_exe().expect("the path of this test binary");
    let out = Command::new(exe)
        .env(CHILD_VAR, "1")
        .env("MPI_NATIVE_LIB", MISSING_LIBRARY)
        .output()
        .expect("running the child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    print!("{stdout}");
    eprint!("{stderr}");
    assert!(out.status.success(), "the child failed: {}", out.status);
    for name in ["Comm_rank", "Iprobe", "Abort", "COMM_WORLD", "IN_PLACE"] {
        let line = format!("not_loaded: {name}: raised NotLoaded, counted");
        assert_eq!(
            stdout.lines().filter(|l| *l == line).count(),
            1,
            "the child did not report: {line}"
        );
    }
    // The cause: the `LoadError` text the child's `standalone()` returned, once for the five
    // calls.
    let reported = stdout
        .lines()
        .find_map(|l| l.strip_prefix("not_loaded: load error text: "))
        .expect("the child did not report the LoadError text");
    let detail = reported.replace("\\n", "\n");
    assert!(
        detail.contains("no MPI library could be loaded"),
        "{detail}"
    );
    assert_eq!(
        stderr.matches(&detail).count(),
        1,
        "the LoadError text must be on the child's stderr exactly once"
    );
    println!("native_not_loaded: ok: 5 calls raised NotLoaded, LoadError text shown once");
}
