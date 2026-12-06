//! `MPI_Abort` under the `mpi-native-sys` backend: refused while a host owns MPI, a real call
//! when rsmpi-rt loaded the library itself.
//!
//! Two modes, selected by the first command-line argument; run each under `mpiexec -n 2`
//! (`ci/run-native-scenarios.sh` does and checks the outcome):
//!
//! * `host`: this binary loads the MPI library itself (`MPI_NATIVE_LIB`, else the default
//!   sonames) **before** the first `ffi` call, as MPI.jl or mpi4py would, so the backend finds
//!   it already in the process. `MPI_Abort` must panic with `UnsupportedMpiCall` and be
//!   counted by `stub_hits()`, and the job must go on: a collective after the refusal still
//!   works. Exits 0.
//! * `standalone`: the backend loads the library (`ffi::loader::standalone()`), MPI is
//!   initialized, and rank 0 calls `MPI_Abort(MPI_COMM_WORLD, 7)` while the other ranks wait in
//!   a barrier. The launcher must tear the job down with its own abort report; a `survived`
//!   line means a rank was still running 30 s after the call, so the job was not stopped.
//!   The launcher forwards stdout through pipes and can lose it when the abort tears the job
//!   down, so the facts the script must prove are also written to files in the directory named
//!   by `RSMPI_ABORT_MARKER_DIR` (when set): `reached` (rank 0, synced before the call),
//!   `survived.r<rank>` and `panicked.r<rank>`.
//!
//! `MPI_NATIVE_LIB` and `RSMPI_NATIVE_EXPECT_FAMILY` behave as in `native_collectives`.

use std::{
    ffi::CString,
    io::Write,
    mem::ManuallyDrop,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

use mpi::{collective::SystemOperation, ffi, topology::SimpleCommunicator, traits::*};

const ERRORCODE: i32 = 7;

/// Directory for the marker files (see the module docs); unset means no files.
const MARKER_DIR_VAR: &str = "RSMPI_ABORT_MARKER_DIR";

/// Write `name` in the marker directory with `text` and sync it to disk, so the file outlives
/// the abort. A failure is reported on stderr and ignored: the script then misses the file and
/// fails the run, which is the safe direction.
fn write_marker(name: &str, text: &str) {
    let Some(dir) = std::env::var_os(MARKER_DIR_VAR).filter(|d| !d.is_empty()) else {
        return;
    };
    let path = std::path::Path::new(&dir).join(name);
    let result = std::fs::File::create(&path).and_then(|mut file| {
        file.write_all(text.as_bytes())?;
        file.sync_all()
    });
    if let Err(error) = result {
        eprintln!("cannot write marker {}: {error}", path.display());
    }
}

/// The one line `ci/run-native-scenarios.sh` accepts as "no MPI library here, skip". It is
/// matched exactly, and only when no `MPI library:` record was printed and no family is
/// expected.
const SKIP_MARKER: &str = "NATIVE-ABORT-SKIPPED: no MPI library found";

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if mode != "host" && mode != "standalone" {
        eprintln!("usage: native_abort host|standalone");
        std::process::exit(2);
    }
    let expected_family = std::env::var("RSMPI_NATIVE_EXPECT_FAMILY")
        .ok()
        .filter(|f| !f.is_empty());

    if mode == "host" {
        // The host's part: load the library before the backend looks. Without a library
        // there is nothing to refuse under; the standalone lookup below reports it.
        load_like_a_host();
    }
    let library = match if mode == "host" {
        ffi::loader::library()
    } else {
        ffi::loader::standalone()
    } {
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
        check(
            ffi::MPI_Comm_dup(ffi::RSMPI_COMM_WORLD(), &mut raw),
            "MPI_Comm_dup",
        );
    }
    let comm = ManuallyDrop::new(unsafe { SimpleCommunicator::from_raw(raw) });
    let rank = comm.rank();
    if rank == 0 {
        println!(
            "MPI library: {} ({}), {} ranks, {mode} mode",
            library.path,
            library.family.name(),
            comm.size()
        );
    }
    assert!(comm.size() >= 2, "run with at least 2 ranks");

    if mode == "host" {
        host(&comm, rank);
        unsafe {
            check(ffi::MPI_Comm_free(&mut raw), "MPI_Comm_free");
            check(ffi::MPI_Finalize(), "MPI_Finalize");
        }
        println!("rank {rank}: host mode passed");
    } else {
        standalone(&comm, rank);
    }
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

fn host(comm: &SimpleCommunicator, rank: i32) {
    std::panic::set_hook(Box::new(|_| {}));
    let before = ffi::stub_hits();
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
        ffi::MPI_Abort(ffi::RSMPI_COMM_WORLD(), ERRORCODE)
    }));
    let _ = std::panic::take_hook();
    let payload = match outcome {
        Ok(rc) => panic!("MPI_Abort returned {rc} under a host-owned MPI"),
        Err(payload) => payload,
    };
    let refusal = payload
        .downcast_ref::<ffi::UnsupportedMpiCall>()
        .expect("the refusal carries an UnsupportedMpiCall payload");
    assert_eq!(refusal.name, "Abort");
    assert_eq!(ffi::stub_hits(), before + 1, "the refusal is counted");

    // The job goes on: every rank refused, and collectives after it still work.
    comm.barrier();
    let size = comm.size();
    let mine = comm.rank();
    let mut sum = 0;
    comm.all_reduce_into(&mine, &mut sum, SystemOperation::sum());
    assert_eq!(sum, size * (size - 1) / 2, "all_reduce after the refusal");
    let mut value = if mine == 1 { 42 } else { 0 };
    comm.process_at_rank(1).broadcast_into(&mut value);
    assert_eq!(value, 42, "broadcast from rank 1 after the refusal");
    comm.barrier();
    println!("rank {rank}: MPI_Abort refused, collectives after it ok");
}

fn standalone(comm: &SimpleCommunicator, rank: i32) {
    // A panic on this path (for example an `UnsupportedMpiCall` refusal of `MPI_Abort`) is
    // recorded in a file too, then reported as usual.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        write_marker(&format!("panicked.r{rank}"), &format!("{info}\n"));
        default_hook(info);
    }));
    if rank == 0 {
        println!("rank 0: about to abort with errorcode {ERRORCODE}");
        let _ = std::io::stdout().flush();
        write_marker(
            "reached",
            &format!("reached MPI_Abort with errorcode {ERRORCODE}\n"),
        );
        let rc = unsafe { ffi::MPI_Abort(ffi::RSMPI_COMM_WORLD(), ERRORCODE) };
        // MPICH's `MPI_Abort` can return before the launcher kills the rank, so a return is not
        // a failure. A rank that is still alive after a grace period, long enough for any
        // launcher to act and shorter than the script's timeout, is.
        println!("rank 0: abort returned {rc}, waiting for the launcher");
        let _ = std::io::stdout().flush();
        std::thread::sleep(std::time::Duration::from_secs(30));
        write_marker("survived.r0", "still running 30 s after MPI_Abort\n");
        println!("rank 0: survived: still running 30 s after MPI_Abort");
    } else {
        comm.barrier();
        write_marker(&format!("survived.r{rank}"), "barrier passed\n");
        println!("rank {rank}: survived: barrier passed");
    }
    let _ = std::io::stdout().flush();
    // Reaching this line means the job was not torn down.
    std::process::exit(0);
}

fn check(rc: std::os::raw::c_int, what: &str) {
    assert_eq!(rc, ffi::RSMPI_SUCCESS(), "{what} returned {rc}");
}
