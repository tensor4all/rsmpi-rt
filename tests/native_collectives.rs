//! Scenario tests for the collectives carried by the `mpi-native-sys` backend.
//!
//! The communicator is **host-initialized**: MPI is started through `ffi` directly, as an
//! MPI.jl or mpi4py host would, and rsmpi-rt only adopts a duplicate of `MPI_COMM_WORLD`
//! (it never calls `mpi::initialize()`). Every scenario then goes through rsmpi-rt's safe
//! API, checks its result on every rank, and the run asserts that no panic stub was reached.
//!
//! Run with 2 and 4 ranks:
//!
//! ```text
//! cargo test --no-default-features --features mpi-native-sys-backend \
//!     --test native_collectives --no-run
//! mpiexec -n 4 target/debug/deps/native_collectives-<hash>
//! ```
//!
//! `MPI_NATIVE_LIB` selects the MPI library of a standalone run. `RSMPI_NATIVE_EXPECT_FAMILY`
//! (`mpich-abi`, `openmpi-abi` or `standard-abi`) makes the run fail unless the loader resolved
//! that family, and turns "no MPI library found" from a skip into a failure; CI sets it per
//! matrix leg so a leg cannot silently exercise another MPI. Scenarios are selected by
//! name through the command-line arguments or `RSMPI_NATIVE_SCENARIOS` (comma-separated);
//! by default all run. A scenario that reaches a stub is reported as `STUB` and fails the
//! run. The run reports only the first failing scenario (see below); to see every scenario that
//! still hits a stub, run them one by one by name (the arguments or `RSMPI_NATIVE_SCENARIOS`).
//!
//! A scenario that panics on one rank (a failed assertion or a stub) may leave its peers
//! waiting in a collective that rank will never enter. The rank therefore reports the failure
//! and exits nonzero at once, without `MPI_Finalize`, and the launcher tears the job down. The
//! run stops at the first failing scenario. In addition, a watchdog thread bounds each phase
//! (`init`, each scenario, `finalize`) to 120 s by default so a hang — such as a stalled
//! launcher or disagreeing ranks — cannot spin indefinitely: when the deadline expires it
//! prints `watchdog: scenario <name> exceeded <n>s` to stderr and exits with code 124. Set
//! `RSMPI_NATIVE_WATCHDOG_SECS` to override the per-scenario deadline in seconds, or `0` to
//! disable it.
//!
//! A failure **before** `MPI_Init_thread` (a loader error, a `RSMPI_NATIVE_EXPECT_FAMILY`
//! mismatch, an unknown scenario name, an invalid control variable, or `MPI_Init_thread`
//! failing on one rank only) is a distinct failure mode: surviving peers can enter
//! `MPI_Init_thread` or block at the pre-scenario barrier waiting for a rank that never
//! joined. Every pre-`MPI_Init` failure path in `main` therefore prints an error to stderr
//! and calls `process::exit(1)` instead of panicking. Launchers differ in how they handle a
//! rank that exits before registering with PMI (Open MPI tears the job down immediately;
//! MPICH / Intel MPI Hydra can leave surviving peers waiting), and a peer that has already
//! reached the barrier is not rescued by an early exit on another rank. The launcher-side
//! timeout (`timeout 120` in `ci/run-native-scenarios.sh`) together with the watchdog above —
//! not the test's own exit path — is therefore what bounds this hang. Set
//! `RSMPI_NATIVE_PREINIT_FAIL=rank<N>` to reproduce it on demand: rank `N` (identified from
//! launcher rank environment variables before `MPI_Init_thread`) exits 1 before
//! `MPI_Init_thread` while the remaining ranks proceed normally.

use std::{
    collections::HashSet,
    ffi::{CStr, CString},
    io::Write,
    mem::{offset_of, size_of, ManuallyDrop},
    os::raw::{c_char, c_int, c_long, c_short, c_uint, c_void},
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use mpi::{
    collective::SystemOperation,
    datatype::{Partition, PartitionMut},
    ffi,
    point_to_point::Status,
    raw::{AsRaw, FromRaw},
    topology::SimpleCommunicator,
    traits::*,
    Count,
};

type Scenario = fn(&SimpleCommunicator);

/// How many `UnsupportedMpiCall` panics the scenarios raised **on purpose** and matched exactly
/// (name and reason), each counted by `stub_hits`. A scenario increments it only after it has
/// checked the payload, and `main` requires `stub_hits == EXPECTED_REFUSALS`.
static EXPECTED_REFUSALS: AtomicUsize = AtomicUsize::new(0);

/// The one line a standalone run without any MPI library prints to report a skip.
/// `ci/check-native-symbols.sh` accepts a skip only on an exact match of this line.
const SKIP_MARKER: &str = "NATIVE-SCENARIOS-SKIPPED: no MPI library found";

const WATCHDOG_ENV: &str = "RSMPI_NATIVE_WATCHDOG_SECS";
const DEFAULT_WATCHDOG_SECS: u64 = 120;
const PREINIT_FAIL_ENV: &str = "RSMPI_NATIVE_PREINIT_FAIL";
const LAUNCHER_RANK_ENVS: &[&str] = &[
    "PMI_RANK",
    "OMPI_COMM_WORLD_RANK",
    "PMIX_RANK",
    "SLURM_PROCID",
    "MV2_COMM_WORLD_RANK",
];

const SCENARIOS: &[(&str, Scenario)] = &[
    ("all_reduce_i32", all_reduce_i32),
    ("all_reduce_i64", all_reduce_i64),
    ("all_reduce_u64", all_reduce_u64),
    ("all_reduce_f64", all_reduce_f64),
    ("broadcast", broadcast),
    ("all_gather", all_gather),
    ("immediate_probe", immediate_probe),
    ("status_out", status_out),
    ("requests", requests),
    ("request_lifecycle", request_lifecycle),
    ("persistent_requests", persistent_requests),
    ("status_arrays", status_arrays),
    ("status_set", status_set),
    ("all_to_all_varcount", all_to_all_varcount),
    ("generated_thunks", generated_thunks),
    ("errors_return", errors_return),
    ("out_handles", out_handles),
    ("out_handle_failures", out_handle_failures),
    ("predefined_datatypes", predefined_datatypes),
    ("mpi_io", mpi_io),
    ("mpi_io_nonblocking", mpi_io_nonblocking),
    ("mpi_io_split", mpi_io_split),
    ("mpi_io_shared", mpi_io_shared),
    ("rma_windows", rma_windows),
    ("rma_windows_more", rma_windows_more),
    ("dynamic_processes", dynamic_processes),
    (
        "all_reduce_arithmetic_and_bit_ops",
        all_reduce_arithmetic_and_bit_ops,
    ),
    ("all_reduce_logical_ops", all_reduce_logical_ops),
    ("all_reduce_maxloc_minloc", all_reduce_maxloc_minloc),
    ("in_place", in_place),
    ("dist_graph_weights", dist_graph_weights),
    ("cartesian_coords", cartesian_coords),
    ("comm_constructors", comm_constructors),
    ("intercomm", intercomm),
    ("error_class_values", error_class_values),
    ("errors_raised", errors_raised),
    ("attribute_keys", attribute_keys),
    ("type_match_size", type_match_size),
    ("combiner_named", combiner_named),
    ("derived_datatypes", derived_datatypes),
    ("all_reduce_long_double", all_reduce_long_double),
    ("nonblocking_collectives", nonblocking_collectives),
    ("w_collectives", w_collectives),
    ("mpix_query", mpix_query),
    // Compiled only with the `complex` feature; `ci/run-native-scenarios.sh` builds this binary
    // with it and requires the `ok` line of every rank, so a leg cannot drop the step.
    #[cfg(feature = "complex")]
    ("complex32_round_trip", complex32_round_trip),
];

fn main() {
    let timeout_secs = match watchdog_timeout_secs() {
        Ok(secs) => secs,
        Err(msg) => exit_pre_init(None, msg),
    };
    let mut watchdog = match Watchdog::start(timeout_secs) {
        Ok(watchdog) => watchdog,
        Err(msg) => exit_pre_init(None, msg),
    };
    let expected_family = match std::env::var("RSMPI_NATIVE_EXPECT_FAMILY") {
        Ok(f) if !f.is_empty() => Some(f),
        Ok(_) | Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(raw)) => exit_pre_init(
            Some(&mut watchdog),
            format_args!("RSMPI_NATIVE_EXPECT_FAMILY is not valid UTF-8: {raw:?}"),
        ),
    };
    // Skip only when no MPI library can be found at all and no family is expected; every
    // other loader error is a real failure.
    let library = match catch_unwind(ffi::loader::standalone) {
        Ok(Ok(library)) => library,
        Ok(Err(error)) if error.is_not_found() && expected_family.is_none() => {
            println!("no MPI library found ({error})");
            println!("{SKIP_MARKER}");
            return;
        }
        Ok(Err(error)) => exit_pre_init(Some(&mut watchdog), error),
        Err(payload) => exit_pre_init(
            Some(&mut watchdog),
            format_args!("MPI loader panicked: {}", panic_message(&payload)),
        ),
    };
    if let Some(expected) = &expected_family {
        if library.family.name() != expected {
            exit_pre_init(
                Some(&mut watchdog),
                format_args!(
                    "the loader resolved {} ({}), not the expected family {expected}",
                    library.path,
                    library.family.name()
                ),
            );
        }
    }

    // A spawned child of the scenario `dynamic_processes` may carry a step tag instead of a
    // scenario name; whether this process is a child is decided after `MPI_Init_thread`.
    let child_args = dyn_child_args();
    let selected = if child_args.is_some() {
        Vec::new()
    } else {
        match selected_scenarios() {
            Ok(selected) => selected,
            Err(msg) => exit_pre_init(Some(&mut watchdog), msg),
        }
    };

    match preinit_fail_rank() {
        Ok(Some(target_rank)) => match launcher_rank() {
            Ok(Some(rank)) if rank == target_rank => exit_pre_init(
                Some(&mut watchdog),
                format_args!(
                    "rank {rank}: {PREINIT_FAIL_ENV}=rank{target_rank}: exiting before MPI_Init"
                ),
            ),
            Ok(Some(_)) => {}
            Ok(None) => exit_pre_init(
                Some(&mut watchdog),
                format_args!(
                    "{PREINIT_FAIL_ENV}=rank{target_rank} set, but no launcher rank \
                     environment variable ({}) is present",
                    LAUNCHER_RANK_ENVS.join(", ")
                ),
            ),
            Err(msg) => exit_pre_init(Some(&mut watchdog), msg),
        },
        Ok(None) => {}
        Err(msg) => exit_pre_init(Some(&mut watchdog), msg),
    }

    // The host's part: initialize MPI and hand over a duplicate of MPI_COMM_WORLD.
    let mut raw: ffi::MPI_Comm = 0;
    let mut parent: ffi::MPI_Comm = ffi::RSMPI_COMM_NULL();
    let init_result = catch_unwind(AssertUnwindSafe(|| unsafe {
        let mut provided = 0;
        let rc = ffi::MPI_Init_thread(
            ptr::null_mut(),
            ptr::null_mut(),
            ffi::RSMPI_THREAD_FUNNELED(),
            &mut provided,
        );
        if rc != ffi::RSMPI_SUCCESS() {
            return Err(format!("MPI_Init_thread returned {rc}"));
        }
        // A process that `MPI_Comm_spawn` or `MPI_Comm_spawn_multiple` started (scenario
        // `dynamic_processes`) has a parent and runs the child's part, not the scenarios.
        let rc = ffi::MPI_Comm_get_parent(&mut parent);
        if rc != ffi::RSMPI_SUCCESS() {
            return Err(format!("MPI_Comm_get_parent returned {rc}"));
        }
        if parent != ffi::RSMPI_COMM_NULL() {
            return Ok(());
        }
        let rc = ffi::MPI_Comm_dup(ffi::RSMPI_COMM_WORLD(), &mut raw);
        if rc != ffi::RSMPI_SUCCESS() {
            return Err(format!("MPI_Comm_dup returned {rc}"));
        }
        if !mpi::is_initialized() {
            return Err(
                "MPI_Init_thread succeeded, but mpi::is_initialized() returned false".to_string(),
            );
        }
        Ok(())
    }));
    match init_result {
        Ok(Ok(())) => {}
        Ok(Err(msg)) => exit_pre_init(Some(&mut watchdog), msg),
        Err(payload) => exit_pre_init(
            Some(&mut watchdog),
            format_args!("MPI initialization panicked: {}", panic_message(&payload)),
        ),
    }

    if parent != ffi::RSMPI_COMM_NULL() {
        // The child of a spawn: its checks print their own lines and decide the exit status; the
        // parents hear about a failed check through the exchange, and a child that never
        // starts or hangs ends in the watchdog of the parents' step.
        let args: Vec<String> = std::env::args().skip(1).collect();
        let ok = catch_unwind(AssertUnwindSafe(|| dyn_child_main(parent, &args))).unwrap_or_else(
            |payload| {
                println!("child: FAILED ({})", panic_message(&payload));
                false
            },
        );
        watchdog.disarm();
        if ok {
            // SAFETY: MPI is initialized, and the child has completed its MPI work.
            unsafe { check(ffi::MPI_Finalize(), "MPI_Finalize") };
            std::process::exit(0);
        }
        let _ = std::io::stdout().flush();
        std::process::exit(1);
    }

    // rsmpi-rt's part: adopt the host's communicator without owning it.
    let comm = ManuallyDrop::new(unsafe { SimpleCommunicator::from_raw(raw) });
    let rank = comm.rank();
    if rank == 0 {
        println!(
            "MPI library: {} ({}), {} ranks",
            library.path,
            library.family.name(),
            comm.size()
        );
    }

    // Silence the default hook for the expected stub panics; other panics are printed below.
    std::panic::set_hook(Box::new(|_| {}));
    for (name, scenario) in SCENARIOS {
        if !selected.iter().any(|s| s == name) {
            continue;
        }
        watchdog.enter(name);
        comm.barrier();
        let outcome = match catch_unwind(AssertUnwindSafe(|| scenario(&comm))) {
            Ok(()) => "ok".to_string(),
            Err(payload) => {
                if let Some(stub) = payload.downcast_ref::<ffi::UnsupportedMpiCall>() {
                    format!("STUB ({stub})")
                } else {
                    format!("FAILED ({})", panic_message(&payload))
                }
            }
        };
        println!("rank {rank}: {name}: {outcome}");
        if outcome != "ok" {
            // A scenario that panicked may have skipped collectives its peers are about to
            // enter (or are blocked in), so this rank cannot rejoin them: any later barrier
            // or collective would deadlock the job. Report and leave without `MPI_Finalize`;
            // the launcher then terminates the other ranks and exits nonzero.
            watchdog.disarm();
            eprintln!("rank {rank}: scenario {name} did not complete; terminating the run");
            std::process::exit(1);
        }
    }
    let _ = std::panic::take_hook();
    watchdog.enter("finalize");
    comm.barrier();

    let stub_hits = ffi::stub_hits();
    let held = ffi::held_datatype_arrays();
    if held != 0 {
        watchdog.disarm();
        eprintln!("rank {rank}: held datatype arrays {held} at finalize");
        std::process::exit(1);
    }
    unsafe {
        check(ffi::MPI_Comm_free(&mut raw), "MPI_Comm_free");
        check(ffi::MPI_Finalize(), "MPI_Finalize");
    }
    // The only stub hits allowed are the verified refusals of `w_collectives`
    // (`EXPECTED_REFUSALS`): any other hit, a second refusal or a refusal of another name fails.
    let expected_refusals = EXPECTED_REFUSALS.load(Ordering::SeqCst);
    if stub_hits != expected_refusals {
        watchdog.disarm();
        eprintln!("rank {rank}: stub hits {stub_hits}, expected refusals {expected_refusals}");
        std::process::exit(1);
    }
    println!("rank {rank}: all scenarios passed, no unexpected stub hits");
}

struct Watchdog {
    inner: Option<WatchdogInner>,
}

struct WatchdogInner {
    shared: Arc<WatchdogShared>,
    timeout: Duration,
    handle: Option<JoinHandle<()>>,
}

struct WatchdogShared {
    state: Mutex<WatchdogState>,
    cvar: Condvar,
}

struct WatchdogState {
    scenario: &'static str,
    deadline: Instant,
    done: bool,
}

impl Watchdog {
    fn start(timeout_secs: Option<u64>) -> Result<Self, String> {
        let Some(secs) = timeout_secs else {
            return Ok(Self { inner: None });
        };
        let timeout = Duration::from_secs(secs);
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| format!("{WATCHDOG_ENV}={secs} overflows Instant"))?;
        let shared = Arc::new(WatchdogShared {
            state: Mutex::new(WatchdogState {
                scenario: "init",
                deadline,
                done: false,
            }),
            cvar: Condvar::new(),
        });
        let thread_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("native-watchdog".into())
            .spawn(move || {
                let mut state = thread_shared
                    .state
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                loop {
                    if state.done {
                        return;
                    }
                    let now = Instant::now();
                    if now >= state.deadline {
                        let scenario = state.scenario;
                        drop(state);
                        eprintln!("watchdog: scenario {scenario} exceeded {secs}s");
                        let _ = std::io::stderr().flush();
                        std::process::exit(124);
                    }
                    let remaining = state.deadline - now;
                    let (guard, _) = thread_shared
                        .cvar
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(|e| e.into_inner());
                    state = guard;
                }
            })
            .map_err(|err| format!("failed to spawn watchdog thread: {err}"))?;
        Ok(Self {
            inner: Some(WatchdogInner {
                shared,
                timeout,
                handle: Some(handle),
            }),
        })
    }

    fn enter(&self, scenario: &'static str) {
        if let Some(inner) = &self.inner {
            let mut state = inner.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.scenario = scenario;
            if let Some(deadline) = Instant::now().checked_add(inner.timeout) {
                state.deadline = deadline;
            }
            inner.shared.cvar.notify_one();
        }
    }

    fn disarm(&mut self) {
        if let Some(mut inner) = self.inner.take() {
            {
                let mut state = inner.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.done = true;
                inner.shared.cvar.notify_one();
            }
            if let Some(handle) = inner.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.disarm();
    }
}

fn exit_pre_init(watchdog: Option<&mut Watchdog>, msg: impl std::fmt::Display) -> ! {
    if let Some(watchdog) = watchdog {
        watchdog.disarm();
    }
    eprintln!("native_collectives: {msg}");
    let _ = std::io::stderr().flush();
    std::process::exit(1);
}

fn watchdog_timeout_secs() -> Result<Option<u64>, String> {
    let secs = match std::env::var(WATCHDOG_ENV) {
        Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<u64>().map_err(|_| {
            format!("{WATCHDOG_ENV} must be a non-negative integer (seconds), got {raw:?}")
        })?,
        Ok(_) | Err(std::env::VarError::NotPresent) => DEFAULT_WATCHDOG_SECS,
        Err(std::env::VarError::NotUnicode(raw)) => {
            return Err(format!("{WATCHDOG_ENV} is not valid UTF-8: {raw:?}"));
        }
    };
    Ok((secs != 0).then_some(secs))
}

fn preinit_fail_rank() -> Result<Option<u32>, String> {
    match std::env::var(PREINIT_FAIL_ENV) {
        Ok(raw) if raw.trim().is_empty() => Ok(None),
        Ok(raw) => {
            let trimmed = raw.trim();
            let Some(digits) = trimmed.strip_prefix("rank") else {
                return Err(format!(
                    "{PREINIT_FAIL_ENV} must be `rank<N>` (for example `rank0`), got {raw:?}"
                ));
            };
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "{PREINIT_FAIL_ENV} must be `rank<N>` (for example `rank0`), got {raw:?}"
                ));
            }
            let rank = digits
                .parse::<u32>()
                .map_err(|_| format!("{PREINIT_FAIL_ENV} rank out of range: {raw:?}"))?;
            Ok(Some(rank))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(raw)) => {
            Err(format!("{PREINIT_FAIL_ENV} is not valid UTF-8: {raw:?}"))
        }
    }
}

fn launcher_rank() -> Result<Option<u32>, String> {
    for name in LAUNCHER_RANK_ENVS {
        match std::env::var(name) {
            Ok(raw) if !raw.trim().is_empty() => {
                let rank = raw
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| format!("{name} must be a non-negative integer, got {raw:?}"))?;
                return Ok(Some(rank));
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => continue,
            Err(std::env::VarError::NotUnicode(raw)) => {
                return Err(format!("{name} is not valid UTF-8: {raw:?}"));
            }
        }
    }
    Ok(None)
}

fn selected_scenarios() -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for arg in std::env::args_os().skip(1) {
        let name = arg
            .into_string()
            .map_err(|raw| format!("scenario argument is not valid UTF-8: {raw:?}"))?;
        names.push(name);
    }
    if names.is_empty() {
        match std::env::var("RSMPI_NATIVE_SCENARIOS") {
            Ok(list) => {
                names = list
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
            }
            Err(std::env::VarError::NotPresent) => {}
            Err(std::env::VarError::NotUnicode(raw)) => {
                return Err(format!(
                    "RSMPI_NATIVE_SCENARIOS is not valid UTF-8: {raw:?}"
                ));
            }
        }
    }
    if names.is_empty() {
        return Ok(SCENARIOS.iter().map(|(n, _)| n.to_string()).collect());
    }
    for name in &names {
        if !SCENARIOS.iter().any(|(n, _)| n == name) {
            return Err(format!("unknown scenario {name}"));
        }
    }
    Ok(names)
}

fn check(rc: std::os::raw::c_int, what: &str) {
    assert_eq!(rc, ffi::RSMPI_SUCCESS(), "{what} returned {rc}");
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// `MPI_Allreduce` with `MIN`, `MAX` and `SUM` on `value(r)` of every rank `r`. The values are
/// chosen so the three results differ at every rank count, so a swapped op handle fails.
fn check_all_reduce<T>(comm: &SimpleCommunicator, value: impl Fn(i32) -> T, sum: bool)
where
    T: Equivalence + Copy + PartialOrd + std::ops::Add<Output = T> + std::fmt::Debug,
{
    let all: Vec<T> = (0..comm.size()).map(&value).collect();
    let mine = value(comm.rank());
    let fold = |f: fn(T, T) -> T| all[1..].iter().fold(all[0], |a, &b| f(a, b));
    let mut ops = vec![
        (
            "min",
            SystemOperation::min(),
            fold(|a, b| if b < a { b } else { a }),
        ),
        (
            "max",
            SystemOperation::max(),
            fold(|a, b| if b > a { b } else { a }),
        ),
    ];
    if sum {
        ops.push(("sum", SystemOperation::sum(), fold(|a, b| a + b)));
    }
    for (name, op, expected) in ops {
        let mut result = mine;
        comm.all_reduce_into(&mine, &mut result, op);
        assert_eq!(result, expected, "all_reduce {name}");
    }
}

fn all_reduce_i32(comm: &SimpleCommunicator) {
    // Negative values: an unsigned datatype would order them wrongly.
    check_all_reduce(comm, |r| 7 * (r + 1) - 100, true);
}

fn all_reduce_i64(comm: &SimpleCommunicator) {
    // Beyond 32 bits and negative: a 32-bit datatype or an unsigned one would be caught.
    check_all_reduce(comm, |r| (r as i64 + 1) * (1 << 33) - (1 << 40), true);
}

fn all_reduce_u64(comm: &SimpleCommunicator) {
    // Above 2^63: a signed datatype would order these wrongly.
    check_all_reduce(comm, |r| (1u64 << 63) + (r as u64) * (1 << 33) + 3, false);
    // SUM separately, on values whose sum does not overflow.
    check_all_reduce(comm, |r| (r as u64 + 1) * (1 << 34) + 1, true);
}

fn all_reduce_f64(comm: &SimpleCommunicator) {
    // Dyadic, non-integer values: every summation order is exact.
    check_all_reduce(comm, |r| 1.5 * r as f64 - 3.0 + 0.25, true);
}

fn broadcast(comm: &SimpleCommunicator) {
    // A non-zero root, so a root argument that is ignored or misplaced fails.
    let root = comm.size() - 1;
    let root_process = comm.process_at_rank(root);
    let is_root = comm.rank() == root;

    let expected_u8: Vec<u8> = (0..17u8)
        .map(|i| i.wrapping_mul(37).wrapping_add(5))
        .collect();
    let mut bytes = if is_root {
        expected_u8.clone()
    } else {
        vec![0u8; expected_u8.len()]
    };
    root_process.broadcast_into(&mut bytes[..]);
    assert_eq!(bytes, expected_u8, "broadcast u8");

    let expected_i32: Vec<i32> = (0..5).map(|i| -1000 * i + 7).collect();
    let mut ints = if is_root {
        expected_i32.clone()
    } else {
        vec![0i32; expected_i32.len()]
    };
    root_process.broadcast_into(&mut ints[..]);
    assert_eq!(ints, expected_i32, "broadcast i32");
}

fn all_gather(comm: &SimpleCommunicator) {
    let size = comm.size() as usize;
    let rank = comm.rank();

    let mine_i32 = [10 * rank + 1, -rank - 1];
    let mut got_i32 = vec![0i32; 2 * size];
    comm.all_gather_into(&mine_i32[..], &mut got_i32[..]);
    let expected_i32: Vec<i32> = (0..size as i32)
        .flat_map(|r| [10 * r + 1, -r - 1])
        .collect();
    assert_eq!(got_i32, expected_i32, "all_gather i32");

    let mine_i64 = (rank as i64 + 1) << 40;
    let mut got_i64 = vec![0i64; size];
    comm.all_gather_into(&mine_i64, &mut got_i64[..]);
    let expected_i64: Vec<i64> = (0..size as i64).map(|r| (r + 1) << 40).collect();
    assert_eq!(got_i64, expected_i64, "all_gather i64");
}

/// A ring, one message at a time: rank 0 sends to rank 1; every other rank waits for the
/// message of its predecessor, polling `MPI_Iprobe` on `any_process()`, receives it and then
/// sends to its successor; rank 0 finally probes and receives from the last rank. Every
/// blocking send therefore has a rank that is already waiting for it, as the standard needs
/// (a blocking `MPI_Send` may wait for the matching receive), and nothing is left in flight
/// even when the probe is a stub.
fn immediate_probe(comm: &SimpleCommunicator) {
    const TAG: i32 = 77;
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: immediate_probe: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    let next = (rank + 1) % size;
    let previous = (rank + size - 1) % size;
    let payload = [rank as u8, 0xa5];

    // Nothing sends this tag: the probe reports no message (the `flag == 0` path).
    const UNUSED_TAG: i32 = 79;
    assert!(
        comm.any_process()
            .immediate_probe_with_tag(UNUSED_TAG)
            .is_none(),
        "probe of a tag no one sends"
    );

    if rank == 0 {
        comm.process_at_rank(next).send_with_tag(&payload[..], TAG);
    }

    let probed = catch_unwind(AssertUnwindSafe(|| loop {
        if let Some(status) = comm.any_process().immediate_probe_with_tag(TAG) {
            break status;
        }
    }));
    // Drain through the carried matched receive in either case.
    let (msg, status) = comm.any_process().receive_vec_with_tag::<u8>(TAG);
    assert_eq!(status.source_rank(), previous, "receive source");
    assert_eq!(msg, vec![previous as u8, 0xa5], "receive payload");
    if rank != 0 {
        comm.process_at_rank(next).send_with_tag(&payload[..], TAG);
    }
    let probed = probed.unwrap_or_else(|payload| resume_unwind(payload));
    assert_eq!(probed.source_rank(), previous, "probe source");
    assert_eq!(probed.tag(), TAG, "probe tag");
    assert_eq!(probed.count(u8::equivalent_datatype()), 2, "probe count");
}

/// A status whose three public fields are all `-12345`, built through raw `ffi`: the safe API
/// builds statuses with `with_uninitialized` and cannot pre-set them.
fn preset_status() -> ffi::MPI_Status {
    const UNSET: i32 = -12345;
    let mut status: ffi::MPI_Status = unsafe { std::mem::zeroed() };
    status.MPI_SOURCE = UNSET;
    status.MPI_TAG = UNSET;
    status.MPI_ERROR = UNSET;
    status
}

/// The status-out calls without a request: `MPI_Sendrecv`, `MPI_Sendrecv_replace`, `MPI_Probe`,
/// `MPI_Recv` and `MPI_Mprobe` (the generated `s` kind) and `MPI_Improbe` and `MPI_Mrecv`
/// (hand-written). Rank `r` sends step `k` to
/// `next` with the tag `1000 + 10 * r + k` and `k + 1` values, so the source, the tag and the
/// count of every message differ, and a swapped offset or a wrong field changes the result.
/// The ring is the only traffic, so non-overtaking keeps the steps in order at every rank.
///
/// `MPI_ERROR` is never asserted: after a call with a single status it is undefined (MPI-4.1
/// section 3.7.3).
fn status_out(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: status_out: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tag must stay far below the tag upper bound (at least 32767).
    assert!(size <= 100, "status_out: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let tag = |src: i32, k: i32| 1000 + 10 * src + k;
    // `k + 1` values, different for every rank and step.
    let payload = |src: i32, k: i32| -> Vec<i32> {
        (0..=k).map(|j| (k + 1) * 100_000 + src * 100 + j).collect()
    };
    let int = i32::equivalent_datatype();
    let any_tag = ffi::RSMPI_ANY_TAG();
    let any_source = ffi::RSMPI_ANY_SOURCE();
    let count_of = |status: &ffi::MPI_Status| Status::from_raw(*status).count(int);
    // One ring step in which every rank first waits for its predecessor, except rank 0, which
    // sends first and receives last. Every blocking send then has a receiver that is already
    // on its way to receive, as the standard needs.
    let chain = |k: i32, receive: &mut dyn FnMut()| {
        let send = || {
            comm.process_at_rank(next)
                .send_with_tag(&payload(rank, k)[..], tag(rank, k))
        };
        if rank == 0 {
            send();
        }
        receive();
        if rank != 0 {
            send();
        }
    };

    // MPI_Sendrecv, ANY_SOURCE and ANY_TAG: the status says who sent what.
    let (got, status): (i32, Status) = mpi::point_to_point::send_receive_with_tags(
        &payload(rank, 0)[0],
        &comm.process_at_rank(next),
        tag(rank, 0),
        &comm.any_process(),
        any_tag,
    );
    assert_eq!(status.source_rank(), prev, "Sendrecv source");
    assert_eq!(status.tag(), tag(prev, 0), "Sendrecv tag");
    assert_eq!(status.count(int), 1, "Sendrecv count");
    assert_eq!(got, payload(prev, 0)[0], "Sendrecv payload");
    comm.barrier();

    // MPI_Sendrecv_replace, step 1: two values, replaced in place.
    let mut buf = payload(rank, 1);
    let status = mpi::point_to_point::send_receive_replace_into_with_tags(
        &mut buf[..],
        &comm.process_at_rank(next),
        tag(rank, 1),
        &comm.any_process(),
        any_tag,
    );
    assert_eq!(status.source_rank(), prev, "Sendrecv_replace source");
    assert_eq!(status.tag(), tag(prev, 1), "Sendrecv_replace tag");
    assert_eq!(status.count(int), 2, "Sendrecv_replace count");
    assert_eq!(buf, payload(prev, 1), "Sendrecv_replace buffer");
    comm.barrier();

    // MPI_Probe(ANY_SOURCE, tag), step 2, then the receive: the same fields and count on both.
    chain(2, &mut || {
        let probed = comm.any_process().probe_with_tag(tag(prev, 2));
        assert_eq!(probed.source_rank(), prev, "Probe source");
        assert_eq!(probed.tag(), tag(prev, 2), "Probe tag");
        assert_eq!(probed.count(int), 3, "Probe count");
        let (msg, status) = comm
            .process_at_rank(probed.source_rank())
            .receive_vec_with_tag::<i32>(probed.tag());
        assert_eq!(status.source_rank(), prev, "Probe+Recv source");
        assert_eq!(status.tag(), tag(prev, 2), "Probe+Recv tag");
        assert_eq!(status.count(int), 3, "Probe+Recv count");
        assert_eq!(msg, payload(prev, 2), "Probe+Recv payload");
    });
    comm.barrier();

    // MPI_Probe(ANY_SOURCE, ANY_TAG) with a pre-set status, step 3: the library fills it.
    chain(3, &mut || {
        let mut status = preset_status();
        let rc = unsafe { ffi::MPI_Probe(any_source, any_tag, comm.as_raw(), &mut status) };
        check(rc, "MPI_Probe");
        assert_eq!(status.MPI_SOURCE, prev, "raw Probe source");
        assert_eq!(status.MPI_TAG, tag(prev, 3), "raw Probe tag");
        assert_eq!(count_of(&status), 4, "raw Probe count");
        let (msg, _) = comm
            .process_at_rank(prev)
            .receive_vec_with_tag::<i32>(tag(prev, 3));
        assert_eq!(msg, payload(prev, 3), "raw Probe payload");
    });
    comm.barrier();

    // MPI_Improbe, step 4. The caller's status and message are pre-set. Nobody sends the unused
    // tag, so the call reports no message and writes neither the fields nor the message.
    const UNUSED_TAG: i32 = 79;
    const MARKER: ffi::MPI_Message = 0x5a5a_5a5a;
    let unchanged = |status: &ffi::MPI_Status, message: ffi::MPI_Message, what: &str| {
        assert_eq!(status.MPI_SOURCE, -12345, "{what}: source untouched");
        assert_eq!(status.MPI_TAG, -12345, "{what}: tag untouched");
        assert_eq!(message, MARKER, "{what}: message untouched");
    };
    let mut flag: Count = -1;
    let mut message: ffi::MPI_Message = MARKER;
    let mut status = preset_status();
    let rc = unsafe {
        ffi::MPI_Improbe(
            any_source,
            UNUSED_TAG,
            comm.as_raw(),
            &mut flag,
            &mut message,
            &mut status,
        )
    };
    check(rc, "MPI_Improbe (unused tag)");
    assert_eq!(flag, 0, "Improbe of a tag no one sends");
    unchanged(&status, message, "Improbe without a message");
    // Then a tag that is sent: poll until the message is there.
    chain(4, &mut || {
        let mut message: ffi::MPI_Message = MARKER;
        let mut status = preset_status();
        let mut flag: Count = -1;
        while flag != 1 {
            let rc = unsafe {
                ffi::MPI_Improbe(
                    any_source,
                    tag(prev, 4),
                    comm.as_raw(),
                    &mut flag,
                    &mut message,
                    &mut status,
                )
            };
            check(rc, "MPI_Improbe");
            if flag == 0 {
                unchanged(&status, message, "Improbe polling");
            }
        }
        assert_eq!(status.MPI_SOURCE, prev, "Improbe source");
        assert_eq!(status.MPI_TAG, tag(prev, 4), "Improbe tag");
        assert_eq!(count_of(&status), 5, "Improbe count");
        assert_ne!(message, MARKER, "Improbe wrote the message");
        assert_ne!(
            message,
            ffi::RSMPI_MESSAGE_NULL(),
            "Improbe matched a message"
        );
        let mut got = [0i32; 5];
        let mut recv_status = preset_status();
        let rc = unsafe {
            ffi::MPI_Mrecv(
                got.as_mut_ptr() as *mut c_void,
                5,
                int.as_raw(),
                &mut message,
                &mut recv_status,
            )
        };
        check(rc, "MPI_Mrecv");
        assert_eq!(got.to_vec(), payload(prev, 4), "Improbe+Mrecv payload");
        assert_eq!(recv_status.MPI_SOURCE, prev, "Mrecv source");
        assert_eq!(recv_status.MPI_TAG, tag(prev, 4), "Mrecv tag");
        assert_eq!(
            message,
            ffi::RSMPI_MESSAGE_NULL(),
            "Mrecv frees the message"
        );
    });
    comm.barrier();

    // The safe immediate_matched_probe_with_tag, step 5.
    chain(5, &mut || {
        let (message, status) = loop {
            if let Some(found) = comm
                .any_process()
                .immediate_matched_probe_with_tag(tag(prev, 5))
            {
                break found;
            }
        };
        assert_eq!(status.source_rank(), prev, "matched probe source");
        assert_eq!(status.tag(), tag(prev, 5), "matched probe tag");
        assert_eq!(status.count(int), 6, "matched probe count");
        let (msg, _) = (message, status).matched_receive_vec::<i32>();
        assert_eq!(msg, payload(prev, 5), "matched probe payload");
    });
    comm.barrier();

    // RSMPI_STATUS_IGNORE: MPI_Probe and MPI_Sendrecv succeed and the data arrives.
    chain(6, &mut || {
        let rc = unsafe {
            ffi::MPI_Probe(
                any_source,
                tag(prev, 6),
                comm.as_raw(),
                ffi::RSMPI_STATUS_IGNORE(),
            )
        };
        check(rc, "MPI_Probe with STATUS_IGNORE");
        let (msg, _) = comm
            .process_at_rank(prev)
            .receive_vec_with_tag::<i32>(tag(prev, 6));
        assert_eq!(msg, payload(prev, 6), "Probe with STATUS_IGNORE payload");
    });
    comm.barrier();
    let (send, mut recv) = (payload(rank, 7)[0], -1i32);
    let rc = unsafe {
        ffi::MPI_Sendrecv(
            &send as *const i32 as *const c_void,
            1,
            int.as_raw(),
            next,
            tag(rank, 7),
            &mut recv as *mut i32 as *mut c_void,
            1,
            int.as_raw(),
            prev,
            tag(prev, 7),
            comm.as_raw(),
            ffi::RSMPI_STATUS_IGNORE(),
        )
    };
    check(rc, "MPI_Sendrecv with STATUS_IGNORE");
    assert_eq!(
        recv,
        payload(prev, 7)[0],
        "Sendrecv with STATUS_IGNORE payload"
    );
    comm.barrier();

    // The null process on both sides: nothing moves, and the status says so (MPI-4.1 section
    // 3.10, Null MPI Processes: "the status object returns source = MPI_PROC_NULL, tag =
    // MPI_ANY_TAG and count = 0"). The values differ per family.
    let proc_null = ffi::RSMPI_PROC_NULL();
    let (send, mut recv) = (payload(rank, 8)[0], -1i32);
    let mut status = preset_status();
    let rc = unsafe {
        ffi::MPI_Sendrecv(
            &send as *const i32 as *const c_void,
            1,
            int.as_raw(),
            proc_null,
            tag(rank, 8),
            &mut recv as *mut i32 as *mut c_void,
            1,
            int.as_raw(),
            proc_null,
            tag(prev, 8),
            comm.as_raw(),
            &mut status,
        )
    };
    check(rc, "MPI_Sendrecv with the null process");
    assert_eq!(status.MPI_SOURCE, proc_null, "null process source");
    assert_eq!(status.MPI_TAG, any_tag, "null process tag");
    assert_eq!(count_of(&status), 0, "null process count");
    assert_eq!(recv, -1, "null process receives nothing");
    comm.barrier();

    // MPI_Recv, step 9: ANY_SOURCE and ANY_TAG with a pre-set status. The library fills the
    // fields, and the count read from the same status is the number of values sent. (The safe
    // `receive_vec` goes through `MPI_Mprobe` and `MPI_Mrecv`, so nothing above reaches `MPI_Recv`.)
    chain(9, &mut || {
        let mut got = [0i32; 10];
        let mut status = preset_status();
        let rc = unsafe {
            ffi::MPI_Recv(
                got.as_mut_ptr() as *mut c_void,
                10,
                int.as_raw(),
                any_source,
                any_tag,
                comm.as_raw(),
                &mut status,
            )
        };
        check(rc, "MPI_Recv");
        assert_eq!(status.MPI_SOURCE, prev, "raw Recv source");
        assert_eq!(status.MPI_TAG, tag(prev, 9), "raw Recv tag");
        assert_eq!(count_of(&status), 10, "raw Recv count");
        assert_eq!(got.to_vec(), payload(prev, 9), "raw Recv payload");
    });
    comm.barrier();

    // MPI_Mprobe then MPI_Mrecv, step 10, with a pre-set status and message. The probe writes the
    // message and the status; the receive reads the same message and leaves MESSAGE_NULL.
    chain(10, &mut || {
        let mut message: ffi::MPI_Message = MARKER;
        let mut status = preset_status();
        let rc = unsafe {
            ffi::MPI_Mprobe(
                any_source,
                tag(prev, 10),
                comm.as_raw(),
                &mut message,
                &mut status,
            )
        };
        check(rc, "MPI_Mprobe");
        assert_eq!(status.MPI_SOURCE, prev, "raw Mprobe source");
        assert_eq!(status.MPI_TAG, tag(prev, 10), "raw Mprobe tag");
        assert_eq!(count_of(&status), 11, "raw Mprobe count");
        assert_ne!(message, MARKER, "Mprobe wrote the message");
        assert_ne!(
            message,
            ffi::RSMPI_MESSAGE_NULL(),
            "Mprobe matched a message"
        );
        let mut got = [0i32; 11];
        let mut recv_status = preset_status();
        let rc = unsafe {
            ffi::MPI_Mrecv(
                got.as_mut_ptr() as *mut c_void,
                11,
                int.as_raw(),
                &mut message,
                &mut recv_status,
            )
        };
        check(rc, "MPI_Mrecv after MPI_Mprobe");
        assert_eq!(got.to_vec(), payload(prev, 10), "Mprobe+Mrecv payload");
        assert_eq!(recv_status.MPI_SOURCE, prev, "raw Mrecv source");
        assert_eq!(recv_status.MPI_TAG, tag(prev, 10), "raw Mrecv tag");
        assert_eq!(count_of(&recv_status), 11, "raw Mrecv count");
        assert_eq!(
            message,
            ffi::RSMPI_MESSAGE_NULL(),
            "Mrecv leaves MESSAGE_NULL"
        );
    });
    comm.barrier();

    // RSMPI_STATUS_IGNORE: MPI_Mprobe, MPI_Mrecv (step 11) and MPI_Recv (step 12) succeed and the
    // data arrives.
    chain(11, &mut || {
        let mut message: ffi::MPI_Message = MARKER;
        let rc = unsafe {
            ffi::MPI_Mprobe(
                any_source,
                tag(prev, 11),
                comm.as_raw(),
                &mut message,
                ffi::RSMPI_STATUS_IGNORE(),
            )
        };
        check(rc, "MPI_Mprobe with STATUS_IGNORE");
        assert_ne!(
            message, MARKER,
            "Mprobe with STATUS_IGNORE wrote the message"
        );
        let mut got = [0i32; 12];
        let rc = unsafe {
            ffi::MPI_Mrecv(
                got.as_mut_ptr() as *mut c_void,
                12,
                int.as_raw(),
                &mut message,
                ffi::RSMPI_STATUS_IGNORE(),
            )
        };
        check(rc, "MPI_Mrecv with STATUS_IGNORE");
        assert_eq!(
            got.to_vec(),
            payload(prev, 11),
            "Mrecv with STATUS_IGNORE payload"
        );
        assert_eq!(
            message,
            ffi::RSMPI_MESSAGE_NULL(),
            "Mrecv with STATUS_IGNORE leaves MESSAGE_NULL"
        );
    });
    comm.barrier();
    chain(12, &mut || {
        let mut got = [0i32; 13];
        let rc = unsafe {
            ffi::MPI_Recv(
                got.as_mut_ptr() as *mut c_void,
                13,
                int.as_raw(),
                prev,
                tag(prev, 12),
                comm.as_raw(),
                ffi::RSMPI_STATUS_IGNORE(),
            )
        };
        check(rc, "MPI_Recv with STATUS_IGNORE");
        assert_eq!(
            got.to_vec(),
            payload(prev, 12),
            "Recv with STATUS_IGNORE payload"
        );
    });
    comm.barrier();

    // The null process on the receive side (MPI-4.1 section 3.10): MPI_Recv returns at once with
    // an empty status, and MPI_Mprobe returns MPI_MESSAGE_NO_PROC and an empty status.
    let mut recv = -1i32;
    let mut status = preset_status();
    let rc = unsafe {
        ffi::MPI_Recv(
            &mut recv as *mut i32 as *mut c_void,
            1,
            int.as_raw(),
            proc_null,
            tag(prev, 13),
            comm.as_raw(),
            &mut status,
        )
    };
    check(rc, "MPI_Recv from the null process");
    assert_eq!(status.MPI_SOURCE, proc_null, "Recv null process source");
    assert_eq!(status.MPI_TAG, any_tag, "Recv null process tag");
    assert_eq!(count_of(&status), 0, "Recv null process count");
    assert_eq!(recv, -1, "Recv from the null process receives nothing");
    let mut message: ffi::MPI_Message = MARKER;
    let mut status = preset_status();
    let rc = unsafe {
        ffi::MPI_Mprobe(
            proc_null,
            tag(prev, 13),
            comm.as_raw(),
            &mut message,
            &mut status,
        )
    };
    check(rc, "MPI_Mprobe of the null process");
    assert_eq!(
        message,
        ffi::RSMPI_MESSAGE_NO_PROC(),
        "Mprobe null process message"
    );
    assert_eq!(status.MPI_SOURCE, proc_null, "Mprobe null process source");
    assert_eq!(status.MPI_TAG, any_tag, "Mprobe null process tag");
    assert_eq!(count_of(&status), 0, "Mprobe null process count");
}

/// Single requests: `MPI_Isend`, `MPI_Irecv`, `MPI_Issend` (generated), `MPI_Wait`, `MPI_Test` and
/// `MPI_Request_get_status` (hand-written). Rank `r` sends step `k` to `next` with the tag
/// `1000 + 10 * r + k` and `k + 1` values, as in `status_out`, so the source, the tag and the
/// count of every message differ. Every receive is posted before the send, so nothing depends on
/// a send completing early. The steps that poll a request (1 and 2) check, with a status pre-set
/// to `-12345`, that a poll which reports "not complete" leaves the status alone. The first poll
/// of each runs before any rank has sent (a barrier separates it from the send), so it reports
/// "not complete" on every library and the pre-set check always runs.
///
/// Steps 0, 3 and 4 go through the safe layer (`immediate_receive_into_with_tag`,
/// `immediate_send_with_tag`, `immediate_synchronous_send_with_tag`, `Request::wait`,
/// `Request::test`, `wait_without_status`), so the scenario also shows `src/request.rs` on the
/// native backend. Steps 1, 2 and 5 are raw `ffi`, because only raw calls can pre-set a status
/// and show the request handle after the call.
///
/// Not asserted: `MPI_ERROR` (undefined after a single-completion call, MPI-4.1 section 3.7.3),
/// and the state of a request after a failed completion (the standard does not define it).
fn requests(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: requests: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tag must stay far below the tag upper bound (at least 32767).
    assert!(size <= 100, "requests: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let tag = |src: i32, k: i32| 1000 + 10 * src + k;
    let payload = |src: i32, k: i32| -> Vec<i32> {
        (0..=k).map(|j| (k + 1) * 100_000 + src * 100 + j).collect()
    };
    let int = i32::equivalent_datatype();
    let any_tag = ffi::RSMPI_ANY_TAG();
    let any_source = ffi::RSMPI_ANY_SOURCE();
    let null_request = ffi::RSMPI_REQUEST_NULL();
    let count_of = |status: &ffi::MPI_Status| Status::from_raw(*status).count(int);
    let unchanged = |status: &ffi::MPI_Status, what: &str| {
        assert_eq!(status.MPI_SOURCE, -12345, "{what}: source untouched");
        assert_eq!(status.MPI_TAG, -12345, "{what}: tag untouched");
    };

    // Step 0, safe API: Irecv(ANY_SOURCE, ANY_TAG) + Isend to `next` + wait.
    let sent = payload(rank, 0);
    let mut got = vec![0i32; 1];
    let status = mpi::request::scope(|scope| {
        let rreq = comm
            .any_process()
            .immediate_receive_into_with_tag(scope, &mut got[..], any_tag);
        let sreq =
            comm.process_at_rank(next)
                .immediate_send_with_tag(scope, &sent[..], tag(rank, 0));
        let status = rreq.wait();
        sreq.wait_without_status();
        status
    });
    assert_eq!(status.source_rank(), prev, "wait source");
    assert_eq!(status.tag(), tag(prev, 0), "wait tag");
    assert_eq!(status.count(int), 1, "wait count");
    assert_eq!(got, payload(prev, 0), "wait payload");
    comm.barrier();

    // Step 1, raw MPI_Test loop on a pre-set status. The request is `REQUEST_NULL` once the test
    // reports completion (`Request::test` consumes the request, so only raw ffi shows it).
    let sent = payload(rank, 1);
    let mut got = vec![0i32; 2];
    let mut rreq = null_request;
    let rc = unsafe {
        ffi::MPI_Irecv(
            got.as_mut_ptr() as *mut c_void,
            2,
            int.as_raw(),
            any_source,
            any_tag,
            comm.as_raw(),
            &mut rreq,
        )
    };
    check(rc, "MPI_Irecv");
    assert_ne!(rreq, null_request, "Irecv wrote the request");
    let mut sreq = null_request;
    let mut sent_yet = false;
    let status = loop {
        let mut status = preset_status();
        let mut flag: Count = -1;
        let rc = unsafe { ffi::MPI_Test(&mut rreq, &mut flag, &mut status) };
        check(rc, "MPI_Test");
        if flag != 0 {
            break status;
        }
        unchanged(&status, "Test without completion");
        assert_ne!(
            rreq, null_request,
            "Test without completion keeps the request"
        );
        if !sent_yet {
            // The first poll found nothing: nobody has sent yet, and nobody does before this
            // barrier.
            comm.barrier();
            let rc = unsafe {
                ffi::MPI_Isend(
                    sent.as_ptr() as *const c_void,
                    2,
                    int.as_raw(),
                    next,
                    tag(rank, 1),
                    comm.as_raw(),
                    &mut sreq,
                )
            };
            check(rc, "MPI_Isend");
            sent_yet = true;
        }
    };
    assert!(sent_yet, "the first Test ran before any send");
    assert_eq!(status.MPI_SOURCE, prev, "Test source");
    assert_eq!(status.MPI_TAG, tag(prev, 1), "Test tag");
    assert_eq!(count_of(&status), 2, "Test count");
    assert_eq!(rreq, null_request, "Test frees the request on completion");
    assert_eq!(got, payload(prev, 1), "Test payload");
    let rc = unsafe { ffi::MPI_Wait(&mut sreq, ffi::RSMPI_STATUS_IGNORE()) };
    check(rc, "MPI_Wait on the send");
    assert_eq!(sreq, null_request, "Wait frees the send request");
    comm.barrier();

    // Step 2, raw MPI_Request_get_status loop on a pre-set status. It leaves the request active:
    // `MPI_Wait` then completes it with the same fields and frees it.
    let sent = payload(rank, 2);
    let mut got = vec![0i32; 3];
    let mut rreq = null_request;
    let rc = unsafe {
        ffi::MPI_Irecv(
            got.as_mut_ptr() as *mut c_void,
            3,
            int.as_raw(),
            any_source,
            any_tag,
            comm.as_raw(),
            &mut rreq,
        )
    };
    check(rc, "MPI_Irecv (get_status)");
    let mut sreq = null_request;
    let mut sent_yet = false;
    let status = loop {
        let mut status = preset_status();
        let mut flag: Count = -1;
        let rc = unsafe { ffi::MPI_Request_get_status(rreq, &mut flag, &mut status) };
        check(rc, "MPI_Request_get_status");
        if flag != 0 {
            break status;
        }
        unchanged(&status, "Request_get_status without completion");
        if !sent_yet {
            comm.barrier();
            let rc = unsafe {
                ffi::MPI_Isend(
                    sent.as_ptr() as *const c_void,
                    3,
                    int.as_raw(),
                    next,
                    tag(rank, 2),
                    comm.as_raw(),
                    &mut sreq,
                )
            };
            check(rc, "MPI_Isend (get_status)");
            sent_yet = true;
        }
    };
    assert!(sent_yet, "the first Request_get_status ran before any send");
    assert_eq!(status.MPI_SOURCE, prev, "Request_get_status source");
    assert_eq!(status.MPI_TAG, tag(prev, 2), "Request_get_status tag");
    assert_eq!(count_of(&status), 3, "Request_get_status count");
    // The request is still active: `rreq` was passed by value, so the discriminating check is
    // that `MPI_Wait` completes it below (a wrong free in `Request_get_status` would break that).
    let mut wait_status = preset_status();
    let rc = unsafe { ffi::MPI_Wait(&mut rreq, &mut wait_status) };
    check(rc, "MPI_Wait after Request_get_status");
    assert_eq!(rreq, null_request, "Wait frees the request");
    assert_eq!(wait_status.MPI_SOURCE, prev, "Wait source");
    assert_eq!(wait_status.MPI_TAG, tag(prev, 2), "Wait tag");
    assert_eq!(count_of(&wait_status), 3, "Wait count");
    assert_eq!(got, payload(prev, 2), "Wait payload");
    // `STATUS_IGNORE` is accepted by `MPI_Wait` (the path of `wait_without_status`).
    let rc = unsafe { ffi::MPI_Wait(&mut sreq, ffi::RSMPI_STATUS_IGNORE()) };
    check(rc, "MPI_Wait with STATUS_IGNORE");
    assert_eq!(
        sreq, null_request,
        "Wait with STATUS_IGNORE frees the request"
    );
    comm.barrier();

    // Step 3, the safe `Request::test` loop.
    let sent = payload(rank, 3);
    let mut got = vec![0i32; 4];
    let status = mpi::request::scope(|scope| {
        let mut rreq =
            comm.any_process()
                .immediate_receive_into_with_tag(scope, &mut got[..], any_tag);
        let sreq =
            comm.process_at_rank(next)
                .immediate_send_with_tag(scope, &sent[..], tag(rank, 3));
        let status = loop {
            match rreq.test() {
                Ok(status) => break status,
                Err(pending) => rreq = pending,
            }
        };
        sreq.wait_without_status();
        status
    });
    assert_eq!(status.source_rank(), prev, "Request::test source");
    assert_eq!(status.tag(), tag(prev, 3), "Request::test tag");
    assert_eq!(status.count(int), 4, "Request::test count");
    assert_eq!(got, payload(prev, 3), "Request::test payload");
    comm.barrier();

    // Step 4, `MPI_Issend` (the synchronous producer): it completes once the receive matched.
    let sent = payload(rank, 4);
    let mut got = vec![0i32; 5];
    let rstatus = mpi::request::scope(|scope| {
        let rreq = comm.process_at_rank(prev).immediate_receive_into_with_tag(
            scope,
            &mut got[..],
            tag(prev, 4),
        );
        let sreq = comm
            .process_at_rank(next)
            .immediate_synchronous_send_with_tag(scope, &sent[..], tag(rank, 4));
        let rstatus = rreq.wait();
        // The status of a send carries no defined fields: only that the wait completed.
        let _ = sreq.wait();
        rstatus
    });
    assert_eq!(rstatus.source_rank(), prev, "Issend receive source");
    assert_eq!(rstatus.tag(), tag(prev, 4), "Issend receive tag");
    assert_eq!(rstatus.count(int), 5, "Issend receive count");
    assert_eq!(got, payload(prev, 4), "Issend payload");
    comm.barrier();

    // Step 5, `MPI_Wait` on `MPI_REQUEST_NULL`: the empty status (MPI-4.1 section 3.7.3).
    let mut request = null_request;
    let mut status = preset_status();
    let rc = unsafe { ffi::MPI_Wait(&mut request, &mut status) };
    check(rc, "MPI_Wait on MPI_REQUEST_NULL");
    assert_eq!(request, null_request, "Wait keeps REQUEST_NULL");
    assert_eq!(status.MPI_SOURCE, any_source, "empty status source");
    assert_eq!(status.MPI_TAG, any_tag, "empty status tag");
    assert_eq!(count_of(&status), 0, "empty status count");
}

/// The three-argument raw `MPI_Irecv` of `count` `i32`s from `source` with `tag`.
fn raw_irecv(comm: ffi::MPI_Comm, buf: &mut [i32], source: i32, tag: i32) -> ffi::MPI_Request {
    let mut request = ffi::RSMPI_REQUEST_NULL();
    let rc = unsafe {
        ffi::MPI_Irecv(
            buf.as_mut_ptr() as *mut c_void,
            buf.len() as Count,
            i32::equivalent_datatype().as_raw(),
            source,
            tag,
            comm,
            &mut request,
        )
    };
    check(rc, "MPI_Irecv");
    assert_ne!(
        request,
        ffi::RSMPI_REQUEST_NULL(),
        "Irecv wrote the request"
    );
    request
}

/// The raw `MPI_Isend` of `buf` to `dest` with `tag`.
fn raw_isend(comm: ffi::MPI_Comm, buf: &[i32], dest: i32, tag: i32) -> ffi::MPI_Request {
    let mut request = ffi::RSMPI_REQUEST_NULL();
    let rc = unsafe {
        ffi::MPI_Isend(
            buf.as_ptr() as *const c_void,
            buf.len() as Count,
            i32::equivalent_datatype().as_raw(),
            dest,
            tag,
            comm,
            &mut request,
        )
    };
    check(rc, "MPI_Isend");
    request
}

/// The sends of one step: each message buffer stays alive until the sends are completed.
struct Sends {
    comm: ffi::MPI_Comm,
    requests: Vec<ffi::MPI_Request>,
    buffers: Vec<Vec<i32>>,
}

impl Sends {
    fn new(comm: ffi::MPI_Comm) -> Self {
        Sends {
            comm,
            requests: Vec::new(),
            buffers: Vec::new(),
        }
    }

    fn push(&mut self, buf: Vec<i32>, dest: i32, tag: i32) {
        // The heap block of `buf` does not move when the vectors grow.
        self.requests.push(raw_isend(self.comm, &buf, dest, tag));
        self.buffers.push(buf);
    }

    /// Complete the sends one by one with `MPI_Wait` and `MPI_STATUS_IGNORE`, so that the steps
    /// do not depend on `MPI_STATUSES_IGNORE` before the step that tests it.
    fn wait(mut self) {
        for request in &mut self.requests {
            let rc = unsafe { ffi::MPI_Wait(request, ffi::RSMPI_STATUS_IGNORE()) };
            check(rc, "MPI_Wait on a send");
        }
    }
}

/// Whether the three public fields of `status` are still the pre-set `-12345`.
fn is_preset(status: &ffi::MPI_Status) -> bool {
    (status.MPI_SOURCE, status.MPI_TAG, status.MPI_ERROR) == (-12345, -12345, -12345)
}

/// The request lifecycle, part 1: `MPI_Request_free`, `MPI_Cancel`, `MPI_Ibsend`, `MPI_Irsend`,
/// `MPI_Imrecv` and `RSMPI_BSEND_OVERHEAD`. Raw `ffi`, because the steps look at what the safe layer
/// hides: the request handle after each call. Rank `r` sends step `k` to `next` with the tag
/// `3000 + 100 * k + r` and three values that differ per step and rank. Every request is completed
/// with `MPI_Wait` (no `MPI_Waitall`).
///
/// Steps: 1 `MPI_Request_free` of an `MPI_Isend` (the handle is `MPI_REQUEST_NULL` afterwards, and the
/// message still arrives: freeing does not cancel, MPI-4.1 section 3.7.3); 2 `MPI_Cancel` of an
/// `MPI_Irecv` that no send matches, then `MPI_Wait` (`MPI_Test_cancelled` is 1 and the request is
/// `MPI_REQUEST_NULL`: such a receive cannot complete normally, so its cancellation must succeed,
/// and section 3.8.4 says a cancelled receive alters no part of the receive buffer, which the step
/// checks; the request is still to be completed by `MPI_Wait` after `MPI_Cancel`);
/// 3 `MPI_Ibsend` into an attached buffer of `MPI_Pack_size + RSMPI_BSEND_OVERHEAD()` bytes (section
/// 3.6.1: the size of the packed message plus the overhead is what one message needs), then
/// `MPI_Buffer_detach`; 4 `MPI_Irsend` after a handshake that proves the receive is posted: the receiver
/// posts its `MPI_Irecv` and then sends a zero-byte "ready" message, which the sender waits for;
/// 5 `MPI_Mprobe`, `MPI_Imrecv` and `MPI_Wait` (the message handle is `MPI_MESSAGE_NULL` after
/// `MPI_Imrecv`, section 3.8.3, and the status of the `MPI_Wait` carries source, tag and count).
///
/// Not asserted: anything about cancelling a send (section 3.8.4 does not mandate that it
/// succeeds), `MPI_ERROR` (undefined after a single-completion call), and what a library leaves in a
/// request or message handle after a failed call (not defined by the standard).
fn request_lifecycle(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: request_lifecycle: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tag must stay far below the tag upper bound (at least 32767).
    assert!(size <= 100, "request_lifecycle: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let raw = comm.as_raw();
    let int = i32::equivalent_datatype();
    let null_request = ffi::RSMPI_REQUEST_NULL();
    let null_message = ffi::RSMPI_MESSAGE_NULL();
    let tag = |step: i32, src: i32| 3000 + 100 * step + src;
    let payload = |step: i32, src: i32| -> Vec<i32> {
        (0..3).map(|j| step * 100_000 + src * 100 + j).collect()
    };
    let wait = |request: &mut ffi::MPI_Request, what: &str| {
        let rc = unsafe { ffi::MPI_Wait(request, ffi::RSMPI_STATUS_IGNORE()) };
        check(rc, what);
        assert_eq!(*request, null_request, "{what}: the request is completed");
    };

    // Step 1, `MPI_Request_free` of a send whose matching receive is posted by the other rank.
    {
        let sent = payload(1, rank);
        let mut sreq = raw_isend(raw, &sent, next, tag(1, rank));
        assert_ne!(sreq, null_request, "Isend wrote the request");
        let rc = unsafe { ffi::MPI_Request_free(&mut sreq) };
        check(rc, "MPI_Request_free");
        assert_eq!(sreq, null_request, "Request_free sets REQUEST_NULL");
        let mut got = vec![-1i32; 3];
        let mut rreq = raw_irecv(raw, &mut got, prev, tag(1, prev));
        wait(&mut rreq, "MPI_Wait on the receive of the freed send");
        assert_eq!(got, payload(1, prev), "the freed send was delivered");
        // The freed send may still use `sent`: it is released only after every receive is done.
        comm.barrier();
    }

    // Step 2, `MPI_Cancel` of a receive that nobody matches: the tag `tag(2, rank)` is never sent.
    {
        let mut got = vec![-1i32; 3];
        let mut rreq = raw_irecv(raw, &mut got, prev, tag(2, rank));
        let rc = unsafe { ffi::MPI_Cancel(&mut rreq) };
        check(rc, "MPI_Cancel");
        assert_ne!(
            rreq, null_request,
            "Cancel leaves the request to be completed by Wait"
        );
        let mut status = preset_status();
        let rc = unsafe { ffi::MPI_Wait(&mut rreq, &mut status) };
        check(rc, "MPI_Wait on the cancelled receive");
        assert_eq!(rreq, null_request, "Wait frees the cancelled request");
        let mut cancelled: c_int = -1;
        let rc = unsafe { ffi::MPI_Test_cancelled(&status, &mut cancelled) };
        check(rc, "MPI_Test_cancelled");
        assert_eq!(cancelled, 1, "the receive was cancelled");
        assert_eq!(got, vec![-1; 3], "a cancelled receive writes nothing");
        comm.barrier();
    }

    // Step 3, `MPI_Ibsend` into a buffer of exactly `MPI_Pack_size + RSMPI_BSEND_OVERHEAD()` bytes.
    {
        let sent = payload(3, rank);
        let mut packed: c_int = -1;
        let rc = unsafe { ffi::MPI_Pack_size(3, int.as_raw(), raw, &mut packed) };
        check(rc, "MPI_Pack_size");
        // The buffer is exactly what one message needs (section 3.6.1). Nothing asserts the
        // value of the overhead itself: a too small one shows as a library error below.
        // Both terms are small: three ints and a header of at most a few hundred bytes.
        let attached_size = packed + ffi::RSMPI_BSEND_OVERHEAD();
        let mut buffer = vec![0u8; attached_size as usize];
        let rc =
            unsafe { ffi::MPI_Buffer_attach(buffer.as_mut_ptr() as *mut c_void, attached_size) };
        check(rc, "MPI_Buffer_attach");
        let mut got = vec![-1i32; 3];
        let mut rreq = raw_irecv(raw, &mut got, prev, tag(3, prev));
        let mut sreq = null_request;
        let rc = unsafe {
            ffi::MPI_Ibsend(
                sent.as_ptr() as *const c_void,
                3,
                int.as_raw(),
                next,
                tag(3, rank),
                raw,
                &mut sreq,
            )
        };
        check(rc, "MPI_Ibsend");
        assert_ne!(sreq, null_request, "Ibsend wrote the request");
        wait(&mut sreq, "MPI_Wait on the Ibsend");
        wait(&mut rreq, "MPI_Wait on the receive of the Ibsend");
        assert_eq!(got, payload(3, prev), "Ibsend payload");
        let mut detached: *mut c_void = ptr::null_mut();
        let mut detached_size: c_int = -1;
        let rc = unsafe {
            ffi::MPI_Buffer_detach(
                &mut detached as *mut *mut c_void as *mut c_void,
                &mut detached_size,
            )
        };
        check(rc, "MPI_Buffer_detach");
        assert_eq!(
            detached,
            buffer.as_mut_ptr() as *mut c_void,
            "detach returns the attached buffer"
        );
        assert_eq!(detached_size, attached_size, "detach returns its size");
        comm.barrier();
    }

    // Step 4, `MPI_Irsend` only once the receive is known to be posted: every rank posts its
    // receive from `prev`, then tells `prev` so with a zero-byte message, and sends only after
    // it has been told by `next`.
    {
        let sent = payload(4, rank);
        let mut got = vec![-1i32; 3];
        let mut rreq = raw_irecv(raw, &mut got, prev, tag(4, prev));
        let mut ready_sent = raw_isend(raw, &[], prev, tag(6, rank));
        let mut ready_recv = raw_irecv(raw, &mut [], next, tag(6, next));
        wait(&mut ready_recv, "MPI_Wait on the ready message");
        let mut sreq = null_request;
        let rc = unsafe {
            ffi::MPI_Irsend(
                sent.as_ptr() as *const c_void,
                3,
                int.as_raw(),
                next,
                tag(4, rank),
                raw,
                &mut sreq,
            )
        };
        check(rc, "MPI_Irsend");
        assert_ne!(sreq, null_request, "Irsend wrote the request");
        wait(&mut sreq, "MPI_Wait on the Irsend");
        wait(&mut ready_sent, "MPI_Wait on the ready send");
        wait(&mut rreq, "MPI_Wait on the receive of the Irsend");
        assert_eq!(got, payload(4, prev), "Irsend payload");
        comm.barrier();
    }

    // Step 5, `MPI_Mprobe` + `MPI_Imrecv` + `MPI_Wait`.
    {
        let sent = payload(5, rank);
        let mut sreq = raw_isend(raw, &sent, next, tag(5, rank));
        let mut message = null_message;
        let mut probe_status = preset_status();
        let rc =
            unsafe { ffi::MPI_Mprobe(prev, tag(5, prev), raw, &mut message, &mut probe_status) };
        check(rc, "MPI_Mprobe");
        assert_ne!(message, null_message, "Mprobe wrote the message");
        let mut got = vec![-1i32; 3];
        let mut rreq = null_request;
        let rc = unsafe {
            ffi::MPI_Imrecv(
                got.as_mut_ptr() as *mut c_void,
                3,
                int.as_raw(),
                &mut message,
                &mut rreq,
            )
        };
        check(rc, "MPI_Imrecv");
        assert_eq!(message, null_message, "Imrecv frees the message");
        assert_ne!(rreq, null_request, "Imrecv wrote the request");
        let mut status = preset_status();
        let rc = unsafe { ffi::MPI_Wait(&mut rreq, &mut status) };
        check(rc, "MPI_Wait on the Imrecv");
        assert_eq!(rreq, null_request, "Wait frees the Imrecv request");
        assert_eq!(status.MPI_SOURCE, prev, "Imrecv source");
        assert_eq!(status.MPI_TAG, tag(5, prev), "Imrecv tag");
        assert_eq!(Status::from_raw(status).count(int), 3, "Imrecv count");
        assert_eq!(got, payload(5, prev), "Imrecv payload");
        wait(&mut sreq, "MPI_Wait on the send of the Imrecv");
        comm.barrier();
    }
}

/// The persistent point-to-point requests: `MPI_Send_init`, `MPI_Bsend_init`, `MPI_Ssend_init`,
/// `MPI_Rsend_init`, `MPI_Recv_init`, `MPI_Start` and `MPI_Startall`. Raw `ffi`, because the steps
/// look at what the safe layer hides: the request handle after each call. Every message carries
/// the tag `4000 + 1000 * step + 100 * k + src` (`step` is the step number below, 6 for the
/// "ready" messages of step 4; `k` is the request index inside a step, at most 9; `src` the sending
/// rank, at most 99: so at most 10999, far below the tag upper bound of at least 32767), and the
/// values differ per round (every round of the scenario has a number of its own: 0 and 1 in step 1,
/// 2 for the first `MPI_Startall`, then 3, 4, 5 and 6 for steps 2 to 5), per request `k` and per
/// sending rank. Each rank sends to `next` and receives from `prev`.
/// A persistent request reads its send buffer when it is started (MPI-4.1 section 3.9, as for
/// `MPI_Isend`), so the steps change the buffers between rounds.
///
/// Steps: 1 a ring of `MPI_Send_init` and `MPI_Recv_init`, each started with `MPI_Start` and
/// completed with `MPI_Wait` **twice**, with a different payload per round (the request is not
/// `MPI_REQUEST_NULL` after the first `MPI_Wait`: it is inactive and stays allocated, section 3.9;
/// `MPI_Test` on it returns flag 1 and the empty status of section 3.7.3: source `MPI_ANY_SOURCE`,
/// tag `MPI_ANY_TAG`, count 0 and `MPI_Test_cancelled` false, nothing else, `MPI_ERROR` being
/// undefined after a single completion); 2 `MPI_Startall` over the same two requests for a third
/// round, with `count == 0` first (nothing is started), then in step 2 over 18 requests (more than
/// the 16 the backend keeps inline: 9 tags per neighbour), values checked per request; 3
/// `MPI_Ssend_init`; 4 `MPI_Rsend_init` after a handshake that proves the receive is posted
/// (section 3.4: the matching receive must be started before `MPI_Start`); 5 `MPI_Bsend_init` in a
/// buffer of `MPI_Pack_size + RSMPI_BSEND_OVERHEAD()` bytes (section 3.6.1), detached afterwards.
/// Every persistent request is freed with `MPI_Request_free` once it is inactive (section 3.9 says
/// when it may be freed; section 3.7.3 says the handle is `MPI_REQUEST_NULL` afterwards).
///
/// Receives are completed with a bounded loop of `MPI_Test` after the first step, so a start that
/// did not happen fails the step instead of hanging it. No `MPI_Waitall`.
///
/// Not asserted: `MPI_ERROR`, and what a library leaves in a request after a failed call (not
/// defined by the standard).
fn persistent_requests(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: persistent_requests: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tags stay far below the tag upper bound (at least 32767): at most 4000 + 1000 * 6 + 99
    // for the ready messages and 4000 + 1000 * 2 + 100 * 9 + 99 in step 2.
    assert!(size <= 100, "persistent_requests: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let raw = comm.as_raw();
    let int = i32::equivalent_datatype();
    let null_request = ffi::RSMPI_REQUEST_NULL();
    let any_source = ffi::RSMPI_ANY_SOURCE();
    let any_tag = ffi::RSMPI_ANY_TAG();
    let tag = |step: i32, k: i32, src: i32| 4000 + 1000 * step + 100 * k + src;
    // Three values per message, distinct per round (`0..=2` here), request and sender.
    let payload = |round: i32, k: i32, src: i32| -> Vec<i32> {
        (0..3)
            .map(|j| (round + 1) * 1_000_000 + k * 10_000 + src * 100 + j)
            .collect()
    };
    type SendInit = unsafe fn(
        *const c_void,
        c_int,
        ffi::MPI_Datatype,
        c_int,
        c_int,
        ffi::MPI_Comm,
        *mut ffi::MPI_Request,
    ) -> c_int;
    // The send buffer and the receive buffer of a persistent request are the raw pointers the
    // library keeps: the steps write and read them through these pointers only.
    let send_init = |init: SendInit, buf: *const i32, dest: i32, tag: i32, what: &str| {
        let mut request = null_request;
        let rc = unsafe {
            init(
                buf as *const c_void,
                3,
                int.as_raw(),
                dest,
                tag,
                raw,
                &mut request,
            )
        };
        check(rc, what);
        assert_ne!(request, null_request, "{what} wrote the request");
        request
    };
    let recv_init = |buf: *mut i32, source: i32, tag: i32| {
        let mut request = null_request;
        let rc = unsafe {
            ffi::MPI_Recv_init(
                buf as *mut c_void,
                3,
                int.as_raw(),
                source,
                tag,
                raw,
                &mut request,
            )
        };
        check(rc, "MPI_Recv_init");
        assert_ne!(request, null_request, "MPI_Recv_init wrote the request");
        request
    };
    let start = |request: &mut ffi::MPI_Request, what: &str| {
        let rc = unsafe { ffi::MPI_Start(request) };
        check(rc, what);
        assert_ne!(
            *request, null_request,
            "{what}: an active request is not null"
        );
    };
    let startall = |requests: &mut [ffi::MPI_Request], what: &str| {
        let rc = unsafe { ffi::MPI_Startall(requests.len() as c_int, requests.as_mut_ptr()) };
        check(rc, what);
        assert!(
            requests.iter().all(|r| *r != null_request),
            "{what}: active requests are not null"
        );
    };
    // Complete a started persistent request: it becomes inactive and stays allocated (section 3.9).
    let wait = |request: &mut ffi::MPI_Request, what: &str| {
        let rc = unsafe { ffi::MPI_Wait(request, ffi::RSMPI_STATUS_IGNORE()) };
        check(rc, what);
        assert_ne!(
            *request, null_request,
            "{what}: a persistent request stays allocated"
        );
    };
    // The same with a limit, for a receive whose message may never come when a start is broken.
    let wait_bounded = |request: &mut ffi::MPI_Request, what: &str| {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let mut flag: c_int = 0;
            let rc = unsafe { ffi::MPI_Test(request, &mut flag, ffi::RSMPI_STATUS_IGNORE()) };
            check(rc, what);
            if flag != 0 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{what}: not complete after 20 s (a request was not started?)"
            );
            std::hint::spin_loop();
        }
        assert_ne!(
            *request, null_request,
            "{what}: a persistent request stays allocated"
        );
    };
    let free = |request: &mut ffi::MPI_Request, what: &str| {
        let rc = unsafe { ffi::MPI_Request_free(request) };
        check(rc, what);
        assert_eq!(
            *request, null_request,
            "{what}: Request_free sets REQUEST_NULL"
        );
    };
    let write = |buf: *mut i32, values: &[i32]| {
        for (j, v) in values.iter().enumerate() {
            unsafe { buf.add(j).write(*v) };
        }
    };
    let read =
        |buf: *const i32| -> Vec<i32> { (0..3).map(|j| unsafe { buf.add(j).read() }).collect() };
    let mut send_buf = vec![0i32; 3];
    let mut recv_buf = vec![-1i32; 3];
    let (sp, rp) = (send_buf.as_mut_ptr(), recv_buf.as_mut_ptr());

    // Step 1, the ring started twice with `MPI_Start`.
    let mut sreq = send_init(
        ffi::MPI_Send_init,
        sp,
        next,
        tag(1, 0, rank),
        "MPI_Send_init",
    );
    let mut rreq = recv_init(rp, prev, tag(1, 0, prev));
    for round in 0..2 {
        // The request reads the send buffer at the start, so a changed buffer is a new message.
        write(sp, &payload(round, 0, rank));
        write(rp, &[-1; 3]);
        start(&mut rreq, "MPI_Start of the receive");
        start(&mut sreq, "MPI_Start of the send");
        wait(&mut sreq, "MPI_Wait on the persistent send");
        wait(&mut rreq, "MPI_Wait on the persistent receive");
        assert_eq!(
            read(rp),
            payload(round, 0, prev),
            "ring payload, round {round}"
        );
    }
    // `MPI_Test` on an inactive persistent request: flag 1 and the empty status (section 3.7.3).
    for (request, what) in [(&mut sreq, "send"), (&mut rreq, "receive")] {
        let mut flag: c_int = 0;
        let mut status = preset_status();
        let rc = unsafe { ffi::MPI_Test(request, &mut flag, &mut status) };
        check(rc, "MPI_Test on an inactive request");
        assert_eq!(flag, 1, "MPI_Test on the inactive {what}: flag");
        assert_eq!(
            status.MPI_SOURCE, any_source,
            "empty status source ({what})"
        );
        assert_eq!(status.MPI_TAG, any_tag, "empty status tag ({what})");
        assert_eq!(
            Status::from_raw(status).count(int),
            0,
            "empty status count ({what})"
        );
        let mut cancelled: c_int = -1;
        let rc = unsafe { ffi::MPI_Test_cancelled(&status, &mut cancelled) };
        check(rc, "MPI_Test_cancelled");
        assert_eq!(cancelled, 0, "empty status is not cancelled ({what})");
        assert_ne!(
            *request, null_request,
            "MPI_Test keeps the inactive request ({what})"
        );
    }
    comm.barrier();

    // Step 2a, `MPI_Startall` over the ring's two requests for a third round. The receive comes
    // first, so a start that skips the last element leaves a receive unmatched.
    {
        let mut both = [rreq, sreq];
        let rc = unsafe { ffi::MPI_Startall(0, both.as_mut_ptr()) };
        check(rc, "MPI_Startall of no request");
        assert_eq!(
            both,
            [rreq, sreq],
            "Startall of no request leaves the handles"
        );
        write(sp, &payload(2, 0, rank));
        write(rp, &[-1; 3]);
        startall(&mut both, "MPI_Startall of the ring");
        assert_eq!(both, [rreq, sreq], "Startall keeps the handles");
        wait(&mut sreq, "MPI_Wait on the send of the Startall");
        wait_bounded(&mut rreq, "MPI_Test on the receive of the Startall");
        assert_eq!(read(rp), payload(2, 0, prev), "Startall payload");
    }
    // Step 2b, `MPI_Startall` over 18 requests: 9 tags to `next` and 9 from `prev`.
    {
        const K: usize = 9;
        let mut sbufs: Vec<Vec<i32>> = (0..K).map(|k| payload(3, 1 + k as i32, rank)).collect();
        let mut rbufs: Vec<Vec<i32>> = vec![vec![-1; 3]; K];
        let mut requests: Vec<ffi::MPI_Request> = Vec::new();
        for (k, buf) in rbufs.iter_mut().enumerate() {
            requests.push(recv_init(
                buf.as_mut_ptr(),
                prev,
                tag(2, 1 + k as i32, prev),
            ));
        }
        for (k, buf) in sbufs.iter_mut().enumerate() {
            requests.push(send_init(
                ffi::MPI_Send_init,
                buf.as_mut_ptr(),
                next,
                tag(2, 1 + k as i32, rank),
                "MPI_Send_init",
            ));
        }
        let before = requests.clone();
        assert!(requests.len() > 16, "more requests than the inline buffer");
        startall(&mut requests, "MPI_Startall of 18 requests");
        assert_eq!(requests, before, "Startall keeps the handles");
        let (recvs, sends) = requests.split_at_mut(K);
        for request in recvs.iter_mut() {
            wait_bounded(request, "MPI_Test on a receive of the long Startall");
        }
        for request in sends.iter_mut() {
            wait(request, "MPI_Wait on a send of the long Startall");
        }
        for (k, got) in rbufs.iter().enumerate() {
            assert_eq!(
                *got,
                payload(3, 1 + k as i32, prev),
                "long Startall payload, request {k}"
            );
        }
        for request in requests.iter_mut() {
            free(request, "MPI_Request_free of the long Startall");
        }
    }
    // Step 1's requests are inactive now: free them.
    free(&mut sreq, "MPI_Request_free of the ring send");
    free(&mut rreq, "MPI_Request_free of the ring receive");
    comm.barrier();

    // Step 3, `MPI_Ssend_init`: the send completes once the receive is started, and every rank
    // starts its receive before it waits for anything.
    {
        write(sp, &payload(4, 0, rank));
        write(rp, &[-1; 3]);
        let mut sreq = send_init(
            ffi::MPI_Ssend_init,
            sp,
            next,
            tag(3, 0, rank),
            "MPI_Ssend_init",
        );
        let mut rreq = recv_init(rp, prev, tag(3, 0, prev));
        start(&mut rreq, "MPI_Start of the receive of the Ssend");
        start(&mut sreq, "MPI_Start of the Ssend");
        wait_bounded(&mut rreq, "MPI_Test on the receive of the Ssend");
        wait(&mut sreq, "MPI_Wait on the Ssend");
        assert_eq!(read(rp), payload(4, 0, prev), "Ssend payload");
        free(&mut sreq, "MPI_Request_free of the Ssend send");
        free(&mut rreq, "MPI_Request_free of the Ssend receive");
        comm.barrier();
    }

    // Step 4, `MPI_Rsend_init` only once the receive is known to be posted: every rank starts its
    // receive from `prev`, then tells `prev` so with a zero-byte message, and starts the ready send
    // only after it has been told by `next`.
    {
        write(sp, &payload(5, 0, rank));
        write(rp, &[-1; 3]);
        let mut sreq = send_init(
            ffi::MPI_Rsend_init,
            sp,
            next,
            tag(4, 0, rank),
            "MPI_Rsend_init",
        );
        let mut rreq = recv_init(rp, prev, tag(4, 0, prev));
        start(&mut rreq, "MPI_Start of the receive of the Rsend");
        let mut ready_sent = raw_isend(raw, &[], prev, tag(6, 0, rank));
        let mut ready_recv = raw_irecv(raw, &mut [], next, tag(6, 0, next));
        let rc = unsafe { ffi::MPI_Wait(&mut ready_recv, ffi::RSMPI_STATUS_IGNORE()) };
        check(rc, "MPI_Wait on the ready message");
        start(&mut sreq, "MPI_Start of the Rsend");
        wait(&mut sreq, "MPI_Wait on the Rsend");
        let rc = unsafe { ffi::MPI_Wait(&mut ready_sent, ffi::RSMPI_STATUS_IGNORE()) };
        check(rc, "MPI_Wait on the ready send");
        wait_bounded(&mut rreq, "MPI_Test on the receive of the Rsend");
        assert_eq!(read(rp), payload(5, 0, prev), "Rsend payload");
        free(&mut sreq, "MPI_Request_free of the Rsend send");
        free(&mut rreq, "MPI_Request_free of the Rsend receive");
        comm.barrier();
    }

    // Step 5, `MPI_Bsend_init` into a buffer of exactly `MPI_Pack_size + RSMPI_BSEND_OVERHEAD()`.
    {
        let mut packed: c_int = -1;
        let rc = unsafe { ffi::MPI_Pack_size(3, int.as_raw(), raw, &mut packed) };
        check(rc, "MPI_Pack_size");
        let attached_size = packed + ffi::RSMPI_BSEND_OVERHEAD();
        let mut buffer = vec![0u8; attached_size as usize];
        let rc =
            unsafe { ffi::MPI_Buffer_attach(buffer.as_mut_ptr() as *mut c_void, attached_size) };
        check(rc, "MPI_Buffer_attach");
        write(sp, &payload(6, 0, rank));
        write(rp, &[-1; 3]);
        let mut sreq = send_init(
            ffi::MPI_Bsend_init,
            sp,
            next,
            tag(5, 0, rank),
            "MPI_Bsend_init",
        );
        let mut rreq = recv_init(rp, prev, tag(5, 0, prev));
        start(&mut rreq, "MPI_Start of the receive of the Bsend");
        start(&mut sreq, "MPI_Start of the Bsend");
        wait(&mut sreq, "MPI_Wait on the Bsend");
        wait_bounded(&mut rreq, "MPI_Test on the receive of the Bsend");
        assert_eq!(read(rp), payload(6, 0, prev), "Bsend payload");
        free(&mut sreq, "MPI_Request_free of the Bsend send");
        free(&mut rreq, "MPI_Request_free of the Bsend receive");
        let mut detached: *mut c_void = ptr::null_mut();
        let mut detached_size: c_int = -1;
        let rc = unsafe {
            ffi::MPI_Buffer_detach(
                &mut detached as *mut *mut c_void as *mut c_void,
                &mut detached_size,
            )
        };
        check(rc, "MPI_Buffer_detach");
        assert_eq!(
            detached,
            buffer.as_mut_ptr() as *mut c_void,
            "detach returns the attached buffer"
        );
        assert_eq!(detached_size, attached_size, "detach returns its size");
        comm.barrier();
    }
}

/// The status arrays and the request arrays: `MPI_Waitall`, `MPI_Testall`, `MPI_Waitsome`,
/// `MPI_Testsome`, `MPI_Waitany`, `MPI_Testany` and `MPI_STATUSES_IGNORE`.
///
/// Raw `ffi`, because the steps check what the safe layer hides: pre-set status fields, the
/// `MPI_ERROR` field, the compact placement of the `*some` statuses and the sentinel. Rank `r`
/// sends the message `k` of the call `s` (a number of its own per call) to `next` with the tag
/// `1000 * (s + 1) + 10 * r + k` and `k + 1` values, so the source, tag, count and payload of every element differ. Every receive
/// is posted with its **specific** tag: messages of one source in one communicator are
/// non-overtaking only when they match the same receive, so a receive with `MPI_ANY_TAG` could
/// take any of them and the element-wise checks would no longer be determined.
///
/// Steps: 1 `Waitall`, 2 `Testall`, 3 `Waitsome` and `Testsome` (the first round is determined
/// by sending only message 2), 4 `Waitany` and `Testany`, 5 `Waitall` with `MPI_STATUSES_IGNORE`,
/// 6 `Testall` with a truncated receive (a completion with `MPI_ERR_IN_STATUS`), 7 `Waitall` over
/// more requests than the 16 the backend keeps inline.
///
/// `MPI_ERROR` is asserted only where the standard defines it (MPI-4.1 section 3.2.5): it is
/// updated if and only if the call returns `MPI_ERR_IN_STATUS`, so under a successful call the
/// pre-set value must survive (steps 1 to 4) and under `MPI_ERR_IN_STATUS` it holds the
/// per-request code (step 6).
fn status_arrays(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: status_arrays: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tag must stay far below the tag upper bound (at least 32767).
    assert!(size <= 100, "status_arrays: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let tag = |step: i32, src: i32, k: i32| 1000 * (step + 1) + 10 * src + k;
    let payload = |step: i32, src: i32, k: i32| -> Vec<i32> {
        (0..=k)
            .map(|j| step * 1_000_000 + (k + 1) * 100_000 + src * 100 + j)
            .collect()
    };
    let int = i32::equivalent_datatype();
    let comm_raw = comm.as_raw();
    let null_request = ffi::RSMPI_REQUEST_NULL();
    let undefined = ffi::RSMPI_UNDEFINED();
    let count_of = |status: &ffi::MPI_Status| Status::from_raw(*status).count(int);
    let recv_buffers = || -> Vec<Vec<i32>> { (0..3).map(|k| vec![0i32; k + 1]).collect() };
    // Post the receives of message `0..3` of `step` from `prev`, specific tags.
    let post_receives = |step: i32, bufs: &mut Vec<Vec<i32>>| -> Vec<ffi::MPI_Request> {
        (0..3)
            .map(|k| raw_irecv(comm_raw, &mut bufs[k as usize], prev, tag(step, prev, k)))
            .collect()
    };
    // Send message `k` of the call `step` to `next`.
    let send_one = |sends: &mut Sends, step: i32, k: i32| {
        sends.push(payload(step, rank, k), next, tag(step, rank, k));
    };
    // The element checks shared by the steps: message `k` of `step` from `prev` was received.
    let check_element = |what: &str, step: i32, k: i32, status: &ffi::MPI_Status, got: &[i32]| {
        assert_eq!(status.MPI_SOURCE, prev, "{what}: source of message {k}");
        assert_eq!(
            status.MPI_TAG,
            tag(step, prev, k),
            "{what}: tag of message {k}"
        );
        assert_eq!(count_of(status), k + 1, "{what}: count of message {k}");
        assert_eq!(
            got,
            &payload(step, prev, k)[..],
            "{what}: payload of message {k}"
        );
    };

    // Step 1, `MPI_Waitall` on three pre-set statuses.
    {
        let mut bufs = recv_buffers();
        let mut rreqs = post_receives(1, &mut bufs);
        let mut sends = Sends::new(comm_raw);
        (0..3).for_each(|k| send_one(&mut sends, 1, k));
        let mut statuses = [preset_status(); 3];
        let rc = unsafe { ffi::MPI_Waitall(3, rreqs.as_mut_ptr(), statuses.as_mut_ptr()) };
        check(rc, "MPI_Waitall");
        for k in 0..3 {
            check_element("Waitall", 1, k, &statuses[k as usize], &bufs[k as usize]);
            // Under `rc == 0` the field is not updated (MPI-4.1 section 3.2.5).
            assert_eq!(
                statuses[k as usize].MPI_ERROR, -12345,
                "Waitall leaves MPI_ERROR of element {k}"
            );
            assert_eq!(rreqs[k as usize], null_request, "Waitall frees request {k}");
        }
        sends.wait();
    }
    comm.barrier();

    // Step 2, `MPI_Testall`: nothing was sent yet at the first poll, so it must report no
    // completion and leave the pre-set statuses and the requests alone; once it does complete,
    // the same element checks as step 1.
    {
        let mut bufs = recv_buffers();
        let mut rreqs = post_receives(2, &mut bufs);
        let mut sends = Sends::new(comm_raw);
        let statuses = loop {
            let mut statuses = [preset_status(); 3];
            let mut flag: Count = -1;
            let rc = unsafe {
                ffi::MPI_Testall(3, rreqs.as_mut_ptr(), &mut flag, statuses.as_mut_ptr())
            };
            check(rc, "MPI_Testall");
            if flag != 0 {
                break statuses;
            }
            assert!(
                statuses.iter().all(is_preset),
                "Testall without completion leaves the statuses"
            );
            assert!(
                rreqs.iter().all(|r| *r != null_request),
                "Testall without completion keeps the requests"
            );
            if sends.requests.is_empty() {
                // Nobody has sent before this barrier.
                comm.barrier();
                (0..3).for_each(|k| send_one(&mut sends, 2, k));
            }
        };
        assert!(
            !sends.requests.is_empty(),
            "the first Testall ran before any send"
        );
        for k in 0..3 {
            check_element("Testall", 2, k, &statuses[k as usize], &bufs[k as usize]);
            assert_eq!(
                statuses[k as usize].MPI_ERROR, -12345,
                "Testall leaves MPI_ERROR of element {k}"
            );
            assert_eq!(rreqs[k as usize], null_request, "Testall frees request {k}");
        }
        sends.wait();
    }
    comm.barrier();

    // Step 3, `MPI_Waitsome` and `MPI_Testsome`. The first round is determined: only message 2
    // is sent before the receiver has completed it, so the first completion round is exactly
    // `{2}`, and its status is in the **first** location of the array (MPI-4.1 section 3.7.5),
    // not at index 2. Later rounds vary per library (one round of two or two of one), so they
    // are only checked to complete every remaining index once with the right status.
    for (step, use_test) in [(3, false), (4, true)] {
        let what = if use_test { "Testsome" } else { "Waitsome" };
        let mut bufs = recv_buffers();
        let mut rreqs = post_receives(step, &mut bufs);
        let mut sends = Sends::new(comm_raw);
        send_one(&mut sends, step, 2);
        let mut done = [false; 3];
        let mut round = 0;
        while !done.iter().all(|d| *d) {
            let mut statuses = [preset_status(); 3];
            let mut outcount: Count = -1;
            let mut indices: [Count; 3] = [-1; 3];
            let rc = unsafe {
                if use_test {
                    ffi::MPI_Testsome(
                        3,
                        rreqs.as_mut_ptr(),
                        &mut outcount,
                        indices.as_mut_ptr(),
                        statuses.as_mut_ptr(),
                    )
                } else {
                    ffi::MPI_Waitsome(
                        3,
                        rreqs.as_mut_ptr(),
                        &mut outcount,
                        indices.as_mut_ptr(),
                        statuses.as_mut_ptr(),
                    )
                }
            };
            check(rc, what);
            assert_ne!(outcount, undefined, "{what}: active requests remain");
            assert!((0..=3).contains(&outcount), "{what}: outcount {outcount}");
            let outcount = outcount as usize;
            if outcount == 0 {
                // Only `Testsome` may report nothing done (`Waitsome` blocks): leave the
                // statuses alone and poll again.
                assert!(use_test, "{what} returned no completion");
                assert!(statuses.iter().all(is_preset), "{what} without completion");
                continue;
            }
            if round == 0 {
                assert_eq!(outcount, 1, "{what}: first round completes one request");
                assert_eq!(indices[0], 2, "{what}: first round completes message 2");
                // The statuses past `outcount` keep what they had.
                assert!(
                    statuses[1..].iter().all(is_preset),
                    "{what}: statuses past outcount untouched"
                );
                assert_eq!(count_of(&statuses[1]), 0, "{what}: raw bytes past outcount");
                assert_eq!(count_of(&statuses[2]), 0, "{what}: raw bytes past outcount");
            }
            // Only `indices[..outcount]` and `statuses[..outcount]` are defined.
            for j in 0..outcount {
                let k = indices[j];
                assert!((0..3).contains(&k), "{what}: index {k}");
                assert!(!done[k as usize], "{what}: index {k} completed twice");
                done[k as usize] = true;
                check_element(what, step, k, &statuses[j], &bufs[k as usize]);
                assert_eq!(statuses[j].MPI_ERROR, -12345, "{what} leaves MPI_ERROR");
                assert_eq!(rreqs[k as usize], null_request, "{what} frees request {k}");
            }
            if round == 0 {
                // Release messages 0 and 1: the zero-byte exchange tells `prev` that this rank
                // finished its first round, and waits for `next` to say the same.
                let (mut token, mut token_in) = (0u8, 0u8);
                let rc = unsafe {
                    ffi::MPI_Sendrecv(
                        &mut token as *mut u8 as *const c_void,
                        0,
                        u8::equivalent_datatype().as_raw(),
                        prev,
                        999,
                        &mut token_in as *mut u8 as *mut c_void,
                        0,
                        u8::equivalent_datatype().as_raw(),
                        next,
                        999,
                        comm_raw,
                        ffi::RSMPI_STATUS_IGNORE(),
                    )
                };
                check(rc, "MPI_Sendrecv handshake");
                send_one(&mut sends, step, 0);
                send_one(&mut sends, step, 1);
            }
            round += 1;
        }
        sends.wait();
        comm.barrier();
    }

    // Step 4, `MPI_Waitany` and `MPI_Testany`, one status each.
    for (step, use_test) in [(5, false), (6, true)] {
        let what = if use_test { "Testany" } else { "Waitany" };
        let mut bufs = recv_buffers();
        let mut rreqs = post_receives(step, &mut bufs);
        let mut sends = Sends::new(comm_raw);
        (0..3).for_each(|k| send_one(&mut sends, step, k));
        let mut done = [false; 3];
        for _ in 0..3 {
            let (index, status) = loop {
                let mut status = preset_status();
                let mut index: Count = -1;
                let mut flag: Count = 1;
                let rc = unsafe {
                    if use_test {
                        ffi::MPI_Testany(3, rreqs.as_mut_ptr(), &mut index, &mut flag, &mut status)
                    } else {
                        ffi::MPI_Waitany(3, rreqs.as_mut_ptr(), &mut index, &mut status)
                    }
                };
                check(rc, what);
                if flag != 0 {
                    break (index, status);
                }
                assert!(is_preset(&status), "{what} without completion");
            };
            assert!((0..3).contains(&index), "{what}: index {index}");
            assert!(!done[index as usize], "{what}: index {index} twice");
            done[index as usize] = true;
            check_element(what, step, index, &status, &bufs[index as usize]);
            assert_eq!(
                rreqs[index as usize], null_request,
                "{what} frees request {index}"
            );
        }
        if !use_test {
            // No active request left: the index is `MPI_UNDEFINED` and the status is empty.
            let mut status = preset_status();
            let mut index: Count = -1;
            let rc = unsafe { ffi::MPI_Waitany(3, rreqs.as_mut_ptr(), &mut index, &mut status) };
            check(rc, "MPI_Waitany on null requests");
            assert_eq!(index, undefined, "Waitany over null requests: index");
            assert_eq!(
                status.MPI_SOURCE,
                ffi::RSMPI_ANY_SOURCE(),
                "empty status source"
            );
            assert_eq!(status.MPI_TAG, ffi::RSMPI_ANY_TAG(), "empty status tag");
            assert_eq!(count_of(&status), 0, "empty status count");
        }
        sends.wait();
        comm.barrier();
    }

    // Step 5, `MPI_Waitall` with `MPI_STATUSES_IGNORE`: the call succeeds, the payloads arrive and
    // the requests are null.
    {
        let mut bufs = recv_buffers();
        let mut rreqs = post_receives(7, &mut bufs);
        let mut sends = Sends::new(comm_raw);
        (0..3).for_each(|k| send_one(&mut sends, 7, k));
        let rc = unsafe { ffi::MPI_Waitall(3, rreqs.as_mut_ptr(), ffi::RSMPI_STATUSES_IGNORE()) };
        check(rc, "MPI_Waitall with STATUSES_IGNORE");
        for k in 0..3 {
            assert_eq!(
                bufs[k as usize],
                payload(7, prev, k),
                "STATUSES_IGNORE payload {k}"
            );
            assert_eq!(
                rreqs[k as usize], null_request,
                "STATUSES_IGNORE request {k}"
            );
        }
        sends.wait();
    }
    comm.barrier();

    // Step 6, `MPI_Testall([fits, truncated])` under `MPI_ERRORS_RETURN` on a duplicate (freed on
    // return) and on `MPI_COMM_WORLD` and `MPI_COMM_SELF` (restored on return and on unwind), so no
    // other scenario sees a non-fatal handler. An overflowing receive is erroneous and
    // the standard mandates no behaviour for it (MPI-4.1 section 3.2.4), so this step rests on
    // the measurement of the CI libraries: `rc` is of the class `MPI_ERR_IN_STATUS`, the
    // `MPI_ERROR` of the first status is `MPI_SUCCESS` and that of the second is of the class
    // `MPI_ERR_TRUNCATE`. Classes are compared through `MPI_Error_class`, never raw values, which
    // differ per family. No request state is asserted.
    //
    // The call is `MPI_Testall` in a polling loop, not `MPI_Waitall`. The Open MPI of the older
    // image never returns from an `MPI_Waitall` that finds a request already completed with an
    // error (here the truncated receive), when the thread level is above `MPI_THREAD_SINGLE`
    // (these scenarios ask for `MPI_THREAD_FUNNELED`): its `failed > 0` path skips the wait and
    // then spins in `WAIT_SYNC_RELEASE` (`ompi/request/req_wait.c` L225 and L371 at tag `v4.1.6`;
    // upstream marks the sync signalled before that jump in later releases). A plain C program
    // hangs the same way on that lane, so the wrapper is not the cause. `MPI_Testall` uses no
    // wait object and never hung. So the `MPI_ERR_IN_STATUS` path of `MPI_Waitall` is not run
    // by any scenario.
    with_errors_return_dup(comm, |dup_raw| {
        let ok_tag = tag(8, prev, 0);
        let bad_tag = tag(8, prev, 1);
        let mut fits = vec![0i32; 2];
        let mut small = vec![0i32; 1];
        let mut rreqs = [
            raw_irecv(dup_raw, &mut fits, prev, ok_tag),
            raw_irecv(dup_raw, &mut small, prev, bad_tag),
        ];
        let mut sends = Sends::new(dup_raw);
        sends.push(vec![7, 8], next, tag(8, rank, 0));
        sends.push(vec![1, 2, 3], next, tag(8, rank, 1));
        let mut statuses = [preset_status(); 2];
        // A completion with an error ends the loop even if a library reports `flag == 0` with it.
        let rc = loop {
            let mut flag: Count = -1;
            let rc = unsafe {
                ffi::MPI_Testall(2, rreqs.as_mut_ptr(), &mut flag, statuses.as_mut_ptr())
            };
            if flag != 0 || rc != ffi::RSMPI_SUCCESS() {
                break rc;
            }
        };
        assert_ne!(rc, ffi::RSMPI_SUCCESS(), "Testall with a truncated receive");
        assert_eq!(
            error_class(rc),
            ffi::RSMPI_ERR_IN_STATUS(),
            "Testall class of rc"
        );
        assert_eq!(fits, [7, 8], "the receive that fits");
        assert_eq!(statuses[0].MPI_SOURCE, prev, "ok element source");
        assert_eq!(statuses[0].MPI_TAG, ok_tag, "ok element tag");
        assert_eq!(
            statuses[0].MPI_ERROR,
            ffi::RSMPI_SUCCESS(),
            "ok element MPI_ERROR"
        );
        assert_ne!(
            statuses[1].MPI_ERROR,
            ffi::RSMPI_SUCCESS(),
            "truncated element MPI_ERROR"
        );
        assert_eq!(
            error_class(statuses[1].MPI_ERROR),
            ffi::RSMPI_ERR_TRUNCATE(),
            "class of the truncated element's MPI_ERROR"
        );
        sends.wait();
    });
    comm.barrier();

    // Step 7, `MPI_Waitall` over more requests than the 16 the backend keeps inline (`Scratch` in
    // `functions.rs`: 16 requests, and 16 statuses of 32 bytes each, so the count decides, not the
    // family's status size): the status copy takes the heap path on every library, and the
    // request narrowing too on MPICH. One `i32` per message, a tag of its own per message.
    {
        const MANY: usize = 20;
        // Every message of a source has a tag of its own, 20000 + k.
        let many_tag = |k: usize| 20_000 + k as i32;
        let mut bufs: Vec<[i32; 1]> = vec![[0]; MANY];
        let mut rreqs: Vec<_> = bufs
            .iter_mut()
            .enumerate()
            .map(|(k, buf)| raw_irecv(comm_raw, buf, prev, many_tag(k)))
            .collect();
        let mut sends = Sends::new(comm_raw);
        for k in 0..MANY {
            sends.push(vec![9_000_000 + rank * 100 + k as i32], next, many_tag(k));
        }
        let mut statuses = vec![preset_status(); MANY];
        let rc =
            unsafe { ffi::MPI_Waitall(MANY as Count, rreqs.as_mut_ptr(), statuses.as_mut_ptr()) };
        check(rc, "MPI_Waitall over many requests");
        for k in 0..MANY {
            assert_eq!(statuses[k].MPI_SOURCE, prev, "many: source {k}");
            assert_eq!(statuses[k].MPI_TAG, many_tag(k), "many: tag {k}");
            assert_eq!(count_of(&statuses[k]), 1, "many: count {k}");
            assert_eq!(
                bufs[k][0],
                9_000_000 + prev * 100 + k as i32,
                "many: payload {k}"
            );
            assert_eq!(statuses[k].MPI_ERROR, -12345, "many: MPI_ERROR {k}");
            assert_eq!(rreqs[k], null_request, "many: request {k}");
        }
        sends.wait();
    }
    comm.barrier();

    // Step 8, `RequestCollection::{wait_some, test_some, wait_any, test_any}` when MPI returns
    // `MPI_UNDEFINED`: both on an empty collection and after every request has completed.
    {
        mpi::request::multiple_scope::<_, _, [i32; 1]>(0, |_scope, coll| {
            let mut done = Vec::new();
            coll.wait_some(&mut done);
            assert!(done.is_empty(), "empty RequestCollection::wait_some");
            coll.test_some(&mut done);
            assert!(done.is_empty(), "empty RequestCollection::test_some");
            assert!(
                coll.wait_any().is_none(),
                "empty RequestCollection::wait_any"
            );
            assert!(
                coll.test_any().is_none(),
                "empty RequestCollection::test_any"
            );
        });

        let expected = [700 + rank];
        let mut recv_buf = [0i32; 1];
        const SELF_TAG: mpi::Tag = 30_000;
        mpi::request::multiple_scope(1, |scope, coll| {
            coll.add(comm.this_process().immediate_receive_into_with_tag(
                scope,
                &mut recv_buf,
                SELF_TAG,
            ));
            comm.this_process().send_with_tag(&expected, SELF_TAG);
            let mut done = Vec::new();
            coll.wait_some(&mut done);
            assert_eq!(
                done.len(),
                1,
                "exhausted RequestCollection: first wait_some"
            );
            assert_eq!(done[0].0, 0, "exhausted RequestCollection: index");
            assert_eq!(
                done[0].1.source_rank(),
                rank,
                "exhausted RequestCollection: source"
            );
            assert_eq!(
                done[0].1.tag(),
                SELF_TAG,
                "exhausted RequestCollection: tag"
            );
            assert_eq!(*done[0].2, expected, "exhausted RequestCollection: payload");
            assert_eq!(
                coll.incomplete(),
                0,
                "exhausted RequestCollection: incomplete"
            );

            // `done` still holds the previous completion: `wait_some` and `test_some` must clear
            // it and return empty when MPI returns `MPI_UNDEFINED`.
            coll.wait_some(&mut done);
            assert!(done.is_empty(), "exhausted RequestCollection::wait_some");
            coll.test_some(&mut done);
            assert!(done.is_empty(), "exhausted RequestCollection::test_some");
            assert!(
                coll.wait_any().is_none(),
                "exhausted RequestCollection::wait_any"
            );
            assert!(
                coll.test_any().is_none(),
                "exhausted RequestCollection::test_any"
            );
        });
    }
}

/// `MPI_Status_set_elements`, `_set_elements_x` and `_set_cancelled` (the generated `sr` kind),
/// on a status that a real `MPI_Recv` filled. MPI-4.1 section 13.3 (Associating Information
/// with Status) defines them: after `MPI_Status_set_elements(status, datatype, count)`
/// a call to `MPI_Get_elements` returns `count` (and `MPI_Get_count` a compatible value, which
/// for the same predefined datatype is `count`); the `_x` form is the same for
/// `MPI_Get_elements_x`; after `MPI_Status_set_cancelled(status, flag)` `MPI_Test_cancelled`
/// returns `flag`. The calls define no source, tag or error, so the neutral `MPI_SOURCE` and
/// `MPI_TAG` must stay as they were. Rank `r` sends `3` values with the tag `1000 + 10 * r` to
/// its successor.
///
/// Step 1 sets five elements, which differ from the three received and from the later values.
/// Step 2 sets `2^31 + 3` bytes, which does not fit in a `c_int`; on MPICH the count then
/// crosses into the high bits of the status word that also holds the cancelled flag
/// (`count_hi_and_cancelled`). Step 3 sets the cancelled flag and clears it. Step 4 makes the
/// same calls on a zeroed status whose public fields the caller set to `-12345`: a setter
/// leaves them alone, which a read-back of the library's bytes (the `s` kind) would not.
///
/// `MPI_ERROR` is never asserted (undefined after a single-completion call, MPI-4.1 section
/// 3.7.3).
fn status_set(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: status_set: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // The tag must stay far below the tag upper bound (at least 32767).
    assert!(size <= 100, "status_set: at most 100 ranks");
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let tag = |src: i32| 1000 + 10 * src;
    let int = i32::equivalent_datatype().as_raw();
    let byte = ffi::RSMPI_BYTE();
    // Rank 0 sends first and receives last, every other rank receives first, so every blocking
    // send has a receiver on its way, as the standard needs.
    let sent = [rank, 10 * rank + 1, 10 * rank + 2];
    let send = || {
        comm.process_at_rank(next)
            .send_with_tag(&sent[..], tag(rank))
    };
    if rank == 0 {
        send();
    }
    let mut got = [-1i32; 3];
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_Recv(
                got.as_mut_ptr() as *mut c_void,
                3,
                int,
                prev,
                tag(prev),
                comm.as_raw(),
                &mut status,
            )
        },
        "MPI_Recv",
    );
    if rank != 0 {
        send();
    }
    assert_eq!(got, [prev, 10 * prev + 1, 10 * prev + 2], "payload");
    assert_eq!(status.MPI_SOURCE, prev, "Recv source");
    assert_eq!(status.MPI_TAG, tag(prev), "Recv tag");
    let received = |status: &ffi::MPI_Status, what: &str| {
        assert_eq!(status.MPI_SOURCE, prev, "{what}: source untouched");
        assert_eq!(status.MPI_TAG, tag(prev), "{what}: tag untouched");
    };
    let count_and_elements = |status: &ffi::MPI_Status| -> (c_int, c_int) {
        let (mut count, mut elements): (c_int, c_int) = (-1, -1);
        check(
            unsafe { ffi::MPI_Get_count(status, int, &mut count) },
            "MPI_Get_count",
        );
        check(
            unsafe { ffi::MPI_Get_elements(status, int, &mut elements) },
            "MPI_Get_elements",
        );
        (count, elements)
    };
    let cancelled = |status: &ffi::MPI_Status| -> bool {
        let mut flag: c_int = -1;
        check(
            unsafe { ffi::MPI_Test_cancelled(status, &mut flag) },
            "MPI_Test_cancelled",
        );
        flag != 0
    };
    assert_eq!(count_and_elements(&status), (3, 3), "received count");
    assert!(!cancelled(&status), "received status is not cancelled");

    // 1. Five `i32` elements.
    check(
        unsafe { ffi::MPI_Status_set_elements(&mut status, int, 5) },
        "MPI_Status_set_elements",
    );
    assert_eq!(count_and_elements(&status), (5, 5), "set_elements");
    received(&status, "set_elements");

    // 2. `2^31 + 3` bytes, computed in 64 bits: more than `c_int` holds.
    let big: ffi::MPI_Count = (1 << 31) + 3;
    assert!(
        big > ffi::MPI_Count::from(c_int::MAX),
        "count exceeds c_int"
    );
    check(
        unsafe { ffi::MPI_Status_set_elements_x(&mut status, byte, big) },
        "MPI_Status_set_elements_x",
    );
    let mut elements_x: ffi::MPI_Count = -1;
    check(
        unsafe { ffi::MPI_Get_elements_x(&status, byte, &mut elements_x) },
        "MPI_Get_elements_x",
    );
    assert_eq!(elements_x, big, "set_elements_x");
    received(&status, "set_elements_x");

    // 3. The cancelled flag, set and cleared.
    check(
        unsafe { ffi::MPI_Status_set_cancelled(&mut status, 1) },
        "MPI_Status_set_cancelled (1)",
    );
    assert!(cancelled(&status), "cancelled after set_cancelled(1)");
    received(&status, "set_cancelled(1)");
    check(
        unsafe { ffi::MPI_Status_set_cancelled(&mut status, 0) },
        "MPI_Status_set_cancelled (0)",
    );
    assert!(!cancelled(&status), "not cancelled after set_cancelled(0)");
    received(&status, "set_cancelled(0)");

    // 4. A zeroed status with caller-set public fields: the setters leave them alone.
    let mut status = preset_status();
    let unset = |status: &ffi::MPI_Status, what: &str| {
        assert_eq!(status.MPI_SOURCE, -12345, "{what}: source untouched");
        assert_eq!(status.MPI_TAG, -12345, "{what}: tag untouched");
        assert_eq!(status.MPI_ERROR, -12345, "{what}: error untouched");
    };
    check(
        unsafe { ffi::MPI_Status_set_elements(&mut status, int, 7) },
        "MPI_Status_set_elements (preset)",
    );
    assert_eq!(count_and_elements(&status), (7, 7), "preset set_elements");
    unset(&status, "preset set_elements");
    check(
        unsafe { ffi::MPI_Status_set_elements_x(&mut status, byte, big) },
        "MPI_Status_set_elements_x (preset)",
    );
    unset(&status, "preset set_elements_x");
    check(
        unsafe { ffi::MPI_Status_set_cancelled(&mut status, 1) },
        "MPI_Status_set_cancelled (preset)",
    );
    assert!(cancelled(&status), "preset cancelled");
    unset(&status, "preset set_cancelled");
    comm.barrier();
}

/// Rank `r` sends `(r + d) % 3 + 1` values to rank `d`; value `k` is `r * 1000 + d * 10 + k`
/// plus one half, so a misplaced displacement or a wrong datatype changes the result.
fn all_to_all_varcount(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    let count = |from: i32, to: i32| (from + to) % 3 + 1;
    let value = |from: i32, to: i32, k: i32| (from * 1000 + to * 10 + k) as f64 + 0.5;
    let displs = |counts: &[Count]| -> Vec<Count> {
        counts
            .iter()
            .scan(0, |acc, &c| {
                let d = *acc;
                *acc += c;
                Some(d)
            })
            .collect()
    };

    let send_counts: Vec<Count> = (0..size).map(|d| count(rank, d)).collect();
    let send_displs = displs(&send_counts);
    let send: Vec<f64> = (0..size)
        .flat_map(|d| (0..count(rank, d)).map(move |k| value(rank, d, k)))
        .collect();

    let recv_counts: Vec<Count> = (0..size).map(|s| count(s, rank)).collect();
    let recv_displs = displs(&recv_counts);
    let expected: Vec<f64> = (0..size)
        .flat_map(|s| (0..count(s, rank)).map(move |k| value(s, rank, k)))
        .collect();
    let mut recv = vec![0f64; expected.len()];

    {
        let send_partition = Partition::new(&send[..], &send_counts[..], &send_displs[..]);
        let mut recv_partition =
            PartitionMut::new(&mut recv[..], &recv_counts[..], &recv_displs[..]);
        comm.all_to_all_varcount_into(&send_partition, &mut recv_partition);
    }
    assert_eq!(recv, expected, "all_to_all_varcount f64");
}

/// Thunks emitted by `gen/gen_stubs.py` (`src/generated_thunks.rs`): names, process and type
/// queries, `MPI_Aint` arithmetic, and the rooted collectives, with plain buffers only.
fn generated_thunks(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();

    // MPI_Comm_set_name / MPI_Comm_get_name on a communicator of its own.
    let dup = comm.duplicate();
    dup.set_name("native-generated-thunks");
    assert_eq!(dup.get_name(), "native-generated-thunks", "comm name");

    // MPI_Get_processor_name.
    let name = mpi::environment::processor_name().expect("processor name is UTF-8");
    assert!(!name.is_empty(), "processor name");

    // MPI_Error_class: the class of the success code is the success code.
    let mut class: Count = -1;
    check(
        unsafe { ffi::MPI_Error_class(ffi::RSMPI_SUCCESS(), &mut class) },
        "MPI_Error_class",
    );
    assert_eq!(class, ffi::RSMPI_SUCCESS(), "error class of success");

    // MPI_Dims_create: 12 ranks over two free dimensions, and one pinned dimension.
    let mut dims = [0 as Count; 2];
    check(
        unsafe { ffi::MPI_Dims_create(12, 2, dims.as_mut_ptr()) },
        "MPI_Dims_create",
    );
    assert_eq!(dims, [4, 3], "dims_create free");
    let mut dims = [0 as Count, 2];
    check(
        unsafe { ffi::MPI_Dims_create(12, 2, dims.as_mut_ptr()) },
        "MPI_Dims_create",
    );
    assert_eq!(dims, [6, 2], "dims_create pinned");

    // MPI_Type_size, MPI_Type_size_x, MPI_Type_get_extent on carried datatypes.
    let f64_type = f64::equivalent_datatype().as_raw();
    let i32_type = i32::equivalent_datatype().as_raw();
    let mut bytes: Count = 0;
    check(
        unsafe { ffi::MPI_Type_size(f64_type, &mut bytes) },
        "MPI_Type_size",
    );
    assert_eq!(bytes, 8, "size of f64");
    let mut bytes_x: ffi::MPI_Count = 0;
    check(
        unsafe { ffi::MPI_Type_size_x(i32_type, &mut bytes_x) },
        "MPI_Type_size_x",
    );
    assert_eq!(bytes_x, 4, "size_x of i32");
    let (mut lb, mut extent): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
    check(
        unsafe { ffi::MPI_Type_get_extent(f64_type, &mut lb, &mut extent) },
        "MPI_Type_get_extent",
    );
    assert_eq!((lb, extent), (0, 8), "extent of f64");

    // MPI_Get_address, MPI_Aint_diff, MPI_Aint_add: adjacent f64 elements are 8 bytes apart.
    let array = [0f64; 2];
    let (mut a0, mut a1): (ffi::MPI_Aint, ffi::MPI_Aint) = (0, 0);
    unsafe {
        check(
            ffi::MPI_Get_address(&array[0] as *const f64 as *const _, &mut a0),
            "MPI_Get_address",
        );
        check(
            ffi::MPI_Get_address(&array[1] as *const f64 as *const _, &mut a1),
            "MPI_Get_address",
        );
        assert_eq!(ffi::MPI_Aint_diff(a1, a0), 8, "Aint_diff");
        assert_eq!(ffi::MPI_Aint_add(a0, 8), a1, "Aint_add");
    }

    // Rooted collectives (root is the last rank, so a misplaced root fails).
    let root = size - 1;
    let root_process = comm.process_at_rank(root);
    let is_root = rank == root;
    let mine = [rank + 1, -(rank + 1)];

    // MPI_Gather
    if is_root {
        let mut got = vec![0i32; 2 * size as usize];
        root_process.gather_into_root(&mine[..], &mut got[..]);
        let expected: Vec<i32> = (1..=size).flat_map(|r| [r, -r]).collect();
        assert_eq!(got, expected, "gather");
    } else {
        root_process.gather_into(&mine[..]);
    }

    // MPI_Reduce with SUM
    let total = |sign: i32| sign * size * (size + 1) / 2;
    if is_root {
        let mut sum = [0i32; 2];
        root_process.reduce_into_root(&mine[..], &mut sum[..], SystemOperation::sum());
        assert_eq!(sum, [total(1), total(-1)], "reduce");
    } else {
        root_process.reduce_into(&mine[..], SystemOperation::sum());
    }

    // MPI_Scatter
    let mut piece = [0i32; 2];
    if is_root {
        let all: Vec<i32> = (0..size).flat_map(|r| [100 * r, 100 * r + 1]).collect();
        root_process.scatter_into_root(&all[..], &mut piece[..]);
    } else {
        root_process.scatter_into(&mut piece[..]);
    }
    assert_eq!(piece, [100 * rank, 100 * rank + 1], "scatter");

    // MPI_Scan and MPI_Exscan with SUM over rank + 1.
    let mut scanned = 0i32;
    comm.scan_into(&(rank + 1), &mut scanned, SystemOperation::sum());
    assert_eq!(scanned, (rank + 1) * (rank + 2) / 2, "scan");
    if rank > 0 {
        let mut ex = 0i32;
        comm.exclusive_scan_into(&(rank + 1), &mut ex, SystemOperation::sum());
        assert_eq!(ex, rank * (rank + 1) / 2, "exscan");
    } else {
        // The result on rank 0 is undefined by the standard; only participate.
        let mut ex = 0i32;
        comm.exclusive_scan_into(&1, &mut ex, SystemOperation::sum());
    }
}

/// A host that sets `MPI_ERRORS_RETURN` (mpi4py and MPI.jl both do by default) makes failing MPI
/// calls return an error code and possibly write nothing. The safe layer used to read such
/// unwritten outputs (`assume_init`); it now starts from zeroed outputs.
///
/// The scenario works on a communicator of its own, freed on return, so no other scenario ever
/// sees a non-fatal handler. A probe with an invalid tag fails with `MPI_ERR_TAG` on the
/// communicator; the safe call then returns `None` (its `flag` reads as zero). An MPI build without
/// parameter checking accepts the tag: the scenario then says so and skips the safe call. This shows the
/// error path is reached and its result is defined; it cannot observe the old uninitialized read.
fn errors_return(comm: &SimpleCommunicator) {
    const INVALID_TAG: i32 = -5;
    let dup = comm.duplicate();
    check(
        unsafe { ffi::MPI_Comm_set_errhandler(dup.as_raw(), ffi::RSMPI_ERRORS_RETURN()) },
        "MPI_Comm_set_errhandler",
    );

    // Whether the raw call fails depends on the build: it does with MPI parameter checking (the
    // distribution packages CI uses), not without it. Without a failing raw call the safe call
    // below would not reach the error path, and it must not be given the invalid input then.
    let (mut flag, mut status): (Count, std::mem::MaybeUninit<ffi::MPI_Status>) =
        (-1, std::mem::MaybeUninit::zeroed());
    let rc = unsafe {
        ffi::MPI_Iprobe(
            ffi::RSMPI_ANY_SOURCE(),
            INVALID_TAG,
            dup.as_raw(),
            &mut flag,
            status.as_mut_ptr(),
        )
    };
    if rc == ffi::RSMPI_SUCCESS() {
        println!(
            "rank {}: errors_return: NOT EXERCISED: the raw MPI_Iprobe with an invalid tag \
             succeeded, so this MPI build does not check parameters; the safe call was not made",
            comm.rank()
        );
    } else {
        // The same failing call through the safe API: a defined `None`, not an uninitialized read.
        assert!(
            dup.any_process()
                .immediate_probe_with_tag(INVALID_TAG)
                .is_none(),
            "failed probe reports no message"
        );
    }

    // The communicator still works after the failed calls.
    let mut sum = 0i32;
    dup.all_reduce_into(&1, &mut sum, SystemOperation::sum());
    assert_eq!(sum, dup.size(), "all_reduce after the error path");
}

/// The `ho` (only written) and `hio` (passed in, written back) kinds of `thunk!`, through
/// `MPI_Comm_group`, `MPI_Group_incl`, `MPI_Group_free`, `MPI_Info_create`, `MPI_Info_dup` and
/// `MPI_Info_free`, plus `MPI_Comm_get_errhandler` with `MPI_Errhandler_free` (the handle becomes
/// `RSMPI_ERRHANDLER_NULL`) and `MPI_Info_get_nkeys`/`MPI_Info_dup` on `RSMPI_INFO_ENV`. On success
/// the caller's handle is written; on a failed call it must be left untouched (#14), which the
/// second half checks under `MPI_ERRORS_RETURN`.
fn out_handles(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();

    // MPI_Comm_group (ho): the group has the communicator's size and rank.
    let mut group: ffi::MPI_Group = ffi::RSMPI_GROUP_NULL();
    check(
        unsafe { ffi::MPI_Comm_group(comm.as_raw(), &mut group) },
        "MPI_Comm_group",
    );
    assert_ne!(group, ffi::RSMPI_GROUP_NULL(), "Comm_group wrote a handle");
    let (mut gsize, mut grank): (Count, Count) = (-1, -1);
    unsafe {
        check(ffi::MPI_Group_size(group, &mut gsize), "MPI_Group_size");
        check(ffi::MPI_Group_rank(group, &mut grank), "MPI_Group_rank");
    }
    assert_eq!((gsize, grank), (size, rank), "group size and rank");

    // MPI_Group_incl (ho): the first two ranks. Every rank can ask, in or out of the subgroup.
    let ranks: [Count; 2] = [0, 1];
    let mut subgroup: ffi::MPI_Group = ffi::RSMPI_GROUP_NULL();
    check(
        unsafe { ffi::MPI_Group_incl(group, 2, ranks.as_ptr(), &mut subgroup) },
        "MPI_Group_incl",
    );
    let (mut subsize, mut subrank): (Count, Count) = (-1, -1);
    unsafe {
        check(
            ffi::MPI_Group_size(subgroup, &mut subsize),
            "MPI_Group_size",
        );
        check(
            ffi::MPI_Group_rank(subgroup, &mut subrank),
            "MPI_Group_rank",
        );
    }
    assert_eq!(subsize, 2, "subgroup size");
    if rank < 2 {
        assert_eq!(subrank, rank, "rank in the subgroup");
    } else {
        assert_eq!(subrank, ffi::RSMPI_UNDEFINED(), "rank outside the subgroup");
    }

    // MPI_Group_free (hio): reads the handle, writes MPI_GROUP_NULL back.
    for handle in [&mut subgroup, &mut group] {
        check(unsafe { ffi::MPI_Group_free(handle) }, "MPI_Group_free");
        assert_eq!(
            *handle,
            ffi::RSMPI_GROUP_NULL(),
            "Group_free writes GROUP_NULL"
        );
    }

    // MPI_Info_create (ho), MPI_Info_set, MPI_Info_get_nkeys, MPI_Info_dup (ho).
    let mut info: ffi::MPI_Info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Info_create(&mut info) },
        "MPI_Info_create",
    );
    assert_ne!(info, ffi::RSMPI_INFO_NULL(), "Info_create wrote a handle");
    let set = |info: ffi::MPI_Info, key: &[u8], value: &[u8]| {
        check(
            unsafe { ffi::MPI_Info_set(info, key.as_ptr().cast(), value.as_ptr().cast()) },
            "MPI_Info_set",
        )
    };
    set(info, b"alpha\0", b"1\0");
    set(info, b"beta\0", b"2\0");
    let nkeys = |info: ffi::MPI_Info| {
        let mut n: Count = -1;
        check(
            unsafe { ffi::MPI_Info_get_nkeys(info, &mut n) },
            "MPI_Info_get_nkeys",
        );
        n
    };
    assert_eq!(nkeys(info), 2, "Info_get_nkeys");
    let mut copy: ffi::MPI_Info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Info_dup(info, &mut copy) },
        "MPI_Info_dup",
    );
    assert_ne!(copy, ffi::RSMPI_INFO_NULL(), "Info_dup wrote a handle");
    assert_eq!(nkeys(copy), 2, "the duplicate has the same keys");

    // MPI_Info_free (hio) for every info created.
    for handle in [&mut info, &mut copy] {
        check(unsafe { ffi::MPI_Info_free(handle) }, "MPI_Info_free");
        assert_eq!(
            *handle,
            ffi::RSMPI_INFO_NULL(),
            "Info_free writes INFO_NULL"
        );
    }

    // The guard sets MPI_ERRORS_RETURN on MPI_COMM_WORLD and MPI_COMM_SELF and restores what it
    // found before the scenario leaves, also when an assertion unwinds. An error that belongs to
    // no communicator is reported through the handler of one of the two, depending on the
    // library, so a wrong constant below fails with a return code instead of aborting the job.
    let _errors_return = ErrorsReturn::set();

    // RSMPI_ERRHANDLER_NULL: MPI_Errhandler_free (hio) sets the handle to MPI_ERRHANDLER_NULL
    // (MPI-4.1 §9.3.4: "Marks the error handler associated with errhandler for deallocation and
    // sets errhandler to MPI_ERRHANDLER_NULL"). The only errhandler this test can free is one
    // MPI_Comm_get_errhandler returned: a predefined handler with a raised reference count.
    let mut handler: ffi::MPI_Errhandler = ffi::RSMPI_ERRHANDLER_NULL();
    check(
        unsafe { ffi::MPI_Comm_get_errhandler(comm.as_raw(), &mut handler) },
        "MPI_Comm_get_errhandler",
    );
    let before = handler;
    check(
        unsafe { ffi::MPI_Errhandler_free(&mut handler) },
        "MPI_Errhandler_free",
    );
    assert_ne!(handler, before, "Errhandler_free changed the handle");
    assert_eq!(
        handler,
        ffi::RSMPI_ERRHANDLER_NULL(),
        "Errhandler_free writes ERRHANDLER_NULL"
    );

    // RSMPI_INFO_ENV: a predefined info object. Its keys are implementation-defined, so only
    // the return codes and nkeys >= 0 are asserted. It is never freed (predefined object);
    // the duplicate is.
    let mut env_keys: Count = -1;
    check(
        unsafe { ffi::MPI_Info_get_nkeys(ffi::RSMPI_INFO_ENV(), &mut env_keys) },
        "MPI_Info_get_nkeys on INFO_ENV",
    );
    assert!(env_keys >= 0, "INFO_ENV key count {env_keys}");
    let mut env_copy: ffi::MPI_Info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Info_dup(ffi::RSMPI_INFO_ENV(), &mut env_copy) },
        "MPI_Info_dup on INFO_ENV",
    );
    let (copy_is_null, copy_is_env) = (
        env_copy == ffi::RSMPI_INFO_NULL(),
        env_copy == ffi::RSMPI_INFO_ENV(),
    );
    check(
        unsafe { ffi::MPI_Info_free(&mut env_copy) },
        "MPI_Info_free of the INFO_ENV duplicate",
    );
    assert!(!copy_is_null, "Info_dup of INFO_ENV wrote a handle");
    assert!(!copy_is_env, "the duplicate is a new object, not INFO_ENV");

    // Write-back only on success.
    const SENTINEL: ffi::MPI_Info = 0x5e17_ab1e;
    let mut exercised = [false; 2];

    // ho: duplicating MPI_INFO_NULL is an error; the caller's output keeps its sentinel.
    let mut out: ffi::MPI_Info = SENTINEL;
    let rc = unsafe { ffi::MPI_Info_dup(ffi::RSMPI_INFO_NULL(), &mut out) };
    if rc != ffi::RSMPI_SUCCESS() {
        assert_eq!(out, SENTINEL, "a failed ho call must not write its output");
        exercised[0] = true;
    } else {
        // Unchecked build: the call succeeded and made an info that must not leak.
        check(unsafe { ffi::MPI_Info_free(&mut out) }, "MPI_Info_free");
    }

    // hio: freeing MPI_GROUP_NULL is an error in every library. No second, distinct handle fails
    // cleanly (freeing MPI_GROUP_EMPTY aborts Open MPI), so the seed equals the value a wrong
    // unconditional write-back would produce: this checks that the failing call is accepted and
    // leaves the handle as it was. The write-back rule itself is checked with a fake failing
    // result by the unit test `out_handles_are_written_back_only_on_success`.
    let mut handle: ffi::MPI_Group = ffi::RSMPI_GROUP_NULL();
    let rc = unsafe { ffi::MPI_Group_free(&mut handle) };
    if rc != ffi::RSMPI_SUCCESS() {
        assert_eq!(
            handle,
            ffi::RSMPI_GROUP_NULL(),
            "a failed hio call must not write its handle back"
        );
        exercised[1] = true;
    }

    for (kind, done) in ["ho", "hio"].into_iter().zip(exercised) {
        if !done {
            println!(
                "rank {rank}: out_handles: NOT EXERCISED: no failing call was found for the {kind} \
                 kind, so this MPI build does not check parameters; its write-back rule is not tested here"
            );
        }
    }
}

/// Runs `body` with a duplicate of `comm` on which `MPI_ERRORS_RETURN` is set, and with
/// [`ErrorsReturn`] on `MPI_COMM_WORLD` and `MPI_COMM_SELF`. MPICH reports `MPI_ERR_IN_STATUS` of
/// a request array through the handler of `MPI_COMM_WORLD`, Open MPI through the one of the
/// request's communicator: both are switched, and put back on drop, also while a failed assertion
/// unwinds. The duplicate is freed when `body` returns or unwinds, before the handlers are put
/// back. `body` gets the duplicate's handle.
fn with_errors_return_dup<R>(
    comm: &SimpleCommunicator,
    body: impl FnOnce(ffi::MPI_Comm) -> R,
) -> R {
    let _errors_return = ErrorsReturn::set();
    let dup = comm.duplicate();
    let dup_raw = dup.as_raw();
    check(
        unsafe { ffi::MPI_Comm_set_errhandler(dup_raw, ffi::RSMPI_ERRORS_RETURN()) },
        "MPI_Comm_set_errhandler",
    );
    body(dup_raw)
}

/// `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD` and `MPI_COMM_SELF` for as long as the value lives. An
/// error that belongs to no communicator (a null handle) is reported through the handler of one
/// of the two, depending on the library. The handlers found are put back on drop, also while a
/// failed assertion unwinds (the return codes are ignored there: nothing may panic again).
struct ErrorsReturn(Vec<(ffi::MPI_Comm, ffi::MPI_Errhandler)>);

impl ErrorsReturn {
    fn set() -> Self {
        let saved = [ffi::RSMPI_COMM_WORLD(), ffi::RSMPI_COMM_SELF()]
            .into_iter()
            .map(|c| {
                let mut handler: ffi::MPI_Errhandler = 0;
                check(
                    unsafe { ffi::MPI_Comm_get_errhandler(c, &mut handler) },
                    "MPI_Comm_get_errhandler",
                );
                check(
                    unsafe { ffi::MPI_Comm_set_errhandler(c, ffi::RSMPI_ERRORS_RETURN()) },
                    "MPI_Comm_set_errhandler",
                );
                (c, handler)
            })
            .collect();
        ErrorsReturn(saved)
    }
}

impl Drop for ErrorsReturn {
    fn drop(&mut self) {
        for (c, handler) in &mut self.0 {
            unsafe {
                ffi::MPI_Comm_set_errhandler(*c, *handler);
                ffi::MPI_Errhandler_free(handler);
            }
        }
    }
}

/// The out-handle functions that were once hand-written (`MPI_Comm_get_parent`, `MPI_Comm_dup`,
/// `MPI_Comm_free`, `MPI_Comm_get_errhandler`, `MPI_Errhandler_free`): on success the caller's
/// handle is written, on a failed call it is left alone (#14).
///
/// A failing call is made with a null handle, which the standard defines as an error for every
/// one of them but `MPI_Comm_get_parent`: `MPI_Comm_dup` and `MPI_Comm_get_errhandler` get
/// `MPI_COMM_NULL`, `MPI_Comm_free` is given `MPI_COMM_NULL`, `MPI_Errhandler_free` an
/// errhandler that was already freed. For the `ho` functions the caller's handle starts as a
/// sentinel, so a write of the library's untouched slot shows. For the `hio` functions no second
/// handle fails cleanly, so the handle starts as the null value and those two assert only that
/// the failing call returns an error and the handle is as it was; their write-back rule is
/// checked with a fake failing result by the unit test `out_handles_are_written_back_only_on_success`.
/// `MPI_Comm_get_parent` has no argument that makes it fail under `MPI_ERRORS_RETURN`, so only
/// its success is checked.
fn out_handle_failures(comm: &SimpleCommunicator) {
    const SENTINEL: usize = 0x5e17_ab1e;
    let _errors_return = ErrorsReturn::set();
    let (null_comm, success) = (ffi::RSMPI_COMM_NULL(), ffi::RSMPI_SUCCESS());

    // Success: the handle is written.
    let mut parent: ffi::MPI_Comm = SENTINEL;
    check(
        unsafe { ffi::MPI_Comm_get_parent(&mut parent) },
        "MPI_Comm_get_parent",
    );
    assert_eq!(
        parent, null_comm,
        "a process not started by MPI_Comm_spawn has no parent: Comm_get_parent writes COMM_NULL"
    );

    let mut dup: ffi::MPI_Comm = SENTINEL;
    check(
        unsafe { ffi::MPI_Comm_dup(comm.as_raw(), &mut dup) },
        "MPI_Comm_dup",
    );
    assert!(
        dup != SENTINEL && dup != null_comm,
        "Comm_dup wrote a new communicator"
    );
    check(unsafe { ffi::MPI_Comm_free(&mut dup) }, "MPI_Comm_free");
    assert_eq!(dup, null_comm, "Comm_free writes COMM_NULL");

    let mut handler: ffi::MPI_Errhandler = SENTINEL;
    check(
        unsafe { ffi::MPI_Comm_get_errhandler(ffi::RSMPI_COMM_WORLD(), &mut handler) },
        "MPI_Comm_get_errhandler",
    );
    assert_eq!(
        handler,
        ffi::RSMPI_ERRORS_RETURN(),
        "Comm_get_errhandler wrote the handler set on MPI_COMM_WORLD"
    );
    check(
        unsafe { ffi::MPI_Errhandler_free(&mut handler) },
        "MPI_Errhandler_free",
    );
    assert_ne!(
        handler,
        ffi::RSMPI_ERRORS_RETURN(),
        "Errhandler_free wrote the handle back"
    );
    let freed = handler;

    // Failure: an error return and the caller's handle as it was.
    let mut out: ffi::MPI_Comm = SENTINEL;
    let rc = unsafe { ffi::MPI_Comm_dup(null_comm, &mut out) };
    assert_ne!(rc, success, "Comm_dup of MPI_COMM_NULL must fail");
    assert_eq!(out, SENTINEL, "a failed Comm_dup must not write its output");

    let mut out: ffi::MPI_Errhandler = SENTINEL;
    let rc = unsafe { ffi::MPI_Comm_get_errhandler(null_comm, &mut out) };
    assert_ne!(
        rc, success,
        "Comm_get_errhandler of MPI_COMM_NULL must fail"
    );
    assert_eq!(
        out, SENTINEL,
        "a failed Comm_get_errhandler must not write its output"
    );

    let mut handle: ffi::MPI_Comm = null_comm;
    let rc = unsafe { ffi::MPI_Comm_free(&mut handle) };
    assert_ne!(rc, success, "Comm_free of MPI_COMM_NULL must fail");
    assert_eq!(
        handle, null_comm,
        "a failed Comm_free must leave its handle"
    );

    let mut handle = freed;
    let rc = unsafe { ffi::MPI_Errhandler_free(&mut handle) };
    assert_ne!(rc, success, "freeing an errhandler twice must fail");
    assert_eq!(
        handle, freed,
        "a failed Errhandler_free must leave its handle"
    );

    // The communicator still works after the failed calls.
    let mut sum = 0i32;
    comm.all_reduce_into(&1, &mut sum, SystemOperation::sum());
    assert_eq!(sum, comm.size(), "all_reduce after the failed calls");
}

/// Removes a file when dropped, also while a failed assertion unwinds (the run then leaves
/// through `process::exit`, which runs no destructors, so the guards must fire first).
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn c_path(path: &Path) -> CString {
    CString::new(path.to_str().expect("the temporary path is UTF-8")).expect("no NUL in a path")
}

/// `MPI_File_open`: the return code and the handle (`MPI_FILE_NULL` unless the call wrote one).
fn file_open(comm: ffi::MPI_Comm, path: &Path, amode: c_int) -> (c_int, ffi::MPI_File) {
    let mut fh = ffi::RSMPI_FILE_NULL();
    let name = c_path(path);
    let rc =
        unsafe { ffi::MPI_File_open(comm, name.as_ptr(), amode, ffi::RSMPI_INFO_NULL(), &mut fh) };
    (rc, fh)
}

/// The error class of a return code (`MPI_Error_class`).
fn error_class(rc: c_int) -> c_int {
    let mut class: c_int = -1;
    check(
        unsafe { ffi::MPI_Error_class(rc, &mut class) },
        "MPI_Error_class",
    );
    class
}

fn file_close(fh: &mut ffi::MPI_File) {
    check(unsafe { ffi::MPI_File_close(fh) }, "MPI_File_close");
    assert_eq!(
        *fh,
        ffi::RSMPI_FILE_NULL(),
        "File_close writes MPI_FILE_NULL"
    );
}

fn file_size(fh: ffi::MPI_File) -> ffi::MPI_Offset {
    let mut size: ffi::MPI_Offset = -1;
    check(
        unsafe { ffi::MPI_File_get_size(fh, &mut size) },
        "MPI_File_get_size",
    );
    size
}

fn file_position(fh: ffi::MPI_File) -> ffi::MPI_Offset {
    let mut pos: ffi::MPI_Offset = -1;
    check(
        unsafe { ffi::MPI_File_get_position(fh, &mut pos) },
        "MPI_File_get_position",
    );
    pos
}

fn file_seek(fh: ffi::MPI_File, offset: ffi::MPI_Offset, whence: c_int) -> ffi::MPI_Offset {
    check(
        unsafe { ffi::MPI_File_seek(fh, offset, whence) },
        "MPI_File_seek",
    );
    file_position(fh)
}

/// `MPI_Get_count` and `MPI_Get_elements` of a status that an MPI-IO call wrote, in `datatype`.
fn counts(status: &ffi::MPI_Status, datatype: ffi::MPI_Datatype) -> (c_int, c_int) {
    let (mut count, mut elements): (c_int, c_int) = (-1, -1);
    check(
        unsafe { ffi::MPI_Get_count(status, datatype, &mut count) },
        "MPI_Get_count",
    );
    check(
        unsafe { ffi::MPI_Get_elements(status, datatype, &mut elements) },
        "MPI_Get_elements",
    );
    (count, elements)
}

fn file_amode(fh: ffi::MPI_File) -> c_int {
    let mut amode: c_int = -1;
    check(
        unsafe { ffi::MPI_File_get_amode(fh, &mut amode) },
        "MPI_File_get_amode",
    );
    amode
}

/// The handler of `file`, released again (the handle `MPI_File_get_errhandler` returns is a new
/// reference, also for the predefined handlers).
fn file_errhandler(file: ffi::MPI_File) -> ffi::MPI_Errhandler {
    let mut handler: ffi::MPI_Errhandler = 0;
    check(
        unsafe { ffi::MPI_File_get_errhandler(file, &mut handler) },
        "MPI_File_get_errhandler",
    );
    let seen = handler;
    check(
        unsafe { ffi::MPI_Errhandler_free(&mut handler) },
        "MPI_Errhandler_free",
    );
    seen
}

/// A temporary file name that every rank of `comm` agrees on: rank 0 chooses it and broadcasts it.
/// The process, the time and the size of the run keep the 2-rank and 4-rank runs and concurrent
/// jobs apart. The ranks share the temporary directory (one node, as in CI).
fn shared_temp_path(comm: &SimpleCommunicator, prefix: &str) -> PathBuf {
    let mut name = [0u8; 256];
    if comm.rank() == 0 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "{prefix}-{}-{nanos}-n{}",
            std::process::id(),
            comm.size()
        ));
        let text = path.to_str().expect("the temporary path is UTF-8");
        assert!(text.len() < name.len(), "temporary path too long: {text}");
        name[..text.len()].copy_from_slice(text.as_bytes());
    }
    comm.process_at_rank(0).broadcast_into(&mut name[..]);
    let len = name
        .iter()
        .position(|b| *b == 0)
        .expect("a NUL-terminated name");
    PathBuf::from(std::str::from_utf8(&name[..len]).expect("a UTF-8 name"))
}

/// The MPI-IO calls that write no `MPI_Status`: `fp` (`MPI_File_open`, `MPI_File_close`), `f`
/// (every other call takes the file by value), `ho` (`get_group`, `get_info`, `get_view`,
/// `get_errhandler`) and `hio` (`MPI_Group_free`, `MPI_Info_free`), and every file mode and
/// `MPI_SEEK_*` accessor. `MPI_File` is a pointer in all three families (ROMIO's address in
/// MPICH, a pointer to `ompi_file_t` in Open MPI), so a wrong kind shows up here as a panic or a
/// failing call on MPICH. Files default to `MPI_ERRORS_RETURN`: a wrong value gives a nonzero
/// return code, which `check` reports, instead of an abort.
///
/// The blocking data-access calls (`MPI_File_read`, `_read_all`, `_read_at`, `_read_at_all` and
/// the four `write` forms) are checked on the shared file, step 14: values that differ per rank
/// and call, the count of both statuses, the file pointer, `MPI_STATUS_IGNORE` and a short read.
///
/// Every rank opens the same shared file (collective calls over the scenario's communicator)
/// under a name rank 0 chooses. The effect of each mode is tested on per-rank files over
/// `MPI_COMM_SELF`, because whether every rank of a collective open sees the same error is not
/// specified by the standard. The ranks share the temporary directory (one node, as in CI); a
/// multi-node run would need a shared directory. Every file is removed by a guard, also when an
/// assertion fails.
fn mpi_io(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let world = comm.as_raw();
    let selfc = ffi::RSMPI_COMM_SELF();
    let (create, rdonly, rdwr, excl, delete_on_close, append) = (
        ffi::RSMPI_MODE_CREATE(),
        ffi::RSMPI_MODE_RDONLY(),
        ffi::RSMPI_MODE_RDWR(),
        ffi::RSMPI_MODE_EXCL(),
        ffi::RSMPI_MODE_DELETE_ON_CLOSE(),
        ffi::RSMPI_MODE_APPEND(),
    );
    let info_null = ffi::RSMPI_INFO_NULL();
    let int32 = ffi::RSMPI_INT32_T();

    // The `MPI_Offset` width the crate assumes (i64) as a run-time check.
    let mut offset_size: Count = -1;
    check(
        unsafe { ffi::MPI_Type_size(ffi::RSMPI_OFFSET(), &mut offset_size) },
        "MPI_Type_size",
    );
    assert_eq!(
        offset_size as usize,
        size_of::<ffi::MPI_Offset>(),
        "MPI_Offset width"
    );

    // Rank 0 chooses the name: the process, the time and the size of the run keep the 2-rank
    // and 4-rank runs and concurrent jobs apart.
    let shared = shared_temp_path(comm, "rsmpi-native-io");
    let per_rank =
        |r: i32, suffix: &str| PathBuf::from(format!("{}.r{r}{suffix}", shared.display()));
    let own = per_rank(rank, "");
    let fresh = per_rank(rank, ".fresh");
    let doomed = per_rank(rank, ".doc");
    // Every rank guards the shared file and the files of every rank, so a rank that fails
    // cleans up for peers the launcher kills before they reach their own guards. The barrier at
    // the end keeps a fast rank from removing a file a slow rank still uses.
    let _guards: Vec<RemoveOnDrop> = std::iter::once(shared.clone())
        .chain(
            (0..size).flat_map(|r| [per_rank(r, ""), per_rank(r, ".fresh"), per_rank(r, ".doc")]),
        )
        .map(RemoveOnDrop)
        .collect();

    // 1. `MPI_FILE_NULL` and the default handler: `f` and `ho`. An error is returned, not fatal.
    assert_eq!(
        file_errhandler(ffi::RSMPI_FILE_NULL()),
        ffi::RSMPI_ERRORS_RETURN(),
        "the default file error handler"
    );

    // 2. Collective open (`fp`, out).
    if rank == 0 {
        assert!(!shared.exists(), "{} is fresh", shared.display());
    }
    let (rc, mut fh) = file_open(world, &shared, create | rdwr);
    check(rc, "MPI_File_open");
    assert_ne!(fh, ffi::RSMPI_FILE_NULL(), "File_open wrote a handle");
    if rank == 0 {
        assert!(shared.exists(), "MODE_CREATE created the file");
    }

    // 3. The access mode given at open.
    assert_eq!(file_amode(fh), create | rdwr, "get_amode");

    // 4. The error handler of a file (`ho`), replaced and restored.
    assert_eq!(
        file_errhandler(fh),
        ffi::RSMPI_ERRORS_RETURN(),
        "a new file inherits MPI_ERRORS_RETURN"
    );
    check(
        unsafe { ffi::MPI_File_set_errhandler(fh, ffi::RSMPI_ERRORS_ARE_FATAL()) },
        "MPI_File_set_errhandler",
    );
    // Restored before the assertion, so a failed assertion does not leave a fatal handler on
    // the file (a later error would abort instead of returning).
    let replaced = file_errhandler(fh);
    check(
        unsafe { ffi::MPI_File_set_errhandler(fh, ffi::RSMPI_ERRORS_RETURN()) },
        "MPI_File_set_errhandler",
    );
    assert_eq!(
        replaced,
        ffi::RSMPI_ERRORS_ARE_FATAL(),
        "set_errhandler took effect"
    );

    // 5. The file's group (`ho`) is a new object: it has the communicator's size and rank, and
    // `MPI_Group_free` (`hio`) writes `MPI_GROUP_NULL`.
    let mut group = ffi::RSMPI_GROUP_NULL();
    check(
        unsafe { ffi::MPI_File_get_group(fh, &mut group) },
        "MPI_File_get_group",
    );
    assert_ne!(group, ffi::RSMPI_GROUP_NULL(), "get_group wrote a handle");
    let (mut gsize, mut grank): (Count, Count) = (-1, -1);
    unsafe {
        check(ffi::MPI_Group_size(group, &mut gsize), "MPI_Group_size");
        check(ffi::MPI_Group_rank(group, &mut grank), "MPI_Group_rank");
        check(ffi::MPI_Group_free(&mut group), "MPI_Group_free");
    }
    assert_eq!((gsize, grank), (size, rank), "the file's group");
    assert_eq!(
        group,
        ffi::RSMPI_GROUP_NULL(),
        "Group_free writes GROUP_NULL"
    );

    // 6. The file's info (`ho`) is a new object that must be freed. The number of hints differs
    // per library (ROMIO reports its defaults), so only that it is a count. `set_info` is
    // collective and Open MPI rejects `MPI_INFO_NULL` there, so it gets the info it handed out.
    let mut info = info_null;
    check(
        unsafe { ffi::MPI_File_get_info(fh, &mut info) },
        "MPI_File_get_info",
    );
    assert_ne!(info, info_null, "get_info wrote a handle");
    let mut nkeys: Count = -1;
    check(
        unsafe { ffi::MPI_Info_get_nkeys(info, &mut nkeys) },
        "MPI_Info_get_nkeys",
    );
    // The standard does not say how many hints a file reports (ROMIO fills in defaults), so
    // the count is not pinned. What it promises is that keys `0..nkeys` exist: each one named by
    // `MPI_Info_get_nthkey` must be defined, with a value length, in the same object.
    for n in 0..nkeys {
        // The buffer is filled with a non-NUL byte, so that a key which is not terminated
        // inside the documented bound shows (`RSMPI_MAX_INFO_KEY` counts without the NUL).
        let mut key = [1 as c_char; ffi::RSMPI_MAX_INFO_KEY + 1];
        check(
            unsafe { ffi::MPI_Info_get_nthkey(info, n, key.as_mut_ptr()) },
            "MPI_Info_get_nthkey",
        );
        assert!(
            key.contains(&0),
            "hint {n} of {nkeys}: the key is not NUL-terminated within RSMPI_MAX_INFO_KEY + 1 bytes"
        );
        let (mut valuelen, mut defined): (c_int, c_int) = (-1, 0);
        check(
            unsafe { ffi::MPI_Info_get_valuelen(info, key.as_ptr(), &mut valuelen, &mut defined) },
            "MPI_Info_get_valuelen",
        );
        assert!(
            defined != 0 && valuelen >= 0,
            "hint {n} of {nkeys} ({}) is not defined in its own info object",
            unsafe { CStr::from_ptr(key.as_ptr()) }.to_string_lossy()
        );
    }
    check(
        unsafe { ffi::MPI_File_set_info(fh, info) },
        "MPI_File_set_info",
    );
    check(unsafe { ffi::MPI_Info_free(&mut info) }, "MPI_Info_free");
    assert_eq!(info, info_null, "Info_free writes INFO_NULL");

    // 7. Size: `MPI_Offset` by value and out. `get_size` is not collective and Open MPI's
    // collective size changes do not wait for the other ranks, so a barrier keeps a fast rank's
    // next size change from racing a slow rank's `get_size`. `MPI_File_preallocate` is checked
    // on this rank's own file over MPI_COMM_SELF (below), not here: Open MPI's ompio reads the
    // file size on each rank inside the call and makes a further collective call only on the
    // ranks that saw the file smaller than the request, so a rank that reads it after rank 0 has
    // grown the file skips that call, and the next `MPI_File_set_size` on the shared file fails
    // on that rank (#42).
    check(
        unsafe { ffi::MPI_File_set_size(fh, 100) },
        "MPI_File_set_size (grow to 100, shared file)",
    );
    assert_eq!(file_size(fh), 100, "get_size after set_size");
    comm.barrier();

    // 8. Truncation reaches the file system.
    check(
        unsafe { ffi::MPI_File_set_size(fh, 64) },
        "MPI_File_set_size (truncate to 64, shared file)",
    );
    check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync");
    comm.barrier();
    assert_eq!(file_size(fh), 64, "get_size after truncation");
    if rank == 0 {
        assert_eq!(
            std::fs::metadata(&shared).map(|m| m.len()).ok(),
            Some(64),
            "the length on disk"
        );
    }

    // 9. The three `MPI_SEEK_*` values and the individual file pointer (default view: bytes).
    let (set, cur, end) = (
        ffi::RSMPI_SEEK_SET(),
        ffi::RSMPI_SEEK_CUR(),
        ffi::RSMPI_SEEK_END(),
    );
    assert_eq!(file_seek(fh, 10, set), 10, "SEEK_SET");
    assert_eq!(file_seek(fh, 5, cur), 15, "SEEK_CUR");
    assert_eq!(file_seek(fh, -4, end), 60, "SEEK_END");
    let mut byte_offset: ffi::MPI_Offset = -1;
    check(
        unsafe { ffi::MPI_File_get_byte_offset(fh, 15, &mut byte_offset) },
        "MPI_File_get_byte_offset",
    );
    assert_eq!(byte_offset, 15, "byte offset in the default view");

    // 10. A view: 8 bytes of header, then `i32` elements. `set_view` resets the pointer and
    // positions count elements. (The barrier: the `SEEK_END` above reads the size of 64.)
    comm.barrier();
    check(
        unsafe { ffi::MPI_File_set_size(fh, 100) },
        "MPI_File_set_size (grow to 100 for the view, shared file)",
    );
    let native = b"native\0";
    check(
        unsafe { ffi::MPI_File_set_view(fh, 8, int32, int32, native.as_ptr().cast(), info_null) },
        "MPI_File_set_view",
    );
    assert_eq!(file_position(fh), 0, "set_view resets the file pointer");
    assert_eq!(file_seek(fh, 3, set), 3, "SEEK_SET in the view");
    check(
        unsafe { ffi::MPI_File_get_byte_offset(fh, 3, &mut byte_offset) },
        "MPI_File_get_byte_offset",
    );
    assert_eq!(byte_offset, 8 + 3 * 4, "byte offset of element 3");
    // (100 - 8) / 4 = 23 elements, so the last one is 22.
    assert_eq!(file_seek(fh, -1, end), 22, "SEEK_END in the view");

    // 11. `get_view` (two `ho` datatypes): predefined types come back as the same handles, which
    // need no freeing in either library. A library that returned duplicates of `etype` or
    // `filetype` would leak them here, because they are not freed; the scenario does not free
    // them because both CI libraries return the predefined handles (asserted below) and
    // `get_view` is scoped to predefined types. The datarep buffer takes
    // `RSMPI_MAX_DATAREP_STRING + 1` bytes (the upper bound over the families, and the NUL),
    // filled with a non-NUL byte first: Open MPI copies the name without a bound, so a name
    // that did not fit would write past it, and one not terminated inside it shows below.
    let (mut disp, mut etype, mut filetype): (
        ffi::MPI_Offset,
        ffi::MPI_Datatype,
        ffi::MPI_Datatype,
    ) = (-1, ffi::RSMPI_DATATYPE_NULL(), ffi::RSMPI_DATATYPE_NULL());
    let mut datarep = [1 as c_char; ffi::RSMPI_MAX_DATAREP_STRING + 1];
    check(
        unsafe {
            ffi::MPI_File_get_view(
                fh,
                &mut disp,
                &mut etype,
                &mut filetype,
                datarep.as_mut_ptr(),
            )
        },
        "MPI_File_get_view",
    );
    assert_eq!(disp, 8, "view displacement");
    assert_eq!((etype, filetype), (int32, int32), "view etype and filetype");
    assert!(
        datarep.contains(&0),
        "view data representation is not NUL-terminated within RSMPI_MAX_DATAREP_STRING + 1 bytes"
    );
    let datarep = unsafe { CStr::from_ptr(datarep.as_ptr()) };
    assert_eq!(datarep.to_bytes(), b"native", "view data representation");

    // 12. Extent of a type in the file's data representation.
    let mut extent: ffi::MPI_Aint = -1;
    check(
        unsafe { ffi::MPI_File_get_type_extent(fh, int32, &mut extent) },
        "MPI_File_get_type_extent",
    );
    assert_eq!(extent, 4, "type extent of i32");

    // 13. Atomicity.
    let mut flag: c_int = -1;
    for want in [1, 0] {
        check(
            unsafe { ffi::MPI_File_set_atomicity(fh, want) },
            "MPI_File_set_atomicity",
        );
        check(
            unsafe { ffi::MPI_File_get_atomicity(fh, &mut flag) },
            "MPI_File_get_atomicity",
        );
        assert_eq!(flag, want, "atomicity");
    }

    // 14. The data-access calls (generated `f` and `s` kinds) on the shared file, in nonatomic
    // mode (step 13 switched atomicity off). The view is reset to bytes (displacement 0, etype
    // and filetype `MPI_BYTE`), so an explicit offset and a file-pointer position count bytes,
    // and `K` `i32` elements are `4 * K` of them. `set_view` is collective and resets the
    // pointer. Each of the five calls below gets a region of its own, `K` elements per rank,
    // so no two ranks and no two calls share a byte; element `j` of rank `r` in call `c` is
    // `value(r, c, j)`, which differs for every rank, call and index, so a misplaced write or a
    // short read changes a value. A rank reads back the region of the next rank only after
    // sync, barrier, sync (MPI-4.1 section 14.6.1, "File Consistency": `MPI_FILE_SYNC` must be
    // used together with a mechanism that guarantees nonconcurrency of the sequences).
    // `MPI_SOURCE`, `MPI_TAG` and `MPI_ERROR` of these statuses are undefined after an MPI-IO
    // call and are never asserted; only the counts are (MPI-4.1 section 14.4.1: the number of
    // datatype entries and of predefined elements accessed can be extracted with
    // `MPI_GET_COUNT` and `MPI_GET_ELEMENTS`).
    assert!(size <= 100, "mpi_io: at most 100 ranks (the value layout)");
    // `value` stays injective up to 100 ranks: `j < K = 5` is below the rank radix 1000, so two
    // values with the same `j` differ by `100_000 * dc + 1000 * dr`, which is zero only for
    // `dr = -100 * dc`. At exactly 100 ranks the largest rank term (`1000 * 100`) reaches one call
    // block (`100_000`), yet `|dr| <= 99` rules that out; a 101st rank would collide.
    check(
        unsafe {
            ffi::MPI_File_set_view(
                fh,
                0,
                ffi::RSMPI_BYTE(),
                ffi::RSMPI_BYTE(),
                native.as_ptr().cast(),
                info_null,
            )
        },
        "MPI_File_set_view (bytes)",
    );
    const K: usize = 5;
    const CALLS: usize = 5;
    // At most 100 ranks: `value` stays below 600_000, far inside `i32`.
    let value = |r: i32, call: usize, j: usize| -> i32 {
        100_000 * (call as i32 + 1) + 1000 * (r + 1) + j as i32
    };
    let region = |call: usize, r: i32| -> ffi::MPI_Offset {
        ((call * size as usize + r as usize) * K * size_of::<i32>()) as ffi::MPI_Offset
    };
    let written = |r: i32, call: usize| -> Vec<i32> { (0..K).map(|j| value(r, call, j)).collect() };
    let next = (rank + 1) % size;
    let publish = || {
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (before)");
        comm.barrier();
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (after)");
    };
    let k = K as c_int;
    let unread = -1;

    // 14a. Explicit offsets, noncollective. Both statuses count `K` elements.
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_write_at(
                fh,
                region(0, rank),
                written(rank, 0).as_ptr().cast(),
                k,
                int32,
                &mut status,
            )
        },
        "MPI_File_write_at",
    );
    assert_eq!(counts(&status, int32), (k, k), "write_at counts");
    publish();
    let mut got = [unread; K];
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_read_at(
                fh,
                region(0, next),
                got.as_mut_ptr().cast(),
                k,
                int32,
                &mut status,
            )
        },
        "MPI_File_read_at",
    );
    assert_eq!(counts(&status, int32), (k, k), "read_at counts");
    assert_eq!(
        got.to_vec(),
        written(next, 0),
        "read_at: the next rank's values"
    );

    // 14b. Explicit offsets, collective.
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_write_at_all(
                fh,
                region(1, rank),
                written(rank, 1).as_ptr().cast(),
                k,
                int32,
                &mut status,
            )
        },
        "MPI_File_write_at_all",
    );
    assert_eq!(counts(&status, int32), (k, k), "write_at_all counts");
    publish();
    let mut got = [unread; K];
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_read_at_all(
                fh,
                region(1, next),
                got.as_mut_ptr().cast(),
                k,
                int32,
                &mut status,
            )
        },
        "MPI_File_read_at_all",
    );
    assert_eq!(counts(&status, int32), (k, k), "read_at_all counts");
    assert_eq!(
        got.to_vec(),
        written(next, 1),
        "read_at_all: the next rank's values"
    );

    // 14c. The individual file pointer, collective then noncollective. A call advances the
    // pointer by the amount of data it accessed (MPI-4.1 section 14.4.3); the etype is a byte
    // here, so that is `4 * K` positions.
    let advance = (K * size_of::<i32>()) as ffi::MPI_Offset;
    for (call, collective) in [(2, true), (3, false)] {
        let (wname, rname) = if collective {
            ("MPI_File_write_all", "MPI_File_read_all")
        } else {
            ("MPI_File_write", "MPI_File_read")
        };
        assert_eq!(
            file_seek(fh, region(call, rank), set),
            region(call, rank),
            "seek to this rank's region"
        );
        let data = written(rank, call);
        let mut status = preset_status();
        let rc = unsafe {
            if collective {
                ffi::MPI_File_write_all(fh, data.as_ptr().cast(), k, int32, &mut status)
            } else {
                ffi::MPI_File_write(fh, data.as_ptr().cast(), k, int32, &mut status)
            }
        };
        check(rc, wname);
        assert_eq!(counts(&status, int32), (k, k), "{wname} counts");
        assert_eq!(
            file_position(fh),
            region(call, rank) + advance,
            "{wname}: the pointer moved by K elements"
        );
        publish();
        assert_eq!(
            file_seek(fh, region(call, next), set),
            region(call, next),
            "seek to the next rank's region"
        );
        let mut got = [unread; K];
        let mut status = preset_status();
        let rc = unsafe {
            if collective {
                ffi::MPI_File_read_all(fh, got.as_mut_ptr().cast(), k, int32, &mut status)
            } else {
                ffi::MPI_File_read(fh, got.as_mut_ptr().cast(), k, int32, &mut status)
            }
        };
        check(rc, rname);
        assert_eq!(counts(&status, int32), (k, k), "{rname} counts");
        assert_eq!(
            file_position(fh),
            region(call, next) + advance,
            "{rname}: the pointer moved by K elements"
        );
        assert_eq!(
            got.to_vec(),
            written(next, call),
            "{rname}: the next rank's values"
        );
    }

    // 14d. `MPI_STATUS_IGNORE`: one write and one read; the data arrives.
    check(
        unsafe {
            ffi::MPI_File_write_at(
                fh,
                region(4, rank),
                written(rank, 4).as_ptr().cast(),
                k,
                int32,
                ffi::RSMPI_STATUS_IGNORE(),
            )
        },
        "MPI_File_write_at (STATUS_IGNORE)",
    );
    publish();
    let mut got = [unread; K];
    check(
        unsafe {
            ffi::MPI_File_read_at(
                fh,
                region(4, next),
                got.as_mut_ptr().cast(),
                k,
                int32,
                ffi::RSMPI_STATUS_IGNORE(),
            )
        },
        "MPI_File_read_at (STATUS_IGNORE)",
    );
    assert_eq!(
        got.to_vec(),
        written(next, 4),
        "read_at with STATUS_IGNORE: the next rank's values"
    );

    // 14e. A short read. The five regions end the file: every rank wrote `CALLS * K` elements
    // from byte 0 on, with no gap, and that is more than the 100 bytes of step 10, so the size
    // is exactly `CALLS * K * 4 * size`. Asking for `K` elements two before the end gives back
    // the two that exist, with return code 0 (MPI-4.1 section 14.4.1: "the amount of data
    // accessed will be the amount requested, unless an error is raised (or a read reaches the
    // end of file)", so a program detects the end of file by the count being smaller). Only
    // the count and the two elements are asserted: the standard says nothing about the buffer
    // slots past them.
    let end_of_file = (CALLS * K * size_of::<i32>() * size as usize) as ffi::MPI_Offset;
    assert_eq!(file_size(fh), end_of_file, "the five regions end the file");
    let mut got = [unread; K];
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_read_at(
                fh,
                end_of_file - 2 * size_of::<i32>() as ffi::MPI_Offset,
                got.as_mut_ptr().cast(),
                k,
                int32,
                &mut status,
            )
        },
        "MPI_File_read_at (short)",
    );
    assert_eq!(counts(&status, int32), (2, 2), "short read counts");
    let tail = written(size - 1, 4);
    assert_eq!(
        got[..2].to_vec(),
        [tail[K - 2], tail[K - 1]],
        "short read: the two elements that exist arrive"
    );

    // 15. Close (`fp`, in/out) writes `MPI_FILE_NULL`.
    file_close(&mut fh);

    // Delete is not collective: rank 0, once everyone has closed. Deleting again fails, and the
    // failure is returned (`MPI_FILE_NULL`'s handler is `MPI_ERRORS_RETURN`).
    comm.barrier();
    if rank == 0 {
        let name = c_path(&shared);
        check(
            unsafe { ffi::MPI_File_delete(name.as_ptr(), info_null) },
            "MPI_File_delete",
        );
        assert!(!shared.exists(), "MPI_File_delete removed the file");
        let rc = unsafe { ffi::MPI_File_delete(name.as_ptr(), info_null) };
        assert_ne!(rc, ffi::RSMPI_SUCCESS(), "deleting a missing file");
        assert_eq!(
            error_class(rc),
            ffi::RSMPI_ERR_NO_SUCH_FILE(),
            "class of deleting a missing file"
        );
    }
    comm.barrier();

    // The effect of each mode, on this rank's own files over MPI_COMM_SELF.
    let (rc, mut fh) = file_open(selfc, &own, create | rdwr);
    check(rc, "MPI_File_open (self)");
    // `preallocate` grows the file to the requested size (`MPI_Offset` by value).
    check(
        unsafe { ffi::MPI_File_set_size(fh, 100) },
        "MPI_File_set_size (100, own file over MPI_COMM_SELF)",
    );
    check(
        unsafe { ffi::MPI_File_preallocate(fh, 200) },
        "MPI_File_preallocate (200, own file over MPI_COMM_SELF)",
    );
    assert_eq!(file_size(fh), 200, "get_size after preallocate");
    check(
        unsafe { ffi::MPI_File_set_size(fh, 16) },
        "MPI_File_set_size (16, own file over MPI_COMM_SELF)",
    );
    file_close(&mut fh);

    // MODE_EXCL: the file exists, so the open fails and writes no handle; a fresh name opens.
    let (rc, fh) = file_open(selfc, &own, create | excl | rdwr);
    assert_ne!(rc, ffi::RSMPI_SUCCESS(), "MODE_EXCL on an existing file");
    assert_eq!(
        error_class(rc),
        ffi::RSMPI_ERR_FILE_EXISTS(),
        "class of MODE_EXCL on an existing file"
    );
    assert_eq!(fh, ffi::RSMPI_FILE_NULL(), "a failed open writes no handle");
    let (rc, mut fh) = file_open(selfc, &fresh, create | excl | rdwr);
    check(rc, "MPI_File_open (EXCL, fresh)");
    file_close(&mut fh);

    // MODE_RDONLY: the amode is reported, a size change fails and leaves the file alone.
    let (rc, mut fh) = file_open(selfc, &own, rdonly);
    check(rc, "MPI_File_open (RDONLY)");
    assert_eq!(file_amode(fh), rdonly, "get_amode of a read-only file");
    assert_eq!(file_size(fh), 16, "size of the existing file");
    let rc = unsafe { ffi::MPI_File_set_size(fh, 4) };
    // Any failure, and no class: the libraries disagree (MPICH reports its `MPI_ERR_READ_ONLY`,
    // 40; Open MPI 5.0.10 reports class 16, `MPI_ERR_OTHER`, not its `MPI_ERR_READ_ONLY`, 45).
    assert_ne!(rc, ffi::RSMPI_SUCCESS(), "set_size on a read-only file");
    assert_eq!(file_size(fh), 16, "a failed set_size leaves the size");
    file_close(&mut fh);
    assert_eq!(
        std::fs::metadata(&own).map(|m| m.len()).ok(),
        Some(16),
        "the length on disk after the failed set_size"
    );

    // MODE_DELETE_ON_CLOSE: the file exists while open and is gone after the close.
    let (rc, mut fh) = file_open(selfc, &doomed, create | rdwr | delete_on_close);
    check(rc, "MPI_File_open (DELETE_ON_CLOSE)");
    assert!(doomed.exists(), "the file exists while it is open");
    file_close(&mut fh);
    assert!(!doomed.exists(), "MODE_DELETE_ON_CLOSE removed the file");

    // MODE_APPEND: the file pointer starts at the end of the file.
    let (rc, mut fh) = file_open(selfc, &own, rdwr);
    check(rc, "MPI_File_open (RDWR)");
    check(
        unsafe { ffi::MPI_File_set_size(fh, 24) },
        "MPI_File_set_size (24, own file over MPI_COMM_SELF)",
    );
    file_close(&mut fh);
    let (rc, mut fh) = file_open(selfc, &own, rdwr | append);
    check(rc, "MPI_File_open (APPEND)");
    assert_eq!(file_position(fh), 24, "MODE_APPEND starts at the end");
    file_close(&mut fh);

    // Non-collective deletes of this rank's files, the last one through the carried call.
    let name = c_path(&own);
    check(
        unsafe { ffi::MPI_File_delete(name.as_ptr(), info_null) },
        "MPI_File_delete",
    );
    assert!(!own.exists(), "MPI_File_delete removed this rank's file");

    // No rank removes a file (the guards) before every rank is done.
    comm.barrier();
}

/// Completes one nonblocking MPI-IO request with `MPI_Wait` and returns its status. The request
/// must be a handle the call wrote (`ho`): `MPI_Wait` frees it and writes `MPI_REQUEST_NULL`.
fn wait_io(request: &mut ffi::MPI_Request, what: &str) -> ffi::MPI_Status {
    assert_ne!(
        *request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: the call wrote a request"
    );
    let mut status = preset_status();
    check(unsafe { ffi::MPI_Wait(request, &mut status) }, what);
    assert_eq!(
        *request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: Wait frees the request"
    );
    status
}

/// The eight nonblocking MPI-IO data-access calls (`MPI_File_iread`, `_iread_all`, `_iread_at`,
/// `_iread_at_all`, `_iwrite`, `_iwrite_all`, `_iwrite_at` and `_iwrite_at_all`), generated with
/// the file by value (kind `f`), `MPI_Offset` by value and the request as `ho`.
///
/// Every rank opens one shared file and sets a byte view (displacement 0, etype and filetype
/// `MPI_BYTE`, so offsets count bytes and `K` `i32` elements are `4 * K` of them). Each of the
/// five calls below gets a region of its own, `K` elements per rank; element `j` of rank `r` in
/// call `c` is `value(r, c, j)`, which differs for every rank, call and index. Steps:
///
/// 1. every rank writes its own regions with `_iwrite_at` (call 0) and `_iwrite_at_all` (call 1);
/// 2. the individual file pointer forms, `MPI_File_seek` then `_iwrite` (call 2) and `_iwrite_all`
///    (call 3);
/// 3. after sync, barrier, sync (MPI-4.1 section 14.6.1) every rank reads the regions of the next
///    rank with `_iread_at`, `_iread_at_all`, and, after a seek, `_iread` and `_iread_all`;
/// 4. two requests outstanding at once, an `_iwrite_at` of a fresh region (call 4) and an
///    `_iread_at` of the next rank's call 1 region, each completed by its own `MPI_Wait`; the
///    fresh regions are read back after another sync, barrier, sync.
///
/// Every request is completed with `MPI_Wait` and the count of the waited status is the number
/// of elements (MPI-4.1 section 14.4.1: for nonblocking routines the status comes from the
/// completion call). The collective forms are called by every rank in the same order (section
/// 14.6.5). Nothing is asserted about when a nonblocking write becomes visible to another rank
/// before the sync-barrier-sync, about `MPI_SOURCE`, `MPI_TAG` and `MPI_ERROR` of the statuses,
/// or about the file pointer after a nonblocking call. No request is passed to `MPI_Waitall`,
/// and `MPI_File_preallocate` is never called. The file is removed by a guard, also when an
/// assertion fails.
fn mpi_io_nonblocking(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    assert!(
        size <= 100,
        "mpi_io_nonblocking: at most 100 ranks (the value layout)"
    );
    let world = comm.as_raw();
    let int32 = ffi::RSMPI_INT32_T();
    let info_null = ffi::RSMPI_INFO_NULL();
    let set = ffi::RSMPI_SEEK_SET();
    let native = b"native\0";

    let shared = shared_temp_path(comm, "rsmpi-native-ionb");
    let _guard = RemoveOnDrop(shared.clone());
    let (rc, mut fh) = file_open(
        world,
        &shared,
        ffi::RSMPI_MODE_CREATE() | ffi::RSMPI_MODE_RDWR(),
    );
    check(rc, "MPI_File_open");
    assert_ne!(fh, ffi::RSMPI_FILE_NULL(), "File_open wrote a handle");
    check(
        unsafe { ffi::MPI_File_set_atomicity(fh, 0) },
        "MPI_File_set_atomicity (nonatomic)",
    );
    check(
        unsafe {
            ffi::MPI_File_set_view(
                fh,
                0,
                ffi::RSMPI_BYTE(),
                ffi::RSMPI_BYTE(),
                native.as_ptr().cast(),
                info_null,
            )
        },
        "MPI_File_set_view (bytes)",
    );

    const K: usize = 5;
    // Values stay below 600_000 for at most 100 ranks, and injective as in `mpi_io`.
    let value = |r: i32, call: usize, j: usize| -> i32 {
        100_000 * (call as i32 + 1) + 1000 * (r + 1) + j as i32
    };
    let region = |call: usize, r: i32| -> ffi::MPI_Offset {
        ((call * size as usize + r as usize) * K * size_of::<i32>()) as ffi::MPI_Offset
    };
    let written = |r: i32, call: usize| -> Vec<i32> { (0..K).map(|j| value(r, call, j)).collect() };
    let next = (rank + 1) % size;
    let k = K as c_int;
    let unread = -1;
    let publish = || {
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (before)");
        comm.barrier();
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (after)");
    };
    let null_request = ffi::RSMPI_REQUEST_NULL();

    // 1. Explicit offsets: `_iwrite_at` (call 0), `_iwrite_at_all` (call 1).
    for (call, collective) in [(0, false), (1, true)] {
        let name = if collective {
            "MPI_File_iwrite_at_all"
        } else {
            "MPI_File_iwrite_at"
        };
        let data = written(rank, call);
        let mut request = null_request;
        let rc = unsafe {
            if collective {
                ffi::MPI_File_iwrite_at_all(
                    fh,
                    region(call, rank),
                    data.as_ptr().cast(),
                    k,
                    int32,
                    &mut request,
                )
            } else {
                ffi::MPI_File_iwrite_at(
                    fh,
                    region(call, rank),
                    data.as_ptr().cast(),
                    k,
                    int32,
                    &mut request,
                )
            }
        };
        check(rc, name);
        let status = wait_io(&mut request, name);
        assert_eq!(counts(&status, int32), (k, k), "{name} counts");
    }

    // 2. The individual file pointer: seek, then `_iwrite` (call 2) and `_iwrite_all` (call 3).
    for (call, collective) in [(2, false), (3, true)] {
        let name = if collective {
            "MPI_File_iwrite_all"
        } else {
            "MPI_File_iwrite"
        };
        assert_eq!(
            file_seek(fh, region(call, rank), set),
            region(call, rank),
            "seek to this rank's region"
        );
        let data = written(rank, call);
        let mut request = null_request;
        let rc = unsafe {
            if collective {
                ffi::MPI_File_iwrite_all(fh, data.as_ptr().cast(), k, int32, &mut request)
            } else {
                ffi::MPI_File_iwrite(fh, data.as_ptr().cast(), k, int32, &mut request)
            }
        };
        check(rc, name);
        let status = wait_io(&mut request, name);
        assert_eq!(counts(&status, int32), (k, k), "{name} counts");
    }
    publish();

    // 3. Reads of the next rank's regions: explicit offsets (calls 0 and 1), then the file
    // pointer after a seek (calls 2 and 3).
    for call in 0..4 {
        let (name, collective, pointer) = match call {
            0 => ("MPI_File_iread_at", false, false),
            1 => ("MPI_File_iread_at_all", true, false),
            2 => ("MPI_File_iread", false, true),
            _ => ("MPI_File_iread_all", true, true),
        };
        if pointer {
            assert_eq!(
                file_seek(fh, region(call, next), set),
                region(call, next),
                "seek to the next rank's region"
            );
        }
        let mut got = [unread; K];
        let mut request = null_request;
        let rc = unsafe {
            match (pointer, collective) {
                (false, false) => ffi::MPI_File_iread_at(
                    fh,
                    region(call, next),
                    got.as_mut_ptr().cast(),
                    k,
                    int32,
                    &mut request,
                ),
                (false, true) => ffi::MPI_File_iread_at_all(
                    fh,
                    region(call, next),
                    got.as_mut_ptr().cast(),
                    k,
                    int32,
                    &mut request,
                ),
                (true, false) => {
                    ffi::MPI_File_iread(fh, got.as_mut_ptr().cast(), k, int32, &mut request)
                }
                (true, true) => {
                    ffi::MPI_File_iread_all(fh, got.as_mut_ptr().cast(), k, int32, &mut request)
                }
            }
        };
        check(rc, name);
        let status = wait_io(&mut request, name);
        assert_eq!(counts(&status, int32), (k, k), "{name} counts");
        assert_eq!(
            got.to_vec(),
            written(next, call),
            "{name}: the next rank's values"
        );
    }

    // 4. Two requests outstanding at once: a write of a fresh region (call 4) and a read of the
    // next rank's call 1 region, which is not touched by any write now.
    let data = written(rank, 4);
    let mut got = [unread; K];
    let mut wreq = null_request;
    let mut rreq = null_request;
    check(
        unsafe {
            ffi::MPI_File_iwrite_at(
                fh,
                region(4, rank),
                data.as_ptr().cast(),
                k,
                int32,
                &mut wreq,
            )
        },
        "MPI_File_iwrite_at (outstanding)",
    );
    check(
        unsafe {
            ffi::MPI_File_iread_at(
                fh,
                region(1, next),
                got.as_mut_ptr().cast(),
                k,
                int32,
                &mut rreq,
            )
        },
        "MPI_File_iread_at (outstanding)",
    );
    assert_ne!(wreq, rreq, "two outstanding requests are distinct handles");
    let rstatus = wait_io(&mut rreq, "MPI_Wait (outstanding read)");
    assert_eq!(counts(&rstatus, int32), (k, k), "outstanding read counts");
    assert_eq!(
        got.to_vec(),
        written(next, 1),
        "outstanding read: the next rank's values"
    );
    let wstatus = wait_io(&mut wreq, "MPI_Wait (outstanding write)");
    assert_eq!(counts(&wstatus, int32), (k, k), "outstanding write counts");
    publish();
    let mut got = [unread; K];
    let mut request = null_request;
    check(
        unsafe {
            ffi::MPI_File_iread_at(
                fh,
                region(4, next),
                got.as_mut_ptr().cast(),
                k,
                int32,
                &mut request,
            )
        },
        "MPI_File_iread_at (fresh region)",
    );
    let status = wait_io(&mut request, "MPI_Wait (fresh region)");
    assert_eq!(counts(&status, int32), (k, k), "fresh region counts");
    assert_eq!(
        got.to_vec(),
        written(next, 4),
        "the fresh region of the next rank"
    );

    file_close(&mut fh);
    comm.barrier();
    if rank == 0 {
        let name = c_path(&shared);
        check(
            unsafe { ffi::MPI_File_delete(name.as_ptr(), info_null) },
            "MPI_File_delete",
        );
        assert!(!shared.exists(), "MPI_File_delete removed the file");
    }
    comm.barrier();
}

/// The four split collective data-access pairs that are not ordered: `MPI_File_read_all_begin` /
/// `_end`, `_read_at_all_begin` / `_end`, `_write_all_begin` / `_end` and `_write_at_all_begin` /
/// `_end`. The `_begin` calls have the file by value (kind `f`) and no status; the `_end` calls
/// write a status (kind `s`).
///
/// Every rank opens one shared file and sets a byte view (displacement 0, etype and filetype
/// `MPI_BYTE`, so offsets count bytes and `K` `i32` elements are `4 * K` of them). Each of the
/// three write calls gets a region of its own, `K` elements per rank; element `j` of rank `r` in
/// call `c` is `value(r, c, j)`, which differs for every rank, call and index. Steps:
///
/// 1. `_write_at_all_begin` (call 0), then a point-to-point exchange of `MPI_Sendrecv` on the
///    scenario's communicator with the values checked, which touches neither the buffer nor the
///    file, then `_write_at_all_end` with a status whose `MPI_Get_count` is the element count;
/// 2. the individual file pointer: `MPI_File_seek`, then `_write_all_begin` / `_end` (call 1) with
///    a status (count checked), and again for call 2 with `MPI_STATUS_IGNORE`;
/// 3. after sync, barrier, sync (MPI-4.1 section 14.6.1) every rank reads the regions of the next
///    rank: `_read_at_all_begin` / `_end` (call 0), then after a seek `_read_all_begin` / `_end`
///    (calls 1 and 2); the count of each status and every value is checked.
///
/// The rules of MPI-4.1 section 14.4.5 the scenario relies on: a file handle has at most one
/// active split collective operation, so every pair is ended before the next begins; no other
/// collective operation on the file handle runs between a begin and its end (the exchange is
/// point-to-point on the communicator, and the syncs, the seeks and the barriers are outside the
/// pairs); the buffer of a begin is not touched until the end; every rank calls the same pairs in
/// the same order; a begin and its end name the same buffer. A matched pair composes one data
/// access for the consistency semantics (section 14.6.1), which is why the reads come after a
/// sync-barrier-sync. Nothing is asserted about when the data of a pair is visible before its
/// end, about whether the begin or the end does the transfer (section 14.4.5 leaves that to the
/// implementation), about the file pointer, or about `MPI_SOURCE`, `MPI_TAG` and `MPI_ERROR` of
/// the statuses. No request exists, so `MPI_Waitall` is never called, and `MPI_File_preallocate`
/// is never called. The file is removed by a guard, also when an assertion fails.
fn mpi_io_split(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    assert!(
        size <= 100,
        "mpi_io_split: at most 100 ranks (the value layout)"
    );
    let world = comm.as_raw();
    let int32 = ffi::RSMPI_INT32_T();
    let info_null = ffi::RSMPI_INFO_NULL();
    let set = ffi::RSMPI_SEEK_SET();
    let native = b"native\0";

    let shared = shared_temp_path(comm, "rsmpi-native-iosplit");
    let _guard = RemoveOnDrop(shared.clone());
    let (rc, mut fh) = file_open(
        world,
        &shared,
        ffi::RSMPI_MODE_CREATE() | ffi::RSMPI_MODE_RDWR(),
    );
    check(rc, "MPI_File_open");
    assert_ne!(fh, ffi::RSMPI_FILE_NULL(), "File_open wrote a handle");
    check(
        unsafe { ffi::MPI_File_set_atomicity(fh, 0) },
        "MPI_File_set_atomicity (nonatomic)",
    );
    check(
        unsafe {
            ffi::MPI_File_set_view(
                fh,
                0,
                ffi::RSMPI_BYTE(),
                ffi::RSMPI_BYTE(),
                native.as_ptr().cast(),
                info_null,
            )
        },
        "MPI_File_set_view (bytes)",
    );

    const K: usize = 5;
    // Values stay below 400_000 for at most 100 ranks, and injective as in `mpi_io`.
    let value = |r: i32, call: usize, j: usize| -> i32 {
        100_000 * (call as i32 + 1) + 1000 * (r + 1) + j as i32
    };
    let region = |call: usize, r: i32| -> ffi::MPI_Offset {
        ((call * size as usize + r as usize) * K * size_of::<i32>()) as ffi::MPI_Offset
    };
    let written = |r: i32, call: usize| -> Vec<i32> { (0..K).map(|j| value(r, call, j)).collect() };
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let k = K as c_int;
    let unread = -1;
    let publish = || {
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (before)");
        comm.barrier();
        check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (after)");
    };

    // 1. `_write_at_all_begin` (call 0), an exchange with the neighbours, `_write_at_all_end`.
    {
        let data = written(rank, 0);
        check(
            unsafe {
                ffi::MPI_File_write_at_all_begin(
                    fh,
                    region(0, rank),
                    data.as_ptr().cast(),
                    k,
                    int32,
                )
            },
            "MPI_File_write_at_all_begin",
        );
        // Work between begin and end that touches neither `data` nor the file.
        let note = |r: i32| -> [i32; 3] { [7_000 + r, 7_100 + 2 * r, 7_200 + 3 * r] };
        let send = note(rank);
        let mut recv = [unread; 3];
        check(
            unsafe {
                ffi::MPI_Sendrecv(
                    send.as_ptr().cast(),
                    3,
                    int32,
                    next,
                    77,
                    recv.as_mut_ptr().cast(),
                    3,
                    int32,
                    prev,
                    77,
                    world,
                    ffi::RSMPI_STATUS_IGNORE(),
                )
            },
            "MPI_Sendrecv between begin and end",
        );
        assert_eq!(recv, note(prev), "the exchange between begin and end");
        let mut status = preset_status();
        check(
            unsafe { ffi::MPI_File_write_at_all_end(fh, data.as_ptr().cast(), &mut status) },
            "MPI_File_write_at_all_end",
        );
        assert_eq!(
            counts(&status, int32),
            (k, k),
            "MPI_File_write_at_all_end counts"
        );
    }

    // 2. The individual file pointer: seek, then `_write_all_begin` / `_end`: call 1 with a
    // status, call 2 with `MPI_STATUS_IGNORE`.
    for call in [1, 2] {
        assert_eq!(
            file_seek(fh, region(call, rank), set),
            region(call, rank),
            "seek to this rank's region"
        );
        let data = written(rank, call);
        check(
            unsafe { ffi::MPI_File_write_all_begin(fh, data.as_ptr().cast(), k, int32) },
            "MPI_File_write_all_begin",
        );
        if call == 1 {
            let mut status = preset_status();
            check(
                unsafe { ffi::MPI_File_write_all_end(fh, data.as_ptr().cast(), &mut status) },
                "MPI_File_write_all_end",
            );
            assert_eq!(
                counts(&status, int32),
                (k, k),
                "MPI_File_write_all_end counts"
            );
        } else {
            check(
                unsafe {
                    ffi::MPI_File_write_all_end(
                        fh,
                        data.as_ptr().cast(),
                        ffi::RSMPI_STATUS_IGNORE(),
                    )
                },
                "MPI_File_write_all_end (STATUS_IGNORE)",
            );
        }
    }
    publish();

    // 3. Reads of the next rank's regions: `_read_at_all` (call 0), then, after a seek,
    // `_read_all` (calls 1 and 2).
    for call in 0..3 {
        let pointer = call > 0;
        let name = if pointer {
            "MPI_File_read_all_end"
        } else {
            "MPI_File_read_at_all_end"
        };
        if pointer {
            assert_eq!(
                file_seek(fh, region(call, next), set),
                region(call, next),
                "seek to the next rank's region"
            );
        }
        let mut got = [unread; K];
        check(
            unsafe {
                if pointer {
                    ffi::MPI_File_read_all_begin(fh, got.as_mut_ptr().cast(), k, int32)
                } else {
                    ffi::MPI_File_read_at_all_begin(
                        fh,
                        region(call, next),
                        got.as_mut_ptr().cast(),
                        k,
                        int32,
                    )
                }
            },
            "a read _begin",
        );
        let mut status = preset_status();
        check(
            unsafe {
                if pointer {
                    ffi::MPI_File_read_all_end(fh, got.as_mut_ptr().cast(), &mut status)
                } else {
                    ffi::MPI_File_read_at_all_end(fh, got.as_mut_ptr().cast(), &mut status)
                }
            },
            name,
        );
        assert_eq!(
            counts(&status, int32),
            (k, k),
            "{name} counts (call {call})"
        );
        assert_eq!(
            got.to_vec(),
            written(next, call),
            "{name}: the next rank's values (call {call})"
        );
    }

    file_close(&mut fh);
    comm.barrier();
    if rank == 0 {
        let name = c_path(&shared);
        check(
            unsafe { ffi::MPI_File_delete(name.as_ptr(), info_null) },
            "MPI_File_delete",
        );
        assert!(!shared.exists(), "MPI_File_delete removed the file");
    }
    comm.barrier();
}

/// Opens the file of one step of `mpi_io_shared` over the scenario's communicator, under a name
/// of its own (one file per step, removed by a guard that `guards` keeps until the scenario
/// ends). With `int_view` the view counts `MPI_INT` elements (displacement 0, etype and filetype
/// `MPI_INT`), else the file keeps its default byte view.
fn shared_step_open(
    comm: &SimpleCommunicator,
    guards: &mut Vec<RemoveOnDrop>,
    step: &str,
    amode: c_int,
    int_view: bool,
) -> (PathBuf, ffi::MPI_File) {
    let path = shared_temp_path(comm, &format!("rsmpi-native-iosh-{step}"));
    guards.push(RemoveOnDrop(path.clone()));
    let (rc, fh) = file_open(comm.as_raw(), &path, amode);
    check(rc, "MPI_File_open");
    assert_ne!(fh, ffi::RSMPI_FILE_NULL(), "File_open wrote a handle");
    if int_view {
        let int = ffi::RSMPI_INT();
        let native = b"native\0";
        check(
            unsafe {
                ffi::MPI_File_set_view(
                    fh,
                    0,
                    int,
                    int,
                    native.as_ptr().cast(),
                    ffi::RSMPI_INFO_NULL(),
                )
            },
            "MPI_File_set_view (ints)",
        );
    }
    (path, fh)
}

/// Closes the file of a step and has rank 0 delete it, then synchronises.
fn shared_step_close(comm: &SimpleCommunicator, fh: &mut ffi::MPI_File, path: &Path) {
    // No rank may still be reading the shared pointer when another one closes the file (see
    // `file_seek_shared`).
    comm.barrier();
    file_close(fh);
    comm.barrier();
    if comm.rank() == 0 {
        let name = c_path(path);
        check(
            unsafe { ffi::MPI_File_delete(name.as_ptr(), ffi::RSMPI_INFO_NULL()) },
            "MPI_File_delete",
        );
        assert!(!path.exists(), "MPI_File_delete removed the file");
    }
    comm.barrier();
}

/// Sync, barrier, sync (MPI-4.1 section 14.6.1): makes the writes of every rank visible to the others.
fn shared_publish(comm: &SimpleCommunicator, fh: ffi::MPI_File) {
    check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (before)");
    comm.barrier();
    check(unsafe { ffi::MPI_File_sync(fh) }, "MPI_File_sync (after)");
}

fn file_position_shared(fh: ffi::MPI_File) -> ffi::MPI_Offset {
    let mut pos: ffi::MPI_Offset = -1;
    check(
        unsafe { ffi::MPI_File_get_position_shared(fh, &mut pos) },
        "MPI_File_get_position_shared",
    );
    pos
}

/// `MPI_File_seek_shared` with a barrier on each side. The call is collective but need not
/// synchronise (MPI-4.1 section 14.4.4 orders the shared-pointer operations only as if they were
/// serialized): ROMIO's `seek_sh.c` (MPICH `v4.3.2`) broadcasts the arguments, has rank 0 set the
/// pointer (L80, L145) and only then enters a barrier (L160), and Open MPI's `sharedfp/sm`
/// (`sharedfp_sm_seek.c`, `v5.0.10`) lets rank 0 set it (L55) before its barrier (L138). Rank 0 can
/// therefore move the pointer while another rank has yet to read it with
/// `MPI_File_get_position_shared`, so every rank must be past its position checks (the first
/// barrier) before the seek, and past the seek (the second) before it uses the pointer. The same
/// holds for any other call that moves the shared pointer: see `shared_step_close` and the
/// barriers after the position checks of the steps.
fn file_seek_shared(
    comm: &SimpleCommunicator,
    fh: ffi::MPI_File,
    offset: ffi::MPI_Offset,
    whence: c_int,
) {
    comm.barrier();
    check(
        unsafe { ffi::MPI_File_seek_shared(fh, offset, whence) },
        "MPI_File_seek_shared",
    );
    comm.barrier();
}

/// The first `n` `MPI_INT` elements of the file, read with `MPI_File_read_at` (the view counts ints).
fn file_image(fh: ffi::MPI_File, n: usize) -> Vec<i32> {
    let mut image = vec![-1i32; n];
    let mut status = preset_status();
    check(
        unsafe {
            ffi::MPI_File_read_at(
                fh,
                0,
                image.as_mut_ptr().cast(),
                n as c_int,
                ffi::RSMPI_INT(),
                &mut status,
            )
        },
        "MPI_File_read_at (the whole file)",
    );
    assert_eq!(
        counts(&status, ffi::RSMPI_INT()),
        (n as c_int, n as c_int),
        "MPI_File_read_at counts"
    );
    image
}

/// `image` must be the blocks of the ranks laid end to end in some order: a block is `lens[r]`
/// elements `value(r, j)`, each rank appears exactly once and the blocks tile `image`. The order
/// is never asserted (the serialization of noncollective shared pointer calls is not
/// deterministic, MPI-4.1 section 14.4.4). Returns the start of every rank's block.
fn check_block_tiling(
    image: &[i32],
    lens: &[usize],
    value: &dyn Fn(i32, usize) -> i32,
) -> Vec<usize> {
    let mut start: Vec<Option<usize>> = vec![None; lens.len()];
    let mut at = 0;
    while at < image.len() {
        let owner = (0..lens.len() as i32)
            .find(|r| image[at] == value(*r, 0))
            .unwrap_or_else(|| panic!("element {at} ({}) opens no rank's block", image[at]));
        let r = owner as usize;
        assert!(start[r].is_none(), "rank {r}'s block appears twice");
        assert!(
            at + lens[r] <= image.len(),
            "rank {r}'s block runs past the file"
        );
        for j in 0..lens[r] {
            assert_eq!(
                image[at + j],
                value(owner, j),
                "rank {r}'s block is contiguous (element {j} at {at})"
            );
        }
        start[r] = Some(at);
        at += lens[r];
    }
    start
        .into_iter()
        .enumerate()
        .map(|(r, s)| s.unwrap_or_else(|| panic!("rank {r}'s block is missing")))
        .collect()
}

/// The shared file pointer and the ordered MPI-IO calls: `MPI_File_read_shared`,
/// `_write_shared`, `_seek_shared`, `_get_position_shared`, `_iread_shared`, `_iwrite_shared`,
/// `_read_ordered`, `_write_ordered` and the split forms `_read_ordered_begin`/`_end` and
/// `_write_ordered_begin`/`_end`, and the constants `RSMPI_MODE_WRONLY`, `_UNIQUE_OPEN`,
/// `_SEQUENTIAL` and `RSMPI_DISPLACEMENT_CURRENT`. Every step has a file of its own, opened over
/// the scenario's communicator with a view of `MPI_INT` elements (step G: the default byte view
/// first), and every rank `r` owns `r + 1` elements (the lengths differ, so a block's place
/// depends on the lower ranks); element `j` of rank `r` is `value(r, j)`, which differs for
/// every rank and index.
///
/// A. Shared against individual pointer: rank 0 writes with `MPI_File_write_shared`, then on
///    every rank `get_position_shared` is the count and the individual `MPI_File_get_position` is
///    still 0 (MPI-4.1 section 14.4.4: the shared pointer is separate from the individual ones).
/// B. Every rank writes its block with `write_shared`. The standard serializes the calls in an
///    order that is not deterministic (section 14.4.4), so nothing is asserted about the order:
///    rank 0 reads the file and checks that each rank's block appears once, whole, and that the
///    blocks tile the file; the pointer is the total.
/// C. `seek_shared` with `SEEK_SET`, `SEEK_CUR` and `SEEK_END` (the same arguments on every rank,
///    the expected position computed in `i64`), each followed by a `read_shared` on rank 0 only.
/// D. `write_ordered` (section 14.4.4: the blocks in rank order): the exact layout of the file,
///    the pointer after, then `seek_shared(0)` and `read_ordered` with the same lengths, which
///    gives each rank its own block.
/// E. The same with `write_ordered_begin`/`_end` and `read_ordered_begin`/`_end`; the buffers are
///    not touched between a begin and its end (section 14.4.5).
/// F. `iwrite_shared` and `iread_shared`, each completed with `MPI_Wait`: one writer (as A), then
///    every rank writes (as B), then every rank reads its own number of elements from the
///    rewound pointer; the reads' places are not asserted, only that they tile the file.
/// G. A file opened with `MODE_SEQUENTIAL` (section 14.2.1: erroneous with `MODE_RDWR`, so write
///    only, then read only): `write_ordered`, `MPI_File_set_view` with `MPI_DISPLACEMENT_CURRENT`
///    (section 14.3: the displacement becomes the position of the shared pointer, which
///    `MPI_File_get_view` reports in bytes), a second `write_ordered`, and `read_ordered` of both
///    after a reopen. `seek_shared` and `get_position_shared` are erroneous on such a file and are
///    not called on it.
/// H. `MODE_UNIQUE_OPEN`: the amode is read back. This is all MPI shows: the mode is a promise
///    of the user that no other open of the file exists, and the standard defines no effect
///    (section 14.2.1).
///
/// Nothing is asserted about the individual pointer after a shared call (only in A, where the
/// standard separates them), about when a nonblocking write becomes visible before the
/// sync-barrier-sync, or about `MPI_SOURCE`, `MPI_TAG` and `MPI_ERROR` of the statuses. No error
/// handler is changed.
fn mpi_io_shared(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    assert!(
        size <= 100,
        "mpi_io_shared: at most 100 ranks (the value layout)"
    );
    let int = ffi::RSMPI_INT();
    let (create, rdonly, rdwr, wronly, sequential, unique_open) = (
        ffi::RSMPI_MODE_CREATE(),
        ffi::RSMPI_MODE_RDONLY(),
        ffi::RSMPI_MODE_RDWR(),
        ffi::RSMPI_MODE_WRONLY(),
        ffi::RSMPI_MODE_SEQUENTIAL(),
        ffi::RSMPI_MODE_UNIQUE_OPEN(),
    );
    let (set, cur, end) = (
        ffi::RSMPI_SEEK_SET(),
        ffi::RSMPI_SEEK_CUR(),
        ffi::RSMPI_SEEK_END(),
    );
    let me = rank as usize;
    let ranks = size as usize;
    // Rank `r` writes `len(r)` elements: `1 + r` in most steps. `value` is the element `j` of rank
    // `r` in round `round` (below 400_000 for at most 100 ranks and two rounds).
    let lens: Vec<usize> = (0..ranks).map(|r| r + 1).collect();
    let total: usize = lens.iter().sum();
    let value =
        |round: i32, r: i32, j: usize| -> i32 { 100_000 * round + 1000 * (r + 1) + j as i32 };
    let block = |round: i32, r: usize, len: usize| -> Vec<i32> {
        (0..len).map(|j| value(round, r as i32, j)).collect()
    };
    let offset_of = |lens: &[usize], r: usize| -> usize { lens[..r].iter().sum() };
    let unread = -1;
    let mut guards: Vec<RemoveOnDrop> = Vec::new();

    // A. Shared against individual pointer.
    {
        let (path, mut fh) = shared_step_open(comm, &mut guards, "a", create | rdwr, true);
        let k = 3usize;
        if rank == 0 {
            let data = block(0, 0, k);
            let mut status = preset_status();
            check(
                unsafe {
                    ffi::MPI_File_write_shared(
                        fh,
                        data.as_ptr().cast(),
                        k as c_int,
                        int,
                        &mut status,
                    )
                },
                "MPI_File_write_shared",
            );
            assert_eq!(
                counts(&status, int),
                (k as c_int, k as c_int),
                "write_shared counts"
            );
        }
        shared_publish(comm, fh);
        assert_eq!(
            file_position_shared(fh),
            k as ffi::MPI_Offset,
            "A: the shared pointer after rank 0's write_shared"
        );
        assert_eq!(
            file_position(fh),
            0,
            "A: the individual pointer is not the shared one"
        );
        shared_step_close(comm, &mut fh, &path);
    }

    // B. Every rank write_shared: no order asserted.
    {
        let (path, mut fh) = shared_step_open(comm, &mut guards, "b", create | rdwr, true);
        let data = block(0, me, lens[me]);
        let mut status = preset_status();
        check(
            unsafe {
                ffi::MPI_File_write_shared(
                    fh,
                    data.as_ptr().cast(),
                    lens[me] as c_int,
                    int,
                    &mut status,
                )
            },
            "MPI_File_write_shared",
        );
        assert_eq!(
            counts(&status, int),
            (lens[me] as c_int, lens[me] as c_int),
            "B: write_shared counts"
        );
        shared_publish(comm, fh);
        assert_eq!(
            file_position_shared(fh),
            total as ffi::MPI_Offset,
            "B: the shared pointer is the total"
        );
        if rank == 0 {
            let image = file_image(fh, total);
            check_block_tiling(&image, &lens, &|r, j| value(0, r, j));
        }
        shared_step_close(comm, &mut fh, &path);
    }

    // C. seek_shared with the three whences, and read_shared on rank 0.
    {
        let (path, mut fh) = shared_step_open(comm, &mut guards, "c", create | rdwr, true);
        let n = 16usize;
        let content = |i: usize| -> i32 { 5000 + i as i32 };
        if rank == 0 {
            let data: Vec<i32> = (0..n).map(content).collect();
            let mut status = preset_status();
            check(
                unsafe {
                    ffi::MPI_File_write_at(
                        fh,
                        0,
                        data.as_ptr().cast(),
                        n as c_int,
                        int,
                        &mut status,
                    )
                },
                "MPI_File_write_at",
            );
        }
        shared_publish(comm, fh);
        let mut expected: i64 = 0;
        for (step, (offset, whence)) in [(4i64, set), (2, cur), (-3, end)].into_iter().enumerate() {
            expected = if whence == set {
                offset
            } else if whence == cur {
                expected + offset
            } else {
                n as i64 + offset
            };
            file_seek_shared(comm, fh, offset, whence);
            assert_eq!(
                file_position_shared(fh),
                expected,
                "C: the shared pointer after seek {step}"
            );
            comm.barrier();
            let take = 3usize.min(n - expected as usize);
            if rank == 0 {
                let mut got = vec![unread; take];
                let mut status = preset_status();
                check(
                    unsafe {
                        ffi::MPI_File_read_shared(
                            fh,
                            got.as_mut_ptr().cast(),
                            take as c_int,
                            int,
                            &mut status,
                        )
                    },
                    "MPI_File_read_shared",
                );
                assert_eq!(
                    counts(&status, int),
                    (take as c_int, take as c_int),
                    "C: read_shared counts (seek {step})"
                );
                let want: Vec<i32> = (0..take).map(|j| content(expected as usize + j)).collect();
                assert_eq!(got, want, "C: read_shared values (seek {step})");
            }
            comm.barrier();
            expected += take as i64;
            assert_eq!(
                file_position_shared(fh),
                expected,
                "C: the shared pointer after read_shared {step}"
            );
            comm.barrier();
        }
        assert_eq!(expected, n as i64, "C: the last read ends at the end");
        shared_step_close(comm, &mut fh, &path);
    }

    // D and E. Ordered, blocking (D) and split (E): the exact layout, then read back.
    for split in [false, true] {
        let name = if split { "E" } else { "D" };
        let round = i32::from(split) + 1;
        let (path, mut fh) =
            shared_step_open(comm, &mut guards, &name.to_lowercase(), create | rdwr, true);
        let data = block(round, me, lens[me]);
        let count = lens[me] as c_int;
        let mut status = preset_status();
        if split {
            check(
                unsafe { ffi::MPI_File_write_ordered_begin(fh, data.as_ptr().cast(), count, int) },
                "MPI_File_write_ordered_begin",
            );
            check(
                unsafe { ffi::MPI_File_write_ordered_end(fh, data.as_ptr().cast(), &mut status) },
                "MPI_File_write_ordered_end",
            );
        } else {
            check(
                unsafe {
                    ffi::MPI_File_write_ordered(fh, data.as_ptr().cast(), count, int, &mut status)
                },
                "MPI_File_write_ordered",
            );
        }
        assert_eq!(counts(&status, int), (count, count), "{name}: write counts");
        shared_publish(comm, fh);
        assert_eq!(
            file_position_shared(fh),
            total as ffi::MPI_Offset,
            "{name}: the shared pointer after the ordered write"
        );
        // The layout: the blocks in rank order.
        let layout: Vec<i32> = (0..ranks).flat_map(|r| block(round, r, lens[r])).collect();
        let own = offset_of(&lens, me);
        let image = file_image(fh, total);
        assert_eq!(image, layout, "{name}: the ordered layout");
        assert_eq!(
            &image[own..own + lens[me]],
            &data[..],
            "{name}: this rank's block is at the offset the lower ranks leave"
        );

        // Read it back from the start: each rank gets its own block.
        file_seek_shared(comm, fh, 0, set);
        let mut got = vec![unread; lens[me]];
        let mut status = preset_status();
        if split {
            check(
                unsafe {
                    ffi::MPI_File_read_ordered_begin(fh, got.as_mut_ptr().cast(), count, int)
                },
                "MPI_File_read_ordered_begin",
            );
            check(
                unsafe { ffi::MPI_File_read_ordered_end(fh, got.as_mut_ptr().cast(), &mut status) },
                "MPI_File_read_ordered_end",
            );
        } else {
            check(
                unsafe {
                    ffi::MPI_File_read_ordered(fh, got.as_mut_ptr().cast(), count, int, &mut status)
                },
                "MPI_File_read_ordered",
            );
        }
        assert_eq!(counts(&status, int), (count, count), "{name}: read counts");
        assert_eq!(
            got, data,
            "{name}: read_ordered gives each rank its own block"
        );
        comm.barrier();
        assert_eq!(
            file_position_shared(fh),
            total as ffi::MPI_Offset,
            "{name}: the shared pointer after the ordered read"
        );
        shared_step_close(comm, &mut fh, &path);
    }

    // F. Nonblocking shared pointer calls.
    {
        // One writer, as A.
        let (path, mut fh) = shared_step_open(comm, &mut guards, "f1", create | rdwr, true);
        let k = 3usize;
        if rank == 0 {
            let data = block(0, 0, k);
            let mut request = ffi::RSMPI_REQUEST_NULL();
            check(
                unsafe {
                    ffi::MPI_File_iwrite_shared(
                        fh,
                        data.as_ptr().cast(),
                        k as c_int,
                        int,
                        &mut request,
                    )
                },
                "MPI_File_iwrite_shared",
            );
            let status = wait_io(&mut request, "MPI_Wait (iwrite_shared)");
            assert_eq!(
                counts(&status, int),
                (k as c_int, k as c_int),
                "F: iwrite_shared counts"
            );
        }
        shared_publish(comm, fh);
        assert_eq!(
            file_position_shared(fh),
            k as ffi::MPI_Offset,
            "F: the shared pointer after one iwrite_shared"
        );
        assert_eq!(file_position(fh), 0, "F: the individual pointer stays at 0");
        shared_step_close(comm, &mut fh, &path);

        // Every rank, as B, then every rank reads.
        let (path, mut fh) = shared_step_open(comm, &mut guards, "f2", create | rdwr, true);
        let data = block(0, me, lens[me]);
        let mut request = ffi::RSMPI_REQUEST_NULL();
        check(
            unsafe {
                ffi::MPI_File_iwrite_shared(
                    fh,
                    data.as_ptr().cast(),
                    lens[me] as c_int,
                    int,
                    &mut request,
                )
            },
            "MPI_File_iwrite_shared",
        );
        let status = wait_io(&mut request, "MPI_Wait (iwrite_shared)");
        assert_eq!(
            counts(&status, int),
            (lens[me] as c_int, lens[me] as c_int),
            "F: iwrite_shared counts"
        );
        shared_publish(comm, fh);
        assert_eq!(
            file_position_shared(fh),
            total as ffi::MPI_Offset,
            "F: the shared pointer is the total"
        );
        let image = file_image(fh, total);
        check_block_tiling(&image, &lens, &|r, j| value(0, r, j));

        file_seek_shared(comm, fh, 0, set);
        let mut got = vec![unread; lens[me]];
        let mut request = ffi::RSMPI_REQUEST_NULL();
        check(
            unsafe {
                ffi::MPI_File_iread_shared(
                    fh,
                    got.as_mut_ptr().cast(),
                    lens[me] as c_int,
                    int,
                    &mut request,
                )
            },
            "MPI_File_iread_shared",
        );
        let status = wait_io(&mut request, "MPI_Wait (iread_shared)");
        assert_eq!(
            counts(&status, int),
            (lens[me] as c_int, lens[me] as c_int),
            "F: iread_shared counts"
        );
        // Where each rank read is not defined; the reads must tile the file. Every element of the
        // file is unique, so the first one gives the place.
        let place = image.iter().position(|v| *v == got[0]).unwrap_or_else(|| {
            panic!(
                "F: iread_shared returned {} which is not in the file",
                got[0]
            )
        });
        assert_eq!(
            &image[place..place + lens[me]],
            &got[..],
            "F: iread_shared returned a contiguous run of the file"
        );
        let mut places = vec![-1i32; ranks];
        comm.all_gather_into(&(place as i32), &mut places[..]);
        let mut order: Vec<usize> = (0..ranks).collect();
        order.sort_by_key(|r| places[*r]);
        let mut at = 0usize;
        for r in order {
            assert_eq!(
                places[r] as usize, at,
                "F: the reads tile the file (rank {r})"
            );
            at += lens[r];
        }
        assert_eq!(at, total, "F: the reads cover the file");
        comm.barrier();
        assert_eq!(
            file_position_shared(fh),
            total as ffi::MPI_Offset,
            "F: the shared pointer after the reads"
        );
        shared_step_close(comm, &mut fh, &path);
    }

    // G. A sequential file: write only, then read only.
    {
        let lens2: Vec<usize> = (0..ranks).map(|r| ranks - r).collect();
        let write_mode = create | wronly | sequential;
        let (path, mut fh) = shared_step_open(comm, &mut guards, "g", write_mode, false);
        assert_eq!(
            file_amode(fh),
            write_mode,
            "G: get_amode of the sequential file"
        );
        let ordered_write = |fh: ffi::MPI_File, round: i32, lens: &[usize]| {
            let data = block(round, me, lens[me]);
            let count = lens[me] as c_int;
            let mut status = preset_status();
            check(
                unsafe {
                    ffi::MPI_File_write_ordered(fh, data.as_ptr().cast(), count, int, &mut status)
                },
                "MPI_File_write_ordered (sequential)",
            );
            assert_eq!(counts(&status, int), (count, count), "G: write counts");
        };
        // The default view counts bytes, so after the first write the shared pointer is
        // `4 * total` bytes (the lengths of every rank, an `MPI_INT` being 4 bytes).
        ordered_write(fh, 0, &lens);
        comm.barrier();
        let native = b"native\0";
        check(
            unsafe {
                ffi::MPI_File_set_view(
                    fh,
                    ffi::RSMPI_DISPLACEMENT_CURRENT(),
                    int,
                    int,
                    native.as_ptr().cast(),
                    ffi::RSMPI_INFO_NULL(),
                )
            },
            "MPI_File_set_view (DISPLACEMENT_CURRENT)",
        );
        let (mut disp, mut etype, mut filetype): (
            ffi::MPI_Offset,
            ffi::MPI_Datatype,
            ffi::MPI_Datatype,
        ) = (-1, ffi::RSMPI_DATATYPE_NULL(), ffi::RSMPI_DATATYPE_NULL());
        let mut datarep = [1 as c_char; ffi::RSMPI_MAX_DATAREP_STRING + 1];
        check(
            unsafe {
                ffi::MPI_File_get_view(
                    fh,
                    &mut disp,
                    &mut etype,
                    &mut filetype,
                    datarep.as_mut_ptr(),
                )
            },
            "MPI_File_get_view",
        );
        assert_eq!(
            disp,
            (size_of::<i32>() * total) as ffi::MPI_Offset,
            "G: DISPLACEMENT_CURRENT sets the displacement to the shared pointer, in bytes"
        );
        assert_eq!((etype, filetype), (int, int), "G: the new view");
        // The new view starts the pointers at 0, relative to the displacement.
        ordered_write(fh, 1, &lens2);
        file_close(&mut fh);
        comm.barrier();

        let read_mode = rdonly | sequential;
        let (rc, mut fh) = file_open(comm.as_raw(), &path, read_mode);
        check(rc, "MPI_File_open (sequential, read only)");
        assert_eq!(file_amode(fh), read_mode, "G: get_amode on reopen");
        for (round, lens) in [(0, &lens), (1, &lens2)] {
            let count = lens[me] as c_int;
            let mut got = vec![unread; lens[me]];
            let mut status = preset_status();
            check(
                unsafe {
                    ffi::MPI_File_read_ordered(fh, got.as_mut_ptr().cast(), count, int, &mut status)
                },
                "MPI_File_read_ordered (sequential)",
            );
            assert_eq!(counts(&status, int), (count, count), "G: read counts");
            assert_eq!(
                got,
                block(round, me, lens[me]),
                "G: read_ordered of batch {round}"
            );
        }
        shared_step_close(comm, &mut fh, &path);
    }

    // H. UNIQUE_OPEN: the amode round trip is all MPI shows of it.
    {
        let mode = create | rdwr | unique_open;
        let (path, mut fh) = shared_step_open(comm, &mut guards, "h", mode, false);
        assert_eq!(file_amode(fh), mode, "H: get_amode with MODE_UNIQUE_OPEN");
        shared_step_close(comm, &mut fh, &path);
    }

    // I. The values of the four constants in the loaded family, from the headers the rows of
    // `consts.rs` cite. This runs last, so that a wrong row shows first as what the library does
    // with it in the steps above. The standard-ABI family has no lane: its values are cited only.
    {
        let family = ffi::loader::library()
            .expect("the MPI library of the scenario is loaded")
            .family;
        let (wronly_v, unique_v, sequential_v, current_v): (c_int, c_int, c_int, ffi::MPI_Offset) =
            match family {
                ffi::detect::Family::Mpich | ffi::detect::Family::OpenMpi => {
                    (4, 32, 256, -54_278_278)
                }
                ffi::detect::Family::StandardAbi => (256, 128, 64, -1),
            };
        assert_eq!(wronly, wronly_v, "I: MODE_WRONLY in {}", family.name());
        assert_eq!(
            unique_open,
            unique_v,
            "I: MODE_UNIQUE_OPEN in {}",
            family.name()
        );
        assert_eq!(
            sequential,
            sequential_v,
            "I: MODE_SEQUENTIAL in {}",
            family.name()
        );
        assert_eq!(
            ffi::RSMPI_DISPLACEMENT_CURRENT(),
            current_v,
            "I: DISPLACEMENT_CURRENT in {}",
            family.name()
        );
    }
}

// ---------------------------------------------------------------------------------------------
// One-sided windows: scenario `rma_windows`.
// ---------------------------------------------------------------------------------------------

/// A rank-tagged value of the one-sided scenario: `round` and `j` tell the writes of one rank
/// apart, `r + 1` the ranks (at most 100 of them, so the values do not overlap).
fn rma_tag(round: i32, r: c_int, j: c_int) -> i32 {
    100_000 * round + 1000 * (r + 1) + j
}

/// The initial content of element `i` of the window of rank `r`: negative, so it is never a tag,
/// and different for every rank and position.
fn rma_init(r: c_int, i: usize) -> i32 {
    -(1000 * (r + 1) + i as i32)
}

/// A rank-tagged buffer of `n` elements for a window over memory the caller owns.
fn rma_buffer(rank: c_int, n: usize) -> Vec<i32> {
    (0..n).map(|i| rma_init(rank, i)).collect()
}

/// `MPI_Win_create` over `mem` with a displacement unit of one `i32`. The window starts as
/// `MPI_WIN_NULL`, so a dropped write-back shows.
fn rma_create(comm: &SimpleCommunicator, mem: &mut [i32]) -> ffi::MPI_Win {
    let mut win = ffi::RSMPI_WIN_NULL();
    check(
        unsafe {
            ffi::MPI_Win_create(
                mem.as_mut_ptr().cast(),
                std::mem::size_of_val(mem) as ffi::MPI_Aint,
                size_of::<i32>() as c_int,
                ffi::RSMPI_INFO_NULL(),
                comm.as_raw(),
                &mut win,
            )
        },
        "MPI_Win_create",
    );
    assert_ne!(win, ffi::RSMPI_WIN_NULL(), "Win_create wrote a window");
    win
}

/// `MPI_Win_free`, which sets the handle to `MPI_WIN_NULL` (MPI-4.1 section 12.2.5).
fn rma_free(win: &mut ffi::MPI_Win) {
    check(unsafe { ffi::MPI_Win_free(win) }, "MPI_Win_free");
    assert_eq!(
        *win,
        ffi::RSMPI_WIN_NULL(),
        "Win_free writes MPI_WIN_NULL back"
    );
}

/// The window attributes of MPI-4.1 section 12.2.6, each read through the pointer type Table 12.1
/// gives: `WIN_BASE` is the base address itself (`void *`), `WIN_SIZE` points to an `MPI_Aint`, the
/// other three point to an `int`. `flag` is true each time.
struct WinAttrs {
    base: usize,
    size: ffi::MPI_Aint,
    disp_unit: c_int,
    flavor: c_int,
    model: c_int,
}

fn rma_attribute(win: ffi::MPI_Win, key: c_int, what: &str) -> *mut c_void {
    let mut value: *mut c_void = ptr::null_mut();
    let mut flag: c_int = 0;
    check(
        unsafe {
            ffi::MPI_Win_get_attr(win, key, (&mut value as *mut *mut c_void).cast(), &mut flag)
        },
        what,
    );
    assert_ne!(flag, 0, "{what}: flag");
    value
}

fn rma_attributes(win: ffi::MPI_Win) -> WinAttrs {
    let base = rma_attribute(win, ffi::RSMPI_WIN_BASE(), "Win_get_attr(WIN_BASE)") as usize;
    let size = rma_attribute(win, ffi::RSMPI_WIN_SIZE(), "Win_get_attr(WIN_SIZE)");
    let disp_unit = rma_attribute(
        win,
        ffi::RSMPI_WIN_DISP_UNIT(),
        "Win_get_attr(WIN_DISP_UNIT)",
    );
    let flavor = rma_attribute(
        win,
        ffi::RSMPI_WIN_CREATE_FLAVOR(),
        "Win_get_attr(WIN_CREATE_FLAVOR)",
    );
    let model = rma_attribute(win, ffi::RSMPI_WIN_MODEL(), "Win_get_attr(WIN_MODEL)");
    for (name, p) in [
        ("WIN_SIZE", size),
        ("WIN_DISP_UNIT", disp_unit),
        ("WIN_CREATE_FLAVOR", flavor),
        ("WIN_MODEL", model),
    ] {
        assert!(!p.is_null(), "{name} points to its value");
    }
    unsafe {
        WinAttrs {
            base,
            size: *size.cast::<ffi::MPI_Aint>(),
            disp_unit: *disp_unit.cast::<c_int>(),
            flavor: *flavor.cast::<c_int>(),
            model: *model.cast::<c_int>(),
        }
    }
}

/// The handler of `win`, released again (the handle `MPI_Win_get_errhandler` returns is a new
/// reference, also for the predefined handlers, like the one of a file).
fn rma_errhandler(win: ffi::MPI_Win) -> ffi::MPI_Errhandler {
    let mut handler: ffi::MPI_Errhandler = 0;
    check(
        unsafe { ffi::MPI_Win_get_errhandler(win, &mut handler) },
        "MPI_Win_get_errhandler",
    );
    assert_ne!(
        handler,
        ffi::RSMPI_ERRHANDLER_NULL(),
        "Win_get_errhandler wrote a handle"
    );
    let seen = handler;
    check(
        unsafe { ffi::MPI_Errhandler_free(&mut handler) },
        "MPI_Errhandler_free",
    );
    seen
}

fn rma_put(win: ffi::MPI_Win, values: &[i32], target: c_int, disp: usize) {
    let int = ffi::RSMPI_INT();
    check(
        unsafe {
            ffi::MPI_Put(
                values.as_ptr().cast(),
                values.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                values.len() as c_int,
                int,
                win,
            )
        },
        "MPI_Put",
    );
}

fn rma_get(win: ffi::MPI_Win, out: &mut [i32], target: c_int, disp: usize) {
    let int = ffi::RSMPI_INT();
    check(
        unsafe {
            ffi::MPI_Get(
                out.as_mut_ptr().cast(),
                out.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                out.len() as c_int,
                int,
                win,
            )
        },
        "MPI_Get",
    );
}

/// Reads `out.len()` elements of the window of `target` from displacement `disp`, through
/// `MPI_Get` under a shared lock. After the writers' unlock and a barrier this is the one way the
/// scenario reads a remote update: a plain load of window memory is not promised to show it under
/// `MPI_WIN_SEPARATE` (MPI-4.1 section 12.7).
fn rma_locked_get(win: ffi::MPI_Win, out: &mut [i32], target: c_int, disp: usize) {
    check(
        unsafe { ffi::MPI_Win_lock(ffi::RSMPI_LOCK_SHARED(), target, 0, win) },
        "MPI_Win_lock (shared)",
    );
    rma_get(win, out, target, disp);
    check(
        unsafe { ffi::MPI_Win_unlock(target, win) },
        "MPI_Win_unlock",
    );
}

/// `rma_windows`: one-sided communication over windows, `MPI_Win_create` and `MPI_Win_allocate`
/// through the passive and the two active synchronisations. Needs 2 to 100 ranks (the tagged
/// values). Each step frees its window and checks the handle is `MPI_WIN_NULL` afterwards, and
/// every checked value is read where the standard promises it: through `MPI_Get` for a remote
/// update, and through a local load only after the `MPI_Win_wait` or `MPI_Win_test` that ends a
/// post-start-complete-wait exposure (section 12.7, rule 6). The assertion arguments are hints and
/// only values that are true are passed; no effect of a hint is asserted. No error handler of
/// the communicator is changed; step C sets one on its own window, which it frees.
fn rma_windows(comm: &SimpleCommunicator) {
    let size = comm.size();
    assert!(
        (2..=100).contains(&size),
        "rma_windows: 2 to 100 ranks (the value layout)"
    );
    rma_step_create_attributes(comm);
    rma_step_allocate(comm);
    rma_step_queries(comm);
    rma_step_fence(comm);
    rma_step_pscw(comm);
    rma_step_lock(comm);
}

/// A. `MPI_Win_create` over a rank-local buffer of `4 + rank` elements and the five attributes
/// (section 12.2.6).
fn rma_step_create_attributes(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let n = 4 + rank as usize;
    let mut mem = rma_buffer(rank, n);
    let mut win = rma_create(comm, &mut mem);
    let a = rma_attributes(win);
    assert_eq!(a.base, mem.as_ptr() as usize, "A: WIN_BASE is the buffer");
    assert_eq!(
        a.size,
        (n * size_of::<i32>()) as ffi::MPI_Aint,
        "A: WIN_SIZE is the byte size of this rank's buffer"
    );
    assert_eq!(
        a.disp_unit,
        size_of::<i32>() as c_int,
        "A: WIN_DISP_UNIT is the unit passed to Win_create"
    );
    assert_eq!(
        a.flavor,
        ffi::RSMPI_WIN_FLAVOR_CREATE(),
        "A: WIN_CREATE_FLAVOR of Win_create"
    );
    assert!(
        a.model == ffi::RSMPI_WIN_SEPARATE() || a.model == ffi::RSMPI_WIN_UNIFIED(),
        "A: WIN_MODEL {} is SEPARATE or UNIFIED",
        a.model
    );
    rma_free(&mut win);
}

/// B. `MPI_Win_allocate` with `8 * (rank + 1)` bytes on each rank.
fn rma_step_allocate(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let bytes = 8 * (rank as usize + 1);
    let mut baseptr: *mut c_void = ptr::null_mut();
    let mut win = ffi::RSMPI_WIN_NULL();
    check(
        unsafe {
            ffi::MPI_Win_allocate(
                bytes as ffi::MPI_Aint,
                size_of::<i32>() as c_int,
                ffi::RSMPI_INFO_NULL(),
                comm.as_raw(),
                (&mut baseptr as *mut *mut c_void).cast(),
                &mut win,
            )
        },
        "MPI_Win_allocate",
    );
    assert_ne!(win, ffi::RSMPI_WIN_NULL(), "Win_allocate wrote a window");
    assert!(!baseptr.is_null(), "B: Win_allocate wrote the base pointer");
    let a = rma_attributes(win);
    assert_eq!(a.base, baseptr as usize, "B: WIN_BASE is the allocation");
    assert_eq!(
        a.size, bytes as ffi::MPI_Aint,
        "B: WIN_SIZE is this rank's size"
    );
    assert_eq!(a.disp_unit, size_of::<i32>() as c_int, "B: WIN_DISP_UNIT");
    assert_eq!(
        a.flavor,
        ffi::RSMPI_WIN_FLAVOR_ALLOCATE(),
        "B: WIN_CREATE_FLAVOR of Win_allocate"
    );
    assert!(
        a.model == ffi::RSMPI_WIN_SEPARATE() || a.model == ffi::RSMPI_WIN_UNIFIED(),
        "B: WIN_MODEL {} is SEPARATE or UNIFIED",
        a.model
    );
    rma_free(&mut win);
}

/// C. The group, the info and the error handler of a window (sections 12.2.6, 12.2.7 and 9.3). The
/// default handler of a window is `MPI_ERRORS_ARE_FATAL` (section 12.6.1); after
/// `MPI_Win_set_errhandler` the window reports the handler set. Both returned handles are freed.
fn rma_step_queries(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let mut mem = rma_buffer(rank, 4);
    let mut win = rma_create(comm, &mut mem);

    // The group of the window is the group of the communicator it was created over.
    let from_comm = new_group(
        |g| unsafe { ffi::MPI_Comm_group(comm.as_raw(), g) },
        "MPI_Comm_group",
    );
    let from_win = new_group(
        |g| unsafe { ffi::MPI_Win_get_group(win, g) },
        "MPI_Win_get_group",
    );
    let mut relation: c_int = -1;
    check(
        unsafe { ffi::MPI_Group_compare(from_win.as_raw(), from_comm.as_raw(), &mut relation) },
        "MPI_Group_compare",
    );
    assert_eq!(
        relation,
        ffi::RSMPI_IDENT(),
        "C: the window's group is the communicator's"
    );
    drop(from_win);
    drop(from_comm);

    // The info is a new object that must be freed. The hints a window reports differ per
    // library, so only that it is an info object with a count is asserted.
    let mut info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Win_get_info(win, &mut info) },
        "MPI_Win_get_info",
    );
    assert_ne!(
        info,
        ffi::RSMPI_INFO_NULL(),
        "C: Win_get_info wrote a handle"
    );
    let mut nkeys: Count = -1;
    check(
        unsafe { ffi::MPI_Info_get_nkeys(info, &mut nkeys) },
        "MPI_Info_get_nkeys on the window's info",
    );
    assert!(nkeys >= 0, "C: the window's info has a key count");
    check(unsafe { ffi::MPI_Info_free(&mut info) }, "MPI_Info_free");
    assert_eq!(
        info,
        ffi::RSMPI_INFO_NULL(),
        "C: Info_free writes INFO_NULL"
    );

    assert_eq!(
        rma_errhandler(win),
        ffi::RSMPI_ERRORS_ARE_FATAL(),
        "C: a window starts with MPI_ERRORS_ARE_FATAL (section 12.6.1)"
    );
    check(
        unsafe { ffi::MPI_Win_set_errhandler(win, ffi::RSMPI_ERRORS_RETURN()) },
        "MPI_Win_set_errhandler",
    );
    assert_eq!(
        rma_errhandler(win),
        ffi::RSMPI_ERRORS_RETURN(),
        "C: the window reports the handler set on it"
    );
    rma_free(&mut win);
}

/// D. Fence epochs over a window of `3 * size` elements: the first `2 * size` take two-element
/// puts (rank `s` writes `[2s, 2s + 2)` of rank `s + 1`), the last `size` take one accumulate each
/// (rank `s` adds to element `2 * size + s` of rank `s + 1`). Every location is written by one
/// origin in one epoch and read in another, never both in the same epoch (the result of such
/// accesses is undefined, section 12.7). The four epochs are: puts, a get of the predecessor's
/// put, accumulates, a get of the own window. The own window is read through `MPI_Get` to the
/// own rank, not by a local load.
///
/// The assertions are true where they are passed: the get epoch starts with `NOSTORE | NOPUT`
/// (no local store since the previous fence and no put or accumulate until the next one), the
/// first fence has `NOPRECEDE` and the last `NOSUCCEED`, each on every rank.
fn rma_step_fence(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let (me, ranks) = (rank as usize, size as usize);
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let prev_prev = (prev + size - 1) % size;
    let sum = ffi::RSMPI_SUM();
    let int = ffi::RSMPI_INT();
    let len = 3 * ranks;
    let mut mem = rma_buffer(rank, len);
    let mut win = rma_create(comm, &mut mem);
    let fence = |assert: c_int, what: &str| {
        check(unsafe { ffi::MPI_Win_fence(assert, win) }, what);
    };

    fence(ffi::RSMPI_MODE_NOPRECEDE(), "MPI_Win_fence (NOPRECEDE)");
    let put = [rma_tag(1, rank, 0), rma_tag(1, rank, 1)];
    rma_put(win, &put, next, 2 * me);
    fence(
        ffi::RSMPI_MODE_NOSTORE() | ffi::RSMPI_MODE_NOPUT(),
        "MPI_Win_fence (NOSTORE | NOPUT)",
    );
    let mut got = [0i32; 2];
    rma_get(win, &mut got, prev, 2 * prev_prev as usize);
    fence(0, "MPI_Win_fence (after the get)");
    let acc = [rma_tag(2, rank, 0)];
    check(
        unsafe {
            ffi::MPI_Accumulate(
                acc.as_ptr().cast(),
                1,
                int,
                next,
                (2 * ranks + me) as ffi::MPI_Aint,
                1,
                int,
                sum,
                win,
            )
        },
        "MPI_Accumulate",
    );
    fence(0, "MPI_Win_fence (after the accumulate)");
    let mut own = vec![0i32; len];
    rma_get(win, &mut own, rank, 0);
    fence(ffi::RSMPI_MODE_NOSUCCEED(), "MPI_Win_fence (NOSUCCEED)");

    // What the predecessor's predecessor put into the predecessor.
    assert_eq!(
        got,
        [rma_tag(1, prev_prev, 0), rma_tag(1, prev_prev, 1)],
        "D: the get returns what rank {prev_prev} put into rank {prev}"
    );
    // The own window: untouched elements keep their initial value, the put pair and the
    // accumulated element are those of the predecessor.
    let mut expected = rma_buffer(rank, len);
    let from = prev as usize;
    expected[2 * from] = rma_tag(1, prev, 0);
    expected[2 * from + 1] = rma_tag(1, prev, 1);
    expected[2 * ranks + from] += rma_tag(2, prev, 0);
    assert_eq!(own, expected, "D: the window after put and accumulate");
    rma_free(&mut win);
}

/// E. Post, start, complete, wait and test (section 12.5.2). Rank 0 exposes its window to the
/// other ranks, which put one tagged element each at element `r` of rank 0. Round 1 ends the
/// exposure with `MPI_Win_wait`, round 2 with a loop of `MPI_Win_test` until it returns true;
/// never both on one epoch. Rank 0 checks its own buffer after each round with a local load, which
/// section 12.7 (rule 6) makes visible once `MPI_Win_wait` has returned; `MPI_Win_test` returning
/// true is the case in which `MPI_Win_wait` would have returned (section 12.5.2). The groups come
/// from `MPI_Win_get_group`.
fn rma_step_pscw(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let ranks = size as usize;
    let mut mem = rma_buffer(rank, ranks);
    let mut win = rma_create(comm, &mut mem);
    let all = new_group(
        |g| unsafe { ffi::MPI_Win_get_group(win, g) },
        "MPI_Win_get_group",
    );
    let zero = [0 as c_int];
    let origins = new_group(
        |g| unsafe { ffi::MPI_Group_excl(all.as_raw(), 1, zero.as_ptr(), g) },
        "MPI_Group_excl",
    );
    let target = new_group(
        |g| unsafe { ffi::MPI_Group_incl(all.as_raw(), 1, zero.as_ptr(), g) },
        "MPI_Group_incl",
    );
    let base = mem.as_mut_ptr();
    for round in 1..=2 {
        if rank == 0 {
            check(
                unsafe { ffi::MPI_Win_post(origins.as_raw(), 0, win) },
                "MPI_Win_post",
            );
            if round == 1 {
                check(unsafe { ffi::MPI_Win_wait(win) }, "MPI_Win_wait");
            } else {
                let mut done: c_int = 0;
                while done == 0 {
                    check(unsafe { ffi::MPI_Win_test(win, &mut done) }, "MPI_Win_test");
                }
            }
            for r in 1..ranks {
                let value = unsafe { ptr::read_volatile(base.add(r)) };
                assert_eq!(
                    value,
                    rma_tag(round, r as c_int, 0),
                    "E: round {round}: the element rank {r} put"
                );
            }
            // The own element is not written by anyone.
            assert_eq!(
                unsafe { ptr::read_volatile(base) },
                rma_init(0, 0),
                "E: round {round}: element 0 is untouched"
            );
        } else {
            check(
                unsafe { ffi::MPI_Win_start(target.as_raw(), 0, win) },
                "MPI_Win_start",
            );
            // The origin buffer lives until `MPI_Win_complete` returns.
            let source = [rma_tag(round, rank, 0)];
            rma_put(win, &source, 0, rank as usize);
            check(unsafe { ffi::MPI_Win_complete(win) }, "MPI_Win_complete");
        }
        // Keeps round 2's post behind round 1's wait on every rank, whichever way a rank ended
        // its epoch.
        comm.barrier();
    }
    drop(target);
    drop(origins);
    drop(all);
    rma_free(&mut win);
}

/// F. Passive target: exclusive lock, shared lock, `lock_all` and the flushes, and
/// `MPI_Compare_and_swap`. Element 0 of rank 0 is a counter; element `1 + k * size + r` takes the
/// `k`-th put of rank `r` (to rank `r + 1`); the last element of rank 0 is the swap cell. Every
/// checked value is read through `MPI_Get` under a lock after the writers' unlock and a barrier,
/// never by a plain load of window memory (not promised to show it under `MPI_WIN_SEPARATE`).
/// The order of the fetched counter values is not asserted: only that they are `0..size`.
fn rma_step_lock(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let ranks = size as usize;
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let int = ffi::RSMPI_INT();
    let sum = ffi::RSMPI_SUM();
    let len = 4 * ranks + 2;
    let cell = len - 1;
    let mut mem = rma_buffer(rank, len);
    mem[0] = 0;
    let mut win = rma_create(comm, &mut mem);

    // Every rank adds one to the counter of rank 0 under an exclusive lock.
    let one = 1i32;
    let mut before = -1i32;
    check(
        unsafe { ffi::MPI_Win_lock(ffi::RSMPI_LOCK_EXCLUSIVE(), 0, 0, win) },
        "MPI_Win_lock (exclusive)",
    );
    check(
        unsafe {
            ffi::MPI_Fetch_and_op(
                (&one as *const i32).cast(),
                (&mut before as *mut i32).cast(),
                int,
                0,
                0,
                sum,
                win,
            )
        },
        "MPI_Fetch_and_op",
    );
    check(unsafe { ffi::MPI_Win_unlock(0, win) }, "MPI_Win_unlock");
    comm.barrier();
    let mut counter = [-1i32];
    rma_locked_get(win, &mut counter, 0, 0);
    assert_eq!(counter[0], size, "F: the counter is the number of ranks");
    let mut fetched = vec![-1i32; size as usize];
    comm.all_gather_into(&before, &mut fetched[..]);
    fetched.sort_unstable();
    assert_eq!(
        fetched,
        (0..size).collect::<Vec<_>>(),
        "F: the fetched values are a permutation of 0..size (no order asserted)"
    );
    comm.barrier();

    // `lock_all` with NOCHECK: nobody holds or requests an exclusive lock between the barriers.
    // Four puts of one element each into the next rank, each completed a different way.
    let values: Vec<i32> = (0..4).map(|k| rma_tag(3 + k, rank, k)).collect();
    check(
        unsafe { ffi::MPI_Win_lock_all(ffi::RSMPI_MODE_NOCHECK(), win) },
        "MPI_Win_lock_all (NOCHECK)",
    );
    let slot = |k: usize, r: c_int| 1 + k * ranks + r as usize;
    rma_put(win, &values[0..1], next, slot(0, rank));
    check(unsafe { ffi::MPI_Win_flush(next, win) }, "MPI_Win_flush");
    rma_put(win, &values[1..2], next, slot(1, rank));
    check(
        unsafe { ffi::MPI_Win_flush_local(next, win) },
        "MPI_Win_flush_local",
    );
    rma_put(win, &values[2..3], next, slot(2, rank));
    check(unsafe { ffi::MPI_Win_flush_all(win) }, "MPI_Win_flush_all");
    rma_put(win, &values[3..4], next, slot(3, rank));
    check(
        unsafe { ffi::MPI_Win_flush_local_all(win) },
        "MPI_Win_flush_local_all",
    );
    check(
        unsafe { ffi::MPI_Win_unlock_all(win) },
        "MPI_Win_unlock_all",
    );
    comm.barrier();
    let mut own = vec![-1i32; len];
    rma_locked_get(win, &mut own, rank, 0);
    let mut expected = rma_buffer(rank, len);
    expected[0] = if rank == 0 { size } else { 0 };
    for k in 0..4 {
        expected[slot(k, prev)] = rma_tag(3 + k as i32, prev, k as c_int);
    }
    assert_eq!(own, expected, "F: the window after the four puts");
    comm.barrier();

    // `MPI_Compare_and_swap` on the cell of rank 0, by the last rank alone. The first swap
    // compares against the known initial value and succeeds, the second against a wrong value
    // and leaves the cell as it is; both return the old value.
    if rank == size - 1 {
        let initial = rma_init(0, cell);
        let (new_value, wrong) = (rma_tag(9, rank, 0), rma_tag(9, rank, 1));
        let mut result = -1i32;
        let mut swap = |compare: i32, new: i32| -> i32 {
            check(
                unsafe { ffi::MPI_Win_lock(ffi::RSMPI_LOCK_EXCLUSIVE(), 0, 0, win) },
                "MPI_Win_lock (exclusive)",
            );
            check(
                unsafe {
                    ffi::MPI_Compare_and_swap(
                        (&new as *const i32).cast(),
                        (&compare as *const i32).cast(),
                        (&mut result as *mut i32).cast(),
                        int,
                        0,
                        cell as ffi::MPI_Aint,
                        win,
                    )
                },
                "MPI_Compare_and_swap",
            );
            check(unsafe { ffi::MPI_Win_unlock(0, win) }, "MPI_Win_unlock");
            result
        };
        assert_eq!(swap(initial, new_value), initial, "F: swap on a match");
        assert_eq!(
            swap(wrong, 0),
            new_value,
            "F: swap on a mismatch returns the old value"
        );
        let mut now = [-1i32];
        rma_locked_get(win, &mut now, 0, cell);
        assert_eq!(now[0], new_value, "F: the mismatching swap left the cell");
    }
    comm.barrier();
    if rank == 0 {
        let mut now = [-1i32];
        rma_locked_get(win, &mut now, 0, cell);
        assert_eq!(now[0], rma_tag(9, size - 1, 0), "F: rank 0 sees the swap");
    }
    comm.barrier();
    rma_free(&mut win);
}

// ---------------------------------------------------------------------------------------------
// One-sided windows, continued: scenario `rma_windows_more` (shared-memory and dynamic windows,
// request-based RMA, `MPI_REPLACE` and `MPI_NO_OP`). It reuses the helpers of `rma_windows`.
// ---------------------------------------------------------------------------------------------

/// The request of a request-based RMA call, waited for. The caller's slot starts at
/// `MPI_REQUEST_NULL`, so a call that wrote no request shows here (MPI-4.1 section 12.3.5, p. 580:
/// the call allocates a request); `MPI_Wait` leaves `MPI_REQUEST_NULL` in it. The status of an RMA
/// request is undefined except `MPI_ERROR` (p. 580), so none is read.
fn rma_wait_request(request: &mut ffi::MPI_Request, what: &str) {
    assert_ne!(
        *request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: the call wrote a request"
    );
    check(
        unsafe { ffi::MPI_Wait(request, ffi::RSMPI_STATUS_IGNORE()) },
        what,
    );
    assert_eq!(
        *request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: Wait leaves MPI_REQUEST_NULL in the request"
    );
}

/// `MPI_Rput` of `values` into `target` at element `disp`.
fn rma_rput(win: ffi::MPI_Win, values: &[i32], target: c_int, disp: usize) -> ffi::MPI_Request {
    let int = ffi::RSMPI_INT();
    let mut request = ffi::RSMPI_REQUEST_NULL();
    check(
        unsafe {
            ffi::MPI_Rput(
                values.as_ptr().cast(),
                values.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                values.len() as c_int,
                int,
                win,
                &mut request,
            )
        },
        "MPI_Rput",
    );
    request
}

/// `MPI_Rget` of `out.len()` elements from `target` at element `disp`.
fn rma_rget(win: ffi::MPI_Win, out: &mut [i32], target: c_int, disp: usize) -> ffi::MPI_Request {
    let int = ffi::RSMPI_INT();
    let mut request = ffi::RSMPI_REQUEST_NULL();
    check(
        unsafe {
            ffi::MPI_Rget(
                out.as_mut_ptr().cast(),
                out.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                out.len() as c_int,
                int,
                win,
                &mut request,
            )
        },
        "MPI_Rget",
    );
    request
}

/// `MPI_Raccumulate` of `values` with `op` into `target` at element `disp`.
fn rma_raccumulate(
    win: ffi::MPI_Win,
    values: &[i32],
    target: c_int,
    disp: usize,
    op: ffi::MPI_Op,
) -> ffi::MPI_Request {
    let int = ffi::RSMPI_INT();
    let mut request = ffi::RSMPI_REQUEST_NULL();
    check(
        unsafe {
            ffi::MPI_Raccumulate(
                values.as_ptr().cast(),
                values.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                values.len() as c_int,
                int,
                op,
                win,
                &mut request,
            )
        },
        "MPI_Raccumulate",
    );
    request
}

/// `MPI_Rget_accumulate`: `result` receives the old target value, the target becomes `old op
/// origin`. Both buffers have `result.len()` elements.
fn rma_rget_accumulate(
    win: ffi::MPI_Win,
    origin: &[i32],
    result: &mut [i32],
    target: c_int,
    disp: usize,
    op: ffi::MPI_Op,
) -> ffi::MPI_Request {
    let int = ffi::RSMPI_INT();
    let mut request = ffi::RSMPI_REQUEST_NULL();
    check(
        unsafe {
            ffi::MPI_Rget_accumulate(
                origin.as_ptr().cast(),
                origin.len() as c_int,
                int,
                result.as_mut_ptr().cast(),
                result.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                result.len() as c_int,
                int,
                op,
                win,
                &mut request,
            )
        },
        "MPI_Rget_accumulate",
    );
    request
}

/// `MPI_Accumulate` of `values` with `op` into `target` at element `disp`.
fn rma_accumulate(win: ffi::MPI_Win, values: &[i32], target: c_int, disp: usize, op: ffi::MPI_Op) {
    let int = ffi::RSMPI_INT();
    check(
        unsafe {
            ffi::MPI_Accumulate(
                values.as_ptr().cast(),
                values.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                values.len() as c_int,
                int,
                op,
                win,
            )
        },
        "MPI_Accumulate",
    );
}

/// `MPI_Get_accumulate`, the blocking twin of [`rma_rget_accumulate`].
fn rma_get_accumulate(
    win: ffi::MPI_Win,
    origin: &[i32],
    result: &mut [i32],
    target: c_int,
    disp: usize,
    op: ffi::MPI_Op,
) {
    let int = ffi::RSMPI_INT();
    check(
        unsafe {
            ffi::MPI_Get_accumulate(
                origin.as_ptr().cast(),
                origin.len() as c_int,
                int,
                result.as_mut_ptr().cast(),
                result.len() as c_int,
                int,
                target,
                disp as ffi::MPI_Aint,
                result.len() as c_int,
                int,
                op,
                win,
            )
        },
        "MPI_Get_accumulate",
    );
}

/// `rma_windows_more`: the rest of the window surface that needs no callback or Fortran
/// conversion. G shared-memory window, H dynamic window, I request-based calls, J `MPI_REPLACE`
/// and `MPI_NO_OP`. Needs 2 to 100 ranks (the tagged values). Every window is freed and its handle
/// checked against `MPI_WIN_NULL`, as in `rma_windows`.
fn rma_windows_more(comm: &SimpleCommunicator) {
    let size = comm.size();
    assert!(
        (2..=100).contains(&size),
        "rma_windows_more: 2 to 100 ranks (the value layout)"
    );
    rma_more_step_shared(comm);
    rma_more_step_dynamic(comm);
    rma_more_step_requests(comm);
    rma_more_step_replace_no_op(comm);
}

/// G. `MPI_Win_allocate_shared` over the shared-memory communicator of `MPI_Comm_split_type`
/// (MPI-4.1 section 12.2.3, pp. 555-558).
///
/// The segments are 64, 128, 192 or 256 bytes (a multiple of 64, so that the alignment of a
/// segment after the first does not depend on the sizes of the others, p. 556), and the first
/// rank allocates 0 bytes when the communicator has three ranks or more (`size = 0` is valid,
/// p. 555), so that `MPI_Win_shared_query` with `MPI_PROC_NULL` has to skip it: it returns the
/// segment of the lowest rank with a nonzero size (p. 557). The displacement unit is 4 on even
/// and 8 on odd ranks. With the default layout the memory is contiguous across ranks in rank
/// order, the segment of rank `i` starting where the one of rank `i - 1` ends (p. 555); that is
/// checked wherever both neighbours are nonempty.
///
/// Every rank stores rank-tagged values into its own segment and loads every segment through
/// the pointer `MPI_Win_shared_query` returns. A load of another rank's store needs
/// synchronisation (section 12.7, p. 609, and Example 12.23, pp. 622-623, the unified memory
/// model): inside `MPI_Win_lock_all`, store, `MPI_Win_sync`, barrier, `MPI_Win_sync`, load. A
/// second barrier keeps every rank from freeing its segment before the last load. The window
/// has to report `MPI_WIN_UNIFIED` (section 12.4), the model of that example: the step fails
/// on a library that reports `MPI_WIN_SEPARATE` instead of loading without the guarantee. Every
/// leg reports `MPI_WIN_UNIFIED`.
fn rma_more_step_shared(comm: &SimpleCommunicator) {
    let mut node = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            ffi::MPI_Comm_split_type(
                comm.as_raw(),
                ffi::RSMPI_COMM_TYPE_SHARED(),
                comm.rank(),
                ffi::RSMPI_INFO_NULL(),
                &mut node,
            )
        },
        "MPI_Comm_split_type(COMM_TYPE_SHARED)",
    );
    assert_ne!(node, ffi::RSMPI_COMM_NULL(), "G: the shared communicator");
    let (mut rank, mut size) = (-1, -1);
    check(
        unsafe { ffi::MPI_Comm_rank(node, &mut rank) },
        "MPI_Comm_rank",
    );
    check(
        unsafe { ffi::MPI_Comm_size(node, &mut size) },
        "MPI_Comm_size",
    );
    assert!(size >= 1, "G: the shared communicator has a member");
    let bytes_of = |q: c_int| -> usize {
        if size >= 3 && q == 0 {
            0
        } else {
            64 * (q as usize % 4 + 1)
        }
    };
    let unit_of = |q: c_int| -> c_int {
        if q % 2 == 0 {
            4
        } else {
            8
        }
    };
    let elements = |q: c_int| bytes_of(q) / size_of::<i32>();

    let mut base: *mut c_void = ptr::null_mut();
    let mut win = ffi::RSMPI_WIN_NULL();
    check(
        unsafe {
            ffi::MPI_Win_allocate_shared(
                bytes_of(rank) as ffi::MPI_Aint,
                unit_of(rank),
                ffi::RSMPI_INFO_NULL(),
                node,
                (&mut base as *mut *mut c_void).cast(),
                &mut win,
            )
        },
        "MPI_Win_allocate_shared",
    );
    assert_ne!(
        win,
        ffi::RSMPI_WIN_NULL(),
        "Win_allocate_shared wrote a window"
    );
    let a = rma_attributes(win);
    assert_eq!(
        a.flavor,
        ffi::RSMPI_WIN_FLAVOR_SHARED(),
        "G: WIN_CREATE_FLAVOR of Win_allocate_shared"
    );
    assert_eq!(
        a.size,
        bytes_of(rank) as ffi::MPI_Aint,
        "G: WIN_SIZE is this rank's size"
    );
    assert_eq!(a.disp_unit, unit_of(rank), "G: WIN_DISP_UNIT");
    if bytes_of(rank) > 0 {
        assert_eq!(a.base, base as usize, "G: WIN_BASE is the segment");
    }
    assert_eq!(
        a.model,
        ffi::RSMPI_WIN_UNIFIED(),
        "G: WIN_MODEL of the shared window is UNIFIED, the model of the load/store protocol below"
    );

    // The segment of every rank, as that rank allocated it.
    let query = |q: c_int| -> (usize, c_int, *mut c_void) {
        let mut bytes: ffi::MPI_Aint = -1;
        let mut unit: c_int = -1;
        let mut at: *mut c_void = ptr::null_mut();
        check(
            unsafe {
                ffi::MPI_Win_shared_query(
                    win,
                    q,
                    &mut bytes,
                    &mut unit,
                    (&mut at as *mut *mut c_void).cast(),
                )
            },
            "MPI_Win_shared_query",
        );
        (bytes as usize, unit, at)
    };
    let segments: Vec<_> = (0..size).map(query).collect();
    for q in 0..size {
        let (bytes, unit, _) = segments[q as usize];
        assert_eq!(bytes, bytes_of(q), "G: Win_shared_query size of rank {q}");
        assert_eq!(
            unit,
            unit_of(q),
            "G: Win_shared_query disp_unit of rank {q}"
        );
    }
    for q in 1..size {
        let (before, here) = (q as usize - 1, q as usize);
        if bytes_of(q - 1) > 0 && bytes_of(q) > 0 {
            assert_eq!(
                segments[here].2 as usize,
                segments[before].2 as usize + bytes_of(q - 1),
                "G: segment {q} follows segment {} (contiguous in rank order, p. 555)",
                q - 1
            );
        }
    }
    // `MPI_PROC_NULL`: the segment of the lowest rank that allocated something (p. 557).
    let first = (0..size)
        .find(|&q| bytes_of(q) > 0)
        .expect("a rank with a nonempty segment");
    let anyone = query(ffi::RSMPI_PROC_NULL());
    assert_eq!(
        (anyone.0, anyone.1),
        (bytes_of(first), unit_of(first)),
        "G: Win_shared_query(PROC_NULL) is the first nonempty segment"
    );
    assert_eq!(
        anyone.2 as usize, segments[first as usize].2 as usize,
        "G: Win_shared_query(PROC_NULL) address is the one of the first nonempty segment"
    );

    // Store, sync, barrier, sync, load (Example 12.23).
    check(
        unsafe { ffi::MPI_Win_lock_all(ffi::RSMPI_MODE_NOCHECK(), win) },
        "MPI_Win_lock_all (NOCHECK)",
    );
    for j in 0..elements(rank) {
        unsafe {
            base.cast::<i32>()
                .add(j)
                .write_volatile(rma_tag(6, rank, j as c_int))
        };
    }
    check(unsafe { ffi::MPI_Win_sync(win) }, "MPI_Win_sync (writer)");
    check(unsafe { ffi::MPI_Barrier(node) }, "MPI_Barrier");
    check(unsafe { ffi::MPI_Win_sync(win) }, "MPI_Win_sync (reader)");
    for q in 0..size {
        let at = segments[q as usize].2.cast::<i32>();
        let seen: Vec<i32> = (0..elements(q))
            .map(|j| unsafe { at.add(j).read_volatile() })
            .collect();
        let expected: Vec<i32> = (0..elements(q))
            .map(|j| rma_tag(6, q, j as c_int))
            .collect();
        assert_eq!(
            seen, expected,
            "G: the segment of rank {q}, loaded by rank {rank}"
        );
    }
    // Nobody frees its segment before every rank has loaded.
    check(unsafe { ffi::MPI_Barrier(node) }, "MPI_Barrier");
    check(
        unsafe { ffi::MPI_Win_unlock_all(win) },
        "MPI_Win_unlock_all",
    );
    rma_free(&mut win);
    check(unsafe { ffi::MPI_Comm_free(&mut node) }, "MPI_Comm_free");
    assert_eq!(
        node,
        ffi::RSMPI_COMM_NULL(),
        "G: Comm_free writes MPI_COMM_NULL back"
    );
}

/// H. `MPI_Win_create_dynamic`, `MPI_Win_attach` and `MPI_Win_detach` (sections 12.2.4 and
/// 12.2.6). A dynamic window reports `WIN_FLAVOR_DYNAMIC`, a `WIN_BASE` of `MPI_BOTTOM` and a
/// `WIN_SIZE` of 0 (p. 564). The target displacement of every RMA call is an address at the
/// target (p. 560): each rank attaches a buffer, finds its address with `MPI_Get_address`, and the
/// addresses are exchanged with an allgather; memory is attached before the exchange, so no
/// rank is accessed before it attached.
///
/// The buffer has 8 elements: a read zone `[0, 4)` holding tagged values nobody writes, and a
/// landing zone `[4, 8)`. Under `MPI_Win_lock_all` every rank puts into the landing zone of its
/// successor and gets the read zone of its predecessor, so no location is written and read in
/// the same epoch. The results are checked after the flush (the get) and through `MPI_Get` (the
/// put), and the buffer is detached before the window is freed.
fn rma_more_step_dynamic(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let mut win = ffi::RSMPI_WIN_NULL();
    check(
        unsafe { ffi::MPI_Win_create_dynamic(ffi::RSMPI_INFO_NULL(), comm.as_raw(), &mut win) },
        "MPI_Win_create_dynamic",
    );
    assert_ne!(
        win,
        ffi::RSMPI_WIN_NULL(),
        "Win_create_dynamic wrote a window"
    );
    let a = rma_attributes(win);
    assert_eq!(
        a.flavor,
        ffi::RSMPI_WIN_FLAVOR_DYNAMIC(),
        "H: WIN_CREATE_FLAVOR of Win_create_dynamic"
    );
    assert_eq!(
        a.base,
        ffi::RSMPI_BOTTOM() as usize,
        "H: WIN_BASE of a dynamic window is MPI_BOTTOM"
    );
    assert_eq!(a.size, 0, "H: WIN_SIZE of a dynamic window is 0");
    assert!(
        a.model == ffi::RSMPI_WIN_SEPARATE() || a.model == ffi::RSMPI_WIN_UNIFIED(),
        "H: WIN_MODEL {} is SEPARATE or UNIFIED",
        a.model
    );

    let mut mem = rma_buffer(rank, 8);
    for (j, v) in mem[..4].iter_mut().enumerate() {
        *v = rma_tag(7, rank, j as c_int);
    }
    check(
        unsafe {
            ffi::MPI_Win_attach(
                win,
                mem.as_mut_ptr().cast(),
                std::mem::size_of_val(&mem[..]) as ffi::MPI_Aint,
            )
        },
        "MPI_Win_attach",
    );
    let mut address: ffi::MPI_Aint = 0;
    check(
        unsafe { ffi::MPI_Get_address(mem.as_ptr().cast(), &mut address) },
        "MPI_Get_address",
    );
    let mut addresses = vec![0 as ffi::MPI_Aint; size as usize];
    check(
        unsafe {
            ffi::MPI_Allgather(
                (&address as *const ffi::MPI_Aint).cast(),
                1,
                ffi::RSMPI_AINT(),
                addresses.as_mut_ptr().cast(),
                1,
                ffi::RSMPI_AINT(),
                comm.as_raw(),
            )
        },
        "MPI_Allgather of the addresses",
    );
    assert_eq!(addresses[rank as usize], address, "H: the gathered address");
    comm.barrier();

    // The unit of a dynamic window is one byte, so the landing zone starts 4 elements further.
    let landing = |q: c_int| addresses[q as usize] as usize + 4 * size_of::<i32>();
    let put: Vec<i32> = (0..4).map(|j| rma_tag(8, rank, j)).collect();
    let mut got = [-1i32; 4];
    check(unsafe { ffi::MPI_Win_lock_all(0, win) }, "MPI_Win_lock_all");
    rma_put(win, &put, next, landing(next));
    rma_get(win, &mut got, prev, addresses[prev as usize] as usize);
    check(unsafe { ffi::MPI_Win_flush_all(win) }, "MPI_Win_flush_all");
    check(
        unsafe { ffi::MPI_Win_unlock_all(win) },
        "MPI_Win_unlock_all",
    );
    assert_eq!(
        got,
        [0, 1, 2, 3].map(|j| rma_tag(7, prev, j)),
        "H: the read zone of the predecessor"
    );
    comm.barrier();
    let mut own = [-1i32; 8];
    rma_locked_get(win, &mut own, rank, addresses[rank as usize] as usize);
    let mut expected = [0i32; 8];
    for j in 0..4 {
        expected[j] = rma_tag(7, rank, j as c_int);
        expected[4 + j] = rma_tag(8, prev, j as c_int);
    }
    assert_eq!(
        own, expected,
        "H: the buffer after the put of the predecessor"
    );
    comm.barrier();
    check(
        unsafe { ffi::MPI_Win_detach(win, mem.as_ptr().cast()) },
        "MPI_Win_detach",
    );
    rma_free(&mut win);
}

/// I. Request-based RMA (section 12.3.5), inside `MPI_Win_lock_all` of a `MPI_Win_create`
/// window of 10 elements: `[0, 2)` receives an `MPI_Rput`, `[3, 5)` is read by `MPI_Rget`, `[5, 7)`
/// is the target of an `MPI_Raccumulate` with `MPI_SUM`, `[7, 9)` of an `MPI_Rget_accumulate`
/// with `MPI_SUM`; each location is accessed by one origin, the predecessor of the owner, and
/// elements 2 and 9 are never accessed, so a put that lands one element off stays apart from the
/// location another origin reads.
///
/// Completing a request promises less than a flush (pp. 580-586): `MPI_Rput` and
/// `MPI_Raccumulate` only free the origin buffer and do not show the data at the target, so a
/// `MPI_Win_flush` follows before anybody could read it; `MPI_Rget` and `MPI_Rget_accumulate` put
/// the data in the origin buffer, which is read right after the wait. Each request is checked
/// against `MPI_REQUEST_NULL` after its wait. The final contents are read through `MPI_Get` after
/// the unlock and a barrier.
fn rma_more_step_requests(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let sum = ffi::RSMPI_SUM();
    let mut mem = rma_buffer(rank, 10);
    for (j, v) in mem[3..5].iter_mut().enumerate() {
        *v = rma_tag(21, rank, j as c_int);
    }
    let mut win = rma_create(comm, &mut mem);
    let tags = |round: i32, who: c_int| [0, 1].map(|j| rma_tag(round, who, j));

    check(unsafe { ffi::MPI_Win_lock_all(0, win) }, "MPI_Win_lock_all");
    // Rput, then the wait (local completion), then the flush (remote completion).
    let put = tags(20, rank);
    let mut request = rma_rput(win, &put, next, 0);
    rma_wait_request(&mut request, "MPI_Wait on the Rput");
    check(unsafe { ffi::MPI_Win_flush(next, win) }, "MPI_Win_flush");
    // Rget: after the wait the values are in the origin buffer.
    let mut got = [-1i32; 2];
    let mut request = rma_rget(win, &mut got, prev, 3);
    rma_wait_request(&mut request, "MPI_Wait on the Rget");
    assert_eq!(got, tags(21, prev), "I: the Rget result after its wait");
    // Raccumulate with SUM onto a nonzero target.
    let add = tags(22, rank);
    let mut request = rma_raccumulate(win, &add, next, 5, sum);
    rma_wait_request(&mut request, "MPI_Wait on the Raccumulate");
    check(unsafe { ffi::MPI_Win_flush(next, win) }, "MPI_Win_flush");
    // Rget_accumulate returns the old value of the target, which then holds old + origin.
    let add2 = tags(23, rank);
    let mut old = [-1i32; 2];
    let mut request = rma_rget_accumulate(win, &add2, &mut old, next, 7, sum);
    rma_wait_request(&mut request, "MPI_Wait on the Rget_accumulate");
    assert_eq!(
        old,
        [7, 8].map(|j| rma_init(next, j)),
        "I: the Rget_accumulate result is the old target value"
    );
    check(unsafe { ffi::MPI_Win_flush(next, win) }, "MPI_Win_flush");
    check(
        unsafe { ffi::MPI_Win_unlock_all(win) },
        "MPI_Win_unlock_all",
    );
    comm.barrier();
    let mut own = [-1i32; 10];
    rma_locked_get(win, &mut own, rank, 0);
    let mut expected: [i32; 10] = std::array::from_fn(|i| rma_init(rank, i));
    for j in 0..2 {
        let jc = j as c_int;
        expected[j] = rma_tag(20, prev, jc);
        expected[3 + j] = rma_tag(21, rank, jc);
        expected[5 + j] = rma_init(rank, 5 + j) + rma_tag(22, prev, jc);
        expected[7 + j] = rma_init(rank, 7 + j) + rma_tag(23, prev, jc);
    }
    assert_eq!(
        own, expected,
        "I: the window after the four request-based calls"
    );
    comm.barrier();
    rma_free(&mut win);
}

/// J. `MPI_REPLACE` and `MPI_NO_OP` (section 12.3.4, pp. 574 and 577) on a window of 8
/// elements, each location accessed by one origin. `MPI_Accumulate` with `MPI_REPLACE` onto a
/// nonzero target leaves the origin value, not a sum. `MPI_NO_OP` (accepted by
/// `MPI_Get_accumulate`, `MPI_Rget_accumulate` and `MPI_Fetch_and_op`, p. 577) returns the target
/// value in the result buffer and leaves the target as it is; the origin argument of a
/// `MPI_NO_OP` call is ignored, and the scenario passes a nonzero value anyway, so that an op that
/// did use it would change the target. The final contents are read through `MPI_Get`.
fn rma_more_step_replace_no_op(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    let size = comm.size();
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let int = ffi::RSMPI_INT();
    let (replace, no_op) = (ffi::RSMPI_REPLACE(), ffi::RSMPI_NO_OP());
    let mut mem = rma_buffer(rank, 8);
    for (j, v) in mem[2..4].iter_mut().enumerate() {
        *v = rma_tag(31, rank, j as c_int);
    }
    mem[4] = rma_tag(32, rank, 0);
    for (j, v) in mem[5..7].iter_mut().enumerate() {
        *v = rma_tag(33, rank, j as c_int);
    }
    let mut win = rma_create(comm, &mut mem);
    let junk = [rma_tag(34, rank, 0), rma_tag(34, rank, 1)];

    check(unsafe { ffi::MPI_Win_lock_all(0, win) }, "MPI_Win_lock_all");
    // REPLACE onto the (nonzero) initial values of the successor.
    let new = [rma_tag(30, rank, 0), rma_tag(30, rank, 1)];
    rma_accumulate(win, &new, next, 0, replace);
    // NO_OP with Get_accumulate.
    let mut seen = [-1i32; 2];
    rma_get_accumulate(win, &junk, &mut seen, next, 2, no_op);
    // NO_OP with Fetch_and_op.
    let mut fetched = -1i32;
    check(
        unsafe {
            ffi::MPI_Fetch_and_op(
                (&junk[0] as *const i32).cast(),
                (&mut fetched as *mut i32).cast(),
                int,
                next,
                4,
                no_op,
                win,
            )
        },
        "MPI_Fetch_and_op (NO_OP)",
    );
    // NO_OP with Rget_accumulate.
    let mut seen_r = [-1i32; 2];
    let mut request = rma_rget_accumulate(win, &junk, &mut seen_r, next, 5, no_op);
    rma_wait_request(&mut request, "MPI_Wait on the Rget_accumulate (NO_OP)");
    check(unsafe { ffi::MPI_Win_flush_all(win) }, "MPI_Win_flush_all");
    check(
        unsafe { ffi::MPI_Win_unlock_all(win) },
        "MPI_Win_unlock_all",
    );
    assert_eq!(
        seen,
        [0, 1].map(|j| rma_tag(31, next, j)),
        "J: Get_accumulate(NO_OP) returns the target value"
    );
    assert_eq!(
        fetched,
        rma_tag(32, next, 0),
        "J: Fetch_and_op(NO_OP) returns the target value"
    );
    assert_eq!(
        seen_r,
        [0, 1].map(|j| rma_tag(33, next, j)),
        "J: Rget_accumulate(NO_OP) returns the target value"
    );
    comm.barrier();
    let mut own = [-1i32; 8];
    rma_locked_get(win, &mut own, rank, 0);
    let mut expected = [0i32; 8];
    expected[0] = rma_tag(30, prev, 0);
    expected[1] = rma_tag(30, prev, 1);
    for j in 0..2 {
        expected[2 + j] = rma_tag(31, rank, j as c_int);
        expected[5 + j] = rma_tag(33, rank, j as c_int);
    }
    expected[4] = rma_tag(32, rank, 0);
    expected[7] = rma_init(rank, 7);
    assert_eq!(
        own, expected,
        "J: REPLACE stored the new values, NO_OP left its targets unchanged"
    );
    comm.barrier();
    rma_free(&mut win);
}

// ---------------------------------------------------------------------------------------------
// Dynamic processes: scenario `dynamic_processes` (`MPI_Comm_spawn`, `MPI_Comm_spawn_multiple`,
// `MPI_Open_port`, `MPI_Comm_accept`, `MPI_Comm_connect`, `MPI_Close_port`, `MPI_Comm_join`,
// `MPI_Comm_disconnect`, and the sentinels `MPI_ARGV_NULL`, `MPI_ARGVS_NULL` and
// `MPI_ERRCODES_IGNORE`).
// ---------------------------------------------------------------------------------------------

/// The first argument of a spawned child that carries a step tag: `dynamic-child=<tag>`. A child
/// is told apart from a normal run by `MPI_Comm_get_parent` (not by this argument, because a
/// child spawned with `MPI_ARGV_NULL` has no argument at all); the argument only has to be
/// recognised before the scenario names are read.
const DYN_ARG_PREFIX: &str = "dynamic-child=";
/// Children of `MPI_Comm_spawn`, and the processes per command of `MPI_Comm_spawn_multiple`.
const DYN_SPAWN_CHILDREN: c_int = 2;
const DYN_MULTI_COMMANDS: [c_int; 2] = [2, 1];
/// What a parent rank adds to its rank in the value it sends the children, and a child to its rank
/// in `MPI_COMM_WORLD`: the two sums differ, so a swapped direction shows.
const DYN_PARENT_BASE: i32 = 1_000;
const DYN_CHILD_BASE: i32 = 2_000;
/// The value every `array_of_errcodes` slot starts with: not `MPI_SUCCESS`, not a plausible code.
const DYN_ERRCODE_SENTINEL: c_int = -12_345;
/// A port name buffer. `MPI_MAX_PORT_NAME` is 256 in MPICH and 1024 in Open MPI and in the
/// standard ABI (`mpi-forum/mpi-abi-stubs` `d224b2bf`, `mpi.h` L292: "MPICH: 256 - OMPI: 1024").
const DYN_PORT_NAME_BYTES: usize = 1024;
/// The tag of the port name message in step C; no other step of any scenario sends with it.
const DYN_PORT_TAG: c_int = 7_101;
/// The tag of the port number message in step D.
const DYN_SOCKET_TAG: c_int = 7_102;

/// What the children get told through the exchange (see `dyn_child_values`): 0 for
/// `MPI_Comm_spawn`, 1 for `MPI_Comm_spawn_multiple`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DynKind {
    Spawn,
    Multiple,
}

impl DynKind {
    fn children(self) -> c_int {
        match self {
            DynKind::Spawn => DYN_SPAWN_CHILDREN,
            DynKind::Multiple => DYN_MULTI_COMMANDS.iter().sum(),
        }
    }
    /// The command index (`MPI_APPNUM`, MPI-4.1 section 11.10.3) of the child with world rank `r`:
    /// ranks follow the order of the commands (section 11.8.3).
    fn appnum_of(self, r: c_int) -> c_int {
        match self {
            DynKind::Spawn => 0,
            DynKind::Multiple => {
                if r < DYN_MULTI_COMMANDS[0] {
                    0
                } else {
                    1
                }
            }
        }
    }
    /// The code of the kind and of the argument form that the parents send.
    fn code(self, with_args: bool) -> i32 {
        2 * (self == DynKind::Multiple) as i32 + with_args as i32
    }
}

fn dyn_comm_size(comm: ffi::MPI_Comm) -> c_int {
    let mut n = -1;
    // SAFETY: Callers supply a live communicator and `n` is writable for one c_int.
    check(unsafe { ffi::MPI_Comm_size(comm, &mut n) }, "MPI_Comm_size");
    n
}

fn dyn_comm_rank(comm: ffi::MPI_Comm) -> c_int {
    let mut n = -1;
    // SAFETY: `comm` is live and `n` is writable for one c_int.
    check(unsafe { ffi::MPI_Comm_rank(comm, &mut n) }, "MPI_Comm_rank");
    n
}

fn dyn_remote_size(comm: ffi::MPI_Comm) -> c_int {
    let mut n = -1;
    check(
        // SAFETY: `comm` is a live inter-communicator and `n` is a writable c_int.
        unsafe { ffi::MPI_Comm_remote_size(comm, &mut n) },
        "MPI_Comm_remote_size",
    );
    n
}

fn dyn_is_inter(comm: ffi::MPI_Comm) -> bool {
    let mut flag = -1;
    check(
        // SAFETY: `comm` is live and `flag` is a writable c_int.
        unsafe { ffi::MPI_Comm_test_inter(comm, &mut flag) },
        "MPI_Comm_test_inter",
    );
    flag != 0
}

/// `MPI_Allreduce` over an inter-communicator: each group receives the reduction of the values of
/// the **other** group (MPI-4.1 section 6.9.2).
fn dyn_inter_allreduce(inter: ffi::MPI_Comm, send: &[i32], op: ffi::MPI_Op) -> Vec<i32> {
    let mut recv = vec![i32::MIN; send.len()];
    // SAFETY: Both groups call on the live inter-communicator with matching counts and
    // an i32-compatible operation. The separate buffers each hold that many i32s.
    check(
        unsafe {
            ffi::MPI_Allreduce(
                send.as_ptr().cast(),
                recv.as_mut_ptr().cast(),
                send.len() as c_int,
                ffi::RSMPI_INT32_T(),
                op,
                inter,
            )
        },
        "MPI_Allreduce over the inter-communicator",
    );
    recv
}

/// `MPI_Comm_disconnect`, then the handle is `MPI_COMM_NULL` (MPI-4.1 section 11.10.4).
fn dyn_disconnect(inter: &mut ffi::MPI_Comm, what: &str) {
    // SAFETY: Both groups disconnect the live handle, and `inter` is writable.
    check(unsafe { ffi::MPI_Comm_disconnect(inter) }, what);
    assert_eq!(
        *inter,
        ffi::RSMPI_COMM_NULL(),
        "{what}: the handle is MPI_COMM_NULL"
    );
}

/// The two values of a rank-tagged exchange over an inter-communicator: the number of processes of
/// the sender's group (a plain count) and the sum of their tags. The receiver adds the same over
/// the other group, so a wrong group, a wrong order or a missing process changes it.
fn dyn_group_tag_sum(base: i32, n: i32) -> i32 {
    n * base + n * (n - 1) / 2
}

fn dyn_exe() -> CString {
    CString::new(
        std::env::current_exe()
            .expect("the path of the test binary")
            .to_str()
            .expect("the path of the test binary is UTF-8"),
    )
    .expect("the path of the test binary has no NUL")
}

/// The parents' side of a spawn, after `MPI_Comm_spawn` or `MPI_Comm_spawn_multiple` returned the
/// inter-communicator `inter` on every rank of `comm`: the sizes, the exchange with the children,
/// their report, and the disconnect.
fn dyn_parent_exchange(
    comm: &SimpleCommunicator,
    inter: &mut ffi::MPI_Comm,
    kind: DynKind,
    with_args: bool,
    what: &str,
) {
    assert_ne!(
        *inter,
        ffi::RSMPI_COMM_NULL(),
        "{what}: the call wrote an inter-communicator"
    );
    assert!(dyn_is_inter(*inter), "{what}: an inter-communicator");
    assert_eq!(
        dyn_comm_size(*inter),
        comm.size(),
        "{what}: the local group is the spawning communicator"
    );
    let children = kind.children();
    assert_eq!(
        dyn_remote_size(*inter),
        children,
        "{what}: the remote size is the number of children"
    );
    // [count, tag, kind and argument form, size of the children's world]; the children send
    // [count, tag, whether they got an argument, their MPI_APPNUM].
    let got = dyn_inter_allreduce(
        *inter,
        &[
            1,
            DYN_PARENT_BASE + comm.rank(),
            kind.code(with_args),
            children,
        ],
        ffi::RSMPI_SUM(),
    );
    let appnums: i32 = (0..children).map(|r| kind.appnum_of(r)).sum();
    assert_eq!(
        got,
        [
            children,
            dyn_group_tag_sum(DYN_CHILD_BASE, children),
            children * with_args as i32,
            appnums
        ],
        "{what}: the children's values (count, tags, arguments seen, MPI_APPNUM)"
    );
    let failed = dyn_inter_allreduce(*inter, &[0], ffi::RSMPI_MAX());
    assert_eq!(failed, [0], "{what}: no child reports a failed check");
    dyn_disconnect(inter, &format!("{what}: MPI_Comm_disconnect"));
}

/// A. `MPI_Comm_spawn` of `DYN_SPAWN_CHILDREN` children of this binary, collective over `comm`
/// with root 0 (MPI-4.1 section 11.8.2). With `with_args` the `argv` carries the step tag and the
/// error codes start at a sentinel, and every one of them is `MPI_SUCCESS` at the root afterwards;
/// without, `MPI_ARGV_NULL` and `MPI_ERRCODES_IGNORE`, and the children see no argument.
fn dyn_step_spawn(comm: &SimpleCommunicator, with_args: bool) {
    let what = if with_args {
        "A: MPI_Comm_spawn"
    } else {
        "A: MPI_Comm_spawn with MPI_ARGV_NULL and MPI_ERRCODES_IGNORE"
    };
    let exe = dyn_exe();
    let tag = CString::new(format!("{DYN_ARG_PREFIX}spawn")).unwrap();
    let mut argv: [*mut c_char; 2] = [tag.as_ptr() as *mut c_char, ptr::null_mut()];
    let mut errcodes = vec![DYN_ERRCODE_SENTINEL; DYN_SPAWN_CHILDREN as usize];
    let mut inter = ffi::RSMPI_COMM_NULL();
    // SAFETY: All ranks call on the live `comm` with root 0. The NUL-terminated strings
    // and null-terminated argv stay live through the call. `inter` holds one handle and
    // errcodes holds one writable entry per requested child when not using the sentinel.
    let rc = unsafe {
        ffi::MPI_Comm_spawn(
            exe.as_ptr(),
            if with_args {
                argv.as_mut_ptr()
            } else {
                ffi::RSMPI_ARGV_NULL()
            },
            DYN_SPAWN_CHILDREN,
            ffi::RSMPI_INFO_NULL(),
            0,
            comm.as_raw(),
            &mut inter,
            if with_args {
                errcodes.as_mut_ptr()
            } else {
                ffi::RSMPI_ERRCODES_IGNORE()
            },
        )
    };
    check(rc, what);
    if with_args && comm.rank() == 0 {
        assert_eq!(
            errcodes,
            [ffi::RSMPI_SUCCESS(); DYN_SPAWN_CHILDREN as usize],
            "{what}: every error code is MPI_SUCCESS"
        );
    }
    dyn_parent_exchange(comm, &mut inter, DynKind::Spawn, with_args, what);
}

/// B. `MPI_Comm_spawn_multiple` with two commands of 2 and 1 processes (MPI-4.1 section 11.8.3).
/// With `with_args` each command has its own `argv` (a distinct tag) and `array_of_info` is
/// `[MPI_INFO_NULL, an info with a key no library interprets]`, so that the array holds a handle
/// that has to be converted; without, `MPI_ARGVS_NULL` and `MPI_ERRCODES_IGNORE`. The children
/// check their `MPI_APPNUM` against their command.
fn dyn_step_spawn_multiple(comm: &SimpleCommunicator, with_args: bool) {
    let what = if with_args {
        "B: MPI_Comm_spawn_multiple"
    } else {
        "B: MPI_Comm_spawn_multiple with MPI_ARGVS_NULL and MPI_ERRCODES_IGNORE"
    };
    let exe = dyn_exe();
    let mut commands: [*mut c_char; 2] = [exe.as_ptr() as *mut c_char; 2];
    let tags = [0, 1].map(|i| CString::new(format!("{DYN_ARG_PREFIX}multi{i}")).unwrap());
    let mut argv0: [*mut c_char; 2] = [tags[0].as_ptr() as *mut c_char, ptr::null_mut()];
    let mut argv1: [*mut c_char; 2] = [tags[1].as_ptr() as *mut c_char, ptr::null_mut()];
    let mut argvs: [*mut *mut c_char; 2] = [argv0.as_mut_ptr(), argv1.as_mut_ptr()];
    let (key, value) = (
        CString::new("rsmpi_rt_scenario_key").unwrap(),
        CString::new("1").unwrap(),
    );
    let mut created = ffi::RSMPI_INFO_NULL();
    check(
        // SAFETY: MPI is initialized and `created` is writable for one info handle.
        unsafe { ffi::MPI_Info_create(&mut created) },
        "MPI_Info_create",
    );
    check(
        // SAFETY: `created` is live and both C strings remain valid through the call.
        unsafe { ffi::MPI_Info_set(created, key.as_ptr(), value.as_ptr()) },
        "MPI_Info_set",
    );
    let infos = [ffi::RSMPI_INFO_NULL(), created];
    let mut errcodes = vec![DYN_ERRCODE_SENTINEL; DynKind::Multiple.children() as usize];
    let mut inter = ffi::RSMPI_COMM_NULL();
    // SAFETY: All ranks call on the live `comm` with root 0. Each input array has two
    // entries; the C strings, null-terminated argv lists and info handles remain live.
    // `inter` holds one handle and, unless ignored, errcodes holds one entry per child.
    let rc = unsafe {
        ffi::MPI_Comm_spawn_multiple(
            2,
            commands.as_mut_ptr(),
            if with_args {
                argvs.as_mut_ptr()
            } else {
                ffi::RSMPI_ARGVS_NULL()
            },
            DYN_MULTI_COMMANDS.as_ptr(),
            infos.as_ptr(),
            0,
            comm.as_raw(),
            &mut inter,
            if with_args {
                errcodes.as_mut_ptr()
            } else {
                ffi::RSMPI_ERRCODES_IGNORE()
            },
        )
    };
    // The info was only an argument: free it before any check can leave this function.
    // SAFETY: `created` owns a live info handle and can be overwritten with INFO_NULL.
    check(unsafe { ffi::MPI_Info_free(&mut created) }, "MPI_Info_free");
    assert_eq!(
        created,
        ffi::RSMPI_INFO_NULL(),
        "MPI_Info_free leaves MPI_INFO_NULL"
    );
    check(rc, what);
    if with_args && comm.rank() == 0 {
        assert_eq!(
            errcodes,
            [ffi::RSMPI_SUCCESS(); 3],
            "{what}: every error code is MPI_SUCCESS"
        );
    }
    dyn_parent_exchange(comm, &mut inter, DynKind::Multiple, with_args, what);
}

/// C. `MPI_Open_port`, `MPI_Comm_accept`, `MPI_Comm_connect` and `MPI_Close_port` between the two
/// halves of `comm` (MPI-4.1 section 11.9). World rank 0 opens the port and sends the name to the
/// root of the other half, over `comm`; each half calls its collective with root 0.
fn dyn_step_accept_connect(comm: &SimpleCommunicator) {
    let (rank, size) = (comm.rank(), comm.size());
    let first_half = size / 2;
    let in_first = rank < first_half;
    let mut half = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            // SAFETY: All ranks split the live communicator; `half` is writable.
            ffi::MPI_Comm_split(comm.as_raw(), if in_first { 0 } else { 1 }, rank, &mut half)
        },
        "MPI_Comm_split into two halves",
    );
    assert_ne!(half, ffi::RSMPI_COMM_NULL(), "C: the half communicator");
    let my_size = dyn_comm_size(half);
    let other_size = if in_first {
        size - first_half
    } else {
        first_half
    };
    assert_eq!(
        my_size,
        if in_first {
            first_half
        } else {
            size - first_half
        },
        "C: the size of my half"
    );

    let mut port = vec![0 as c_char; DYN_PORT_NAME_BYTES];
    if rank == 0 {
        check(
            // SAFETY: MPI is initialized and `port` holds at least MPI_MAX_PORT_NAME
            // writable bytes for the supported families.
            unsafe { ffi::MPI_Open_port(ffi::RSMPI_INFO_NULL(), port.as_mut_ptr()) },
            "MPI_Open_port",
        );
        assert_ne!(port[0], 0, "C: MPI_Open_port wrote a port name");
        assert!(
            port.contains(&0),
            "C: the port name is NUL-terminated within the buffer"
        );
        // The root of the second half is the only other process that reads the name.
        check(
            unsafe {
                ffi::MPI_Send(
                    // SAFETY: The live `port` buffer contains the full MPI_CHAR count.
                    port.as_ptr().cast(),
                    DYN_PORT_NAME_BYTES as c_int,
                    ffi::RSMPI_CHAR(),
                    first_half,
                    DYN_PORT_TAG,
                    comm.as_raw(),
                )
            },
            "MPI_Send of the port name",
        );
    } else if rank == first_half {
        check(
            unsafe {
                ffi::MPI_Recv(
                    // SAFETY: The live `port` buffer is writable for the full MPI_CHAR count.
                    port.as_mut_ptr().cast(),
                    DYN_PORT_NAME_BYTES as c_int,
                    ffi::RSMPI_CHAR(),
                    0,
                    DYN_PORT_TAG,
                    comm.as_raw(),
                    ffi::RSMPI_STATUS_IGNORE(),
                )
            },
            "MPI_Recv of the port name",
        );
    }

    let mut inter = ffi::RSMPI_COMM_NULL();
    if in_first {
        check(
            unsafe {
                // SAFETY: `half` is live, its root has the open NUL-terminated port
                // name, and `inter` is writable on every rank.
                ffi::MPI_Comm_accept(port.as_ptr(), ffi::RSMPI_INFO_NULL(), 0, half, &mut inter)
            },
            "MPI_Comm_accept",
        );
    } else {
        check(
            unsafe {
                // SAFETY: `half` is live, its root received the open NUL-terminated
                // port name, and `inter` is writable on every rank.
                ffi::MPI_Comm_connect(port.as_ptr(), ffi::RSMPI_INFO_NULL(), 0, half, &mut inter)
            },
            "MPI_Comm_connect",
        );
    }
    assert_ne!(
        inter,
        ffi::RSMPI_COMM_NULL(),
        "C: accept/connect wrote an inter-communicator"
    );
    assert!(dyn_is_inter(inter), "C: an inter-communicator");
    assert_eq!(
        dyn_comm_size(inter),
        my_size,
        "C: the local group is my half"
    );
    assert_eq!(
        dyn_remote_size(inter),
        other_size,
        "C: the remote group is the other half"
    );
    // Each side sends [count, 1000 + 1000 * side + world rank]: the sum of the other half's.
    let side_base = |first: bool| 1_000 * (1 + first as i32);
    let my_value = side_base(in_first) + rank;
    let got = dyn_inter_allreduce(inter, &[1, my_value], ffi::RSMPI_SUM());
    let other_ranks = if in_first {
        first_half..size
    } else {
        0..first_half
    };
    assert_eq!(
        got,
        [
            other_size,
            other_ranks.map(|r| side_base(!in_first) + r).sum::<i32>()
        ],
        "C: the other half's count and rank-tagged values"
    );
    dyn_disconnect(&mut inter, "C: MPI_Comm_disconnect");
    if rank == 0 {
        check(
            // SAFETY: `port` still holds the NUL-terminated name opened by this rank.
            unsafe { ffi::MPI_Close_port(port.as_ptr()) },
            "MPI_Close_port",
        );
    }
    // SAFETY: Each half frees its live split communicator using writable handle storage.
    check(unsafe { ffi::MPI_Comm_free(&mut half) }, "MPI_Comm_free");
    assert_eq!(
        half,
        ffi::RSMPI_COMM_NULL(),
        "C: MPI_Comm_free leaves MPI_COMM_NULL"
    );
}

/// D. `MPI_Comm_join` over a connected TCP socket pair on `127.0.0.1` between ranks 0 and 1 of
/// `comm` (MPI-4.1 section 11.10.5). Rank 0 listens on an ephemeral port and sends the number to
/// rank 1 over `comm`; rank 1 connects. Every other rank takes no part in this step and goes on to
/// the barrier that ends the scenario (it is not a skipped check: the two processes are the whole
/// step).
fn dyn_step_join(comm: &SimpleCommunicator) {
    use std::{
        net::{TcpListener, TcpStream},
        os::fd::AsRawFd,
    };
    let rank = comm.rank();
    if rank > 1 {
        return;
    }
    let stream = if rank == 0 {
        let listener = TcpListener::bind("127.0.0.1:0").expect("D: bind a loopback listener");
        let port = listener
            .local_addr()
            .expect("D: the listener's address")
            .port() as i32;
        check(
            unsafe {
                ffi::MPI_Send(
                    // SAFETY: `port` is readable for the one MPI_INT32_T being sent.
                    (&port as *const i32).cast(),
                    1,
                    ffi::RSMPI_INT32_T(),
                    1,
                    DYN_SOCKET_TAG,
                    comm.as_raw(),
                )
            },
            "MPI_Send of the port number",
        );
        let (stream, _) = listener.accept().expect("D: accept the connection");
        stream
    } else {
        let mut port = -1i32;
        check(
            unsafe {
                ffi::MPI_Recv(
                    // SAFETY: `port` is writable for the one MPI_INT32_T being received.
                    (&mut port as *mut i32).cast(),
                    1,
                    ffi::RSMPI_INT32_T(),
                    0,
                    DYN_SOCKET_TAG,
                    comm.as_raw(),
                    ffi::RSMPI_STATUS_IGNORE(),
                )
            },
            "MPI_Recv of the port number",
        );
        TcpStream::connect(("127.0.0.1", u16::try_from(port).expect("D: a port number")))
            .expect("D: connect to rank 0")
    };
    let mut inter = ffi::RSMPI_COMM_NULL();
    // SAFETY: Each rank owns its end of this connected TCP stream through the call.
    // Neither side has sent application data on the socket, and `inter` is writable.
    let rc = unsafe { ffi::MPI_Comm_join(stream.as_raw_fd(), &mut inter) };
    check(rc, "MPI_Comm_join");
    assert_ne!(
        inter,
        ffi::RSMPI_COMM_NULL(),
        "D: MPI_Comm_join wrote an inter-communicator"
    );
    assert!(dyn_is_inter(inter), "D: an inter-communicator");
    assert_eq!(
        dyn_comm_size(inter),
        1,
        "D: the local group is this process"
    );
    assert_eq!(
        dyn_remote_size(inter),
        1,
        "D: the remote group is the other process"
    );
    let got = dyn_inter_allreduce(inter, &[1, 500 + rank], ffi::RSMPI_SUM());
    assert_eq!(got, [1, 500 + (1 - rank)], "D: the other process's value");
    dyn_disconnect(&mut inter, "D: MPI_Comm_disconnect");
    // `stream` (and the listener of rank 0) close on every path out of this function.
    drop(stream);
}

/// The reason a leg gives for leaving a part of `dynamic_processes` out, from the environment
/// variable `name` (empty or unset: nothing is left out). The variables are set explicitly in
/// `.github/workflows/native.yml` (and `ci/run-native-scenarios.sh` for step B), never derived
/// here, and `ci/run-native-scenarios.sh` requires exactly the line printed below on every rank
/// when one is set, and the `ok` lines of the children when it is not.
fn dyn_left_out(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(reason) if !reason.trim().is_empty() => Some(reason),
        _ => None,
    }
}

/// `dynamic_processes`: A `MPI_Comm_spawn` (with and without the sentinels), B
/// `MPI_Comm_spawn_multiple` (with and without the sentinels), C `MPI_Open_port`, accept and
/// connect between two halves of the ranks, D `MPI_Comm_join` between ranks 0 and 1. Needs 2 to
/// 100 ranks.
///
/// A leg can leave the whole scenario (`RSMPI_NATIVE_NO_DYNAMIC_PROCESSES`), step C
/// (`RSMPI_NATIVE_NO_OPEN_PORT`) or step B (`RSMPI_NATIVE_NO_SPAWN_MULTIPLE`) out because its
/// library or launcher cannot do it; each of them says why in the variable, and every rank prints
/// one line that names it (`rank r: dynamic_processes: ... left out on this leg: <reason>`),
/// which the runner checks. The line does not say `NOT EXERCISED`: a leg that leaves something
/// out has to say so on purpose, and a leg without the variable cannot.
fn dynamic_processes(comm: &SimpleCommunicator) {
    let rank = comm.rank();
    if let Some(reason) = dyn_left_out("RSMPI_NATIVE_NO_DYNAMIC_PROCESSES") {
        println!("rank {rank}: dynamic_processes: left out on this leg: {reason}");
        return;
    }
    let size = comm.size();
    assert!(
        (2..=100).contains(&size),
        "dynamic_processes: 2 to 100 ranks (two halves, rank-tagged values)"
    );
    dyn_step_spawn(comm, true);
    dyn_step_spawn(comm, false);
    if let Some(reason) = dyn_left_out("RSMPI_NATIVE_NO_SPAWN_MULTIPLE") {
        println!(
            "rank {rank}: dynamic_processes: step B (MPI_Comm_spawn_multiple) left out on this leg: {reason}"
        );
    } else {
        dyn_step_spawn_multiple(comm, true);
        dyn_step_spawn_multiple(comm, false);
    }
    if let Some(reason) = dyn_left_out("RSMPI_NATIVE_NO_OPEN_PORT") {
        println!(
            "rank {rank}: dynamic_processes: step C (MPI_Open_port, accept, connect) left out on this leg: {reason}"
        );
    } else {
        dyn_step_accept_connect(comm);
    }
    dyn_step_join(comm);
}

/// Whether the arguments are those of a spawned child: the first one carries a step tag, or is
/// empty (no scenario has an empty name; a child that got one has a wrong `MPI_ARGV_NULL` and
/// reports it from `dyn_child_main`). A child is recognised after `MPI_Init_thread`, by
/// `MPI_Comm_get_parent`; this only keeps its arguments from being read as scenario names.
fn dyn_child_args() -> Option<()> {
    std::env::args()
        .nth(1)
        .filter(|a| a.is_empty() || a.starts_with(DYN_ARG_PREFIX))
        .map(|_| ())
}

/// The main of a spawned child (MPI is initialised, `parent` is the inter-communicator of
/// `MPI_Comm_get_parent`). It checks what the standard promises of a child, exchanges rank-tagged
/// values with the parents, reports its own failures to them (so a failed check fails the
/// parents' step as well), prints `child <label> rank <r>: ok`, disconnects from the parents and
/// finalizes. A failed check prints its reason and ends the child with status 1, after the
/// exchange (the parents must not be left waiting in it).
fn dyn_child_main(parent: ffi::MPI_Comm, args: &[String]) -> bool {
    let world = ffi::RSMPI_COMM_WORLD();
    let (rank, size) = (dyn_comm_rank(world), dyn_comm_size(world));
    let mut failures: Vec<String> = Vec::new();
    macro_rules! expect {
        ($ok:expr, $($msg:tt)*) => {
            if !($ok) {
                failures.push(format!($($msg)*));
            }
        };
    }
    expect!(
        dyn_is_inter(parent),
        "the parent communicator is an inter-communicator"
    );
    let parents = dyn_remote_size(parent);

    // MPI_APPNUM (section 11.10.3): the attribute of MPI_COMM_WORLD is a pointer to an int.
    let (mut value, mut flag): (*mut c_int, c_int) = (ptr::null_mut(), 0);
    check(
        unsafe {
            ffi::MPI_Comm_get_attr(
                world,
                ffi::RSMPI_APPNUM(),
                // SAFETY: WORLD is live, and `value` and `flag` are writable outputs.
                (&mut value as *mut *mut c_int).cast(),
                &mut flag,
            )
        },
        "MPI_Comm_get_attr(MPI_APPNUM)",
    );
    expect!(
        flag != 0 && !value.is_null(),
        "MPI_APPNUM is set on a spawned process"
    );
    let appnum = if flag != 0 && !value.is_null() {
        // SAFETY: A successful lookup with a set flag returns a pointer to an MPI-owned
        // c_int for MPI_APPNUM; MPI is still initialized and WORLD is still live.
        unsafe { *value }
    } else {
        -1
    };

    let with_args = !args.is_empty();
    let sent = dyn_inter_allreduce(
        parent,
        &[1, DYN_CHILD_BASE + rank, with_args as i32, appnum],
        ffi::RSMPI_SUM(),
    );
    // The parents sent [1, tag, kind and argument form, size of the children's world].
    let n = sent[0];
    expect!(
        n == parents && n > 0,
        "{n} parents sent a value, the remote size is {parents}"
    );
    let n = n.max(1);
    expect!(
        sent[1] == dyn_group_tag_sum(DYN_PARENT_BASE, n),
        "the parents' tags sum to {}",
        sent[1]
    );
    expect!(
        sent[2] % n == 0 && sent[3] % n == 0,
        "the parents agree on {:?}",
        &sent[2..]
    );
    let code = sent[2] / n;
    let (kind, parent_sent_args) = if code / 2 == 1 {
        (DynKind::Multiple, code % 2 == 1)
    } else {
        (DynKind::Spawn, code % 2 == 1)
    };
    expect!(
        sent[3] / n == size && kind.children() == size,
        "the world of the children has {size} processes, the parents expected {}",
        sent[3] / n
    );
    expect!(
        appnum == kind.appnum_of(rank),
        "MPI_APPNUM is {appnum}, the command of world rank {rank} is {}",
        kind.appnum_of(rank)
    );
    expect!(
        with_args == parent_sent_args,
        "arguments seen: {with_args}, the parents passed {parent_sent_args}"
    );
    let label = if with_args {
        let expected_tag = match kind {
            DynKind::Spawn => "spawn".to_string(),
            DynKind::Multiple => format!("multi{}", kind.appnum_of(rank)),
        };
        expect!(
            args == [format!("{DYN_ARG_PREFIX}{expected_tag}")],
            "the arguments are {args:?}, expected the tag {expected_tag}"
        );
        expected_tag
    } else {
        match kind {
            DynKind::Spawn => "spawn-noargv".to_string(),
            DynKind::Multiple => "multi-noargv".to_string(),
        }
    };

    let failed = !failures.is_empty();
    let from_parents = dyn_inter_allreduce(parent, &[failed as i32], ffi::RSMPI_MAX());
    expect!(from_parents == [0], "the parents report a failed check");
    let failed = !failures.is_empty();
    for reason in &failures {
        println!("child {label} rank {rank}: FAILED: {reason}");
    }
    let mut parent = parent;
    dyn_disconnect(&mut parent, "child: MPI_Comm_disconnect");
    if !failed {
        println!("child {label} rank {rank}: ok");
    }
    let _ = std::io::stdout().flush();
    !failed
}

/// `size_of` of C `long double`: 16 bytes on x86-64 and on AArch64 Linux, 8 on Apple silicon
/// and on Windows.
const LONG_DOUBLE_SIZE: usize = if cfg!(any(
    all(target_arch = "aarch64", target_vendor = "apple"),
    windows
)) {
    8
} else {
    16
};
/// `size_of` of C `wchar_t`.
const WCHAR_SIZE: usize = if cfg!(windows) { 2 } else { 4 };

/// One predefined datatype: its accessor, the `MPI_Type_get_name` name, and the
/// size in bytes of the data it describes (`MPI_Type_size`).
struct Predefined {
    accessor: &'static str,
    datatype: fn() -> ffi::MPI_Datatype,
    /// The name `MPI_Type_get_name` returns. Both CI libraries name `LONG_LONG` as
    /// `MPI_LONG_LONG_INT` and `C_FLOAT_COMPLEX` as `MPI_C_COMPLEX`, as the aliases of the
    /// C header share one handle.
    name: &'static str,
    size: usize,
    /// Shares its handle with the previous entry.
    alias: bool,
}

macro_rules! predefined {
    ($accessor:ident, $name:literal, $size:expr) => {
        Predefined {
            accessor: stringify!($accessor),
            datatype: ffi::$accessor,
            name: $name,
            size: $size,
            alias: false,
        }
    };
    // A second spelling of the previous entry's handle.
    (alias $accessor:ident, $name:literal, $size:expr) => {
        Predefined {
            accessor: stringify!($accessor),
            datatype: ffi::$accessor,
            name: $name,
            size: $size,
            alias: true,
        }
    };
}

/// The datatypes carried with the constants. The Fortran sizes are the standard kinds
/// (`INTEGER4` is 4 bytes; `REAL16` and `COMPLEX32` are 16 and 32 bytes on both CI libraries); the scenario assumes an MPI library built with Fortran support.
fn predefined_table() -> Vec<Predefined> {
    vec![
        predefined!(RSMPI_CHAR, "MPI_CHAR", 1),
        predefined!(RSMPI_SIGNED_CHAR, "MPI_SIGNED_CHAR", 1),
        predefined!(RSMPI_UNSIGNED_CHAR, "MPI_UNSIGNED_CHAR", 1),
        predefined!(RSMPI_SHORT, "MPI_SHORT", size_of::<c_short>()),
        predefined!(
            RSMPI_UNSIGNED_SHORT,
            "MPI_UNSIGNED_SHORT",
            size_of::<c_short>()
        ),
        predefined!(RSMPI_INT, "MPI_INT", size_of::<c_int>()),
        predefined!(RSMPI_UNSIGNED, "MPI_UNSIGNED", size_of::<c_uint>()),
        predefined!(RSMPI_LONG, "MPI_LONG", size_of::<c_long>()),
        predefined!(
            RSMPI_UNSIGNED_LONG,
            "MPI_UNSIGNED_LONG",
            size_of::<c_long>()
        ),
        predefined!(RSMPI_LONG_LONG, "MPI_LONG_LONG_INT", 8),
        predefined!(alias RSMPI_LONG_LONG_INT, "MPI_LONG_LONG_INT", 8),
        predefined!(RSMPI_UNSIGNED_LONG_LONG, "MPI_UNSIGNED_LONG_LONG", 8),
        predefined!(RSMPI_LONG_DOUBLE, "MPI_LONG_DOUBLE", LONG_DOUBLE_SIZE),
        predefined!(RSMPI_WCHAR, "MPI_WCHAR", WCHAR_SIZE),
        predefined!(RSMPI_PACKED, "MPI_PACKED", 1),
        predefined!(RSMPI_AINT, "MPI_AINT", size_of::<ffi::MPI_Aint>()),
        predefined!(RSMPI_COUNT, "MPI_COUNT", size_of::<ffi::MPI_Count>()),
        predefined!(RSMPI_OFFSET, "MPI_OFFSET", size_of::<ffi::MPI_Offset>()),
        predefined!(RSMPI_C_COMPLEX, "MPI_C_COMPLEX", 8),
        predefined!(alias RSMPI_C_FLOAT_COMPLEX, "MPI_C_COMPLEX", 8),
        // `RSMPI_FLOAT_COMPLEX_fn` is what `Complex32` uses; `mpi-sys` defines it as
        // `MPI_C_FLOAT_COMPLEX`.
        predefined!(alias RSMPI_FLOAT_COMPLEX_fn, "MPI_C_COMPLEX", 8),
        predefined!(RSMPI_C_DOUBLE_COMPLEX, "MPI_C_DOUBLE_COMPLEX", 16),
        predefined!(
            RSMPI_C_LONG_DOUBLE_COMPLEX,
            "MPI_C_LONG_DOUBLE_COMPLEX",
            2 * LONG_DOUBLE_SIZE
        ),
        predefined!(RSMPI_CXX_BOOL, "MPI_CXX_BOOL", 1),
        predefined!(RSMPI_CXX_FLOAT_COMPLEX, "MPI_CXX_FLOAT_COMPLEX", 8),
        predefined!(RSMPI_CXX_DOUBLE_COMPLEX, "MPI_CXX_DOUBLE_COMPLEX", 16),
        predefined!(
            RSMPI_CXX_LONG_DOUBLE_COMPLEX,
            "MPI_CXX_LONG_DOUBLE_COMPLEX",
            2 * LONG_DOUBLE_SIZE
        ),
        // The pair types: `MPI_Type_size` counts the two members, without padding.
        predefined!(RSMPI_FLOAT_INT, "MPI_FLOAT_INT", 4 + 4),
        predefined!(RSMPI_DOUBLE_INT, "MPI_DOUBLE_INT", 8 + 4),
        predefined!(RSMPI_LONG_INT, "MPI_LONG_INT", size_of::<c_long>() + 4),
        predefined!(RSMPI_SHORT_INT, "MPI_SHORT_INT", size_of::<c_short>() + 4),
        predefined!(RSMPI_2INT, "MPI_2INT", 4 + 4),
        predefined!(
            RSMPI_LONG_DOUBLE_INT,
            "MPI_LONG_DOUBLE_INT",
            LONG_DOUBLE_SIZE + 4
        ),
        // Fortran.
        predefined!(RSMPI_INTEGER, "MPI_INTEGER", 4),
        predefined!(RSMPI_INTEGER1, "MPI_INTEGER1", 1),
        predefined!(RSMPI_INTEGER2, "MPI_INTEGER2", 2),
        predefined!(RSMPI_INTEGER4, "MPI_INTEGER4", 4),
        predefined!(RSMPI_INTEGER8, "MPI_INTEGER8", 8),
        predefined!(RSMPI_REAL, "MPI_REAL", 4),
        predefined!(RSMPI_REAL4, "MPI_REAL4", 4),
        predefined!(RSMPI_REAL8, "MPI_REAL8", 8),
        predefined!(RSMPI_DOUBLE_PRECISION, "MPI_DOUBLE_PRECISION", 8),
        predefined!(RSMPI_COMPLEX, "MPI_COMPLEX", 8),
        predefined!(RSMPI_COMPLEX8, "MPI_COMPLEX8", 8),
        predefined!(RSMPI_REAL16, "MPI_REAL16", 16),
        predefined!(RSMPI_COMPLEX16, "MPI_COMPLEX16", 16),
        predefined!(RSMPI_COMPLEX32, "MPI_COMPLEX32", 32),
        predefined!(RSMPI_DOUBLE_COMPLEX, "MPI_DOUBLE_COMPLEX", 16),
        predefined!(RSMPI_LOGICAL, "MPI_LOGICAL", 4),
        predefined!(RSMPI_CHARACTER, "MPI_CHARACTER", 1),
        predefined!(RSMPI_2INTEGER, "MPI_2INTEGER", 8),
        predefined!(RSMPI_2REAL, "MPI_2REAL", 8),
        predefined!(RSMPI_2DOUBLE_PRECISION, "MPI_2DOUBLE_PRECISION", 16),
    ]
}

/// Every carried predefined datatype reports its standard name and the size of its C (or
/// Fortran) type, is not `MPI_DATATYPE_NULL`, and differs from every other one except the
/// two C aliases that name the same type.
fn predefined_datatypes(_comm: &SimpleCommunicator) {
    let table = predefined_table();
    let null = ffi::RSMPI_DATATYPE_NULL();
    let mut seen = HashSet::new();
    for entry in &table {
        let datatype = (entry.datatype)();
        let accessor = entry.accessor;
        assert_ne!(datatype, null, "{accessor} is MPI_DATATYPE_NULL");

        let mut buffer = [0 as c_char; ffi::RSMPI_MAX_OBJECT_NAME];
        let mut length: c_int = -1;
        check(
            unsafe { ffi::MPI_Type_get_name(datatype, buffer.as_mut_ptr(), &mut length) },
            "MPI_Type_get_name",
        );
        let name = unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_str()
            .unwrap_or("<not UTF-8>");
        assert_eq!(name, entry.name, "{accessor}: MPI_Type_get_name");
        assert_eq!(length as usize, name.len(), "{accessor}: name length");

        let mut size: c_int = -1;
        check(
            unsafe { ffi::MPI_Type_size(datatype, &mut size) },
            "MPI_Type_size",
        );
        assert_eq!(size as usize, entry.size, "{accessor}: MPI_Type_size");

        // The aliases of the C header share one handle; everything else is distinct.
        assert!(
            seen.insert(datatype) || entry.alias,
            "{accessor}: handle {datatype:#x} duplicates another datatype"
        );
    }
    assert_eq!(
        ffi::RSMPI_LONG_LONG(),
        ffi::RSMPI_LONG_LONG_INT(),
        "LONG_LONG alias"
    );
    assert_eq!(
        ffi::RSMPI_C_COMPLEX(),
        ffi::RSMPI_C_FLOAT_COMPLEX(),
        "C_COMPLEX alias"
    );
    assert_eq!(
        ffi::RSMPI_FLOAT_COMPLEX_fn(),
        ffi::RSMPI_C_FLOAT_COMPLEX(),
        "FLOAT_COMPLEX_fn alias"
    );
}

/// `MPI_Allreduce` of one element through the raw `ffi`, as a host would call it.
fn raw_all_reduce<T: Copy>(
    comm: &SimpleCommunicator,
    value: T,
    datatype: ffi::MPI_Datatype,
    op: ffi::MPI_Op,
) -> T {
    let mut result = value;
    check(
        unsafe {
            ffi::MPI_Allreduce(
                &value as *const T as *const c_void,
                &mut result as *mut T as *mut c_void,
                1,
                datatype,
                op,
                comm.as_raw(),
            )
        },
        "MPI_Allreduce",
    );
    result
}

/// A named op handle and the fold that gives its expected result. The fold is checked: it is
/// `None` where the arithmetic overflows, so that an input that does not fit fails loudly.
type NamedOp<T> = (&'static str, ffi::MPI_Op, fn(T, T) -> Option<T>);

/// Folds `values` with `f`, front to back; `None` on overflow.
fn fold_checked<T: Copy>(values: &[T], f: fn(T, T) -> Option<T>) -> Option<T> {
    values[1..].iter().try_fold(values[0], |a, &b| f(a, b))
}

/// Launch-free: for every rank count in `2..=MAX_COUNT_CHECKED`, the results of `ops` on
/// `value(0..count)` do not overflow, are pairwise different, and are the same for two orders of
/// the fold, forward and reversed (not every order: that every order gives the same result follows
/// from the closed forms in `all_reduce_arithmetic_and_bit_ops`). The standard does not fix the
/// order in which a library reduces.
/// `MAX_COUNT_CHECKED` is arbitrary: it bounds the cost of the loop, not the claim, which rests on
/// the closed forms in `all_reduce_arithmetic_and_bit_ops`.
fn assert_ops_tell_apart_at_every_count<T: Copy + PartialEq + std::fmt::Debug>(
    what: &str,
    value: impl Fn(i32) -> T,
    ops: &[NamedOp<T>],
) {
    const MAX_COUNT_CHECKED: i32 = 1024;
    for count in 2..=MAX_COUNT_CHECKED {
        let all: Vec<T> = (0..count).map(&value).collect();
        let mut reversed = all.clone();
        reversed.reverse();
        let mut expected = Vec::new();
        for (name, _, f) in ops {
            let forward = fold_checked(&all, *f)
                .unwrap_or_else(|| panic!("{what}: {name} overflows at {count} ranks"));
            let backward = fold_checked(&reversed, *f)
                .unwrap_or_else(|| panic!("{what}: {name} overflows at {count} ranks"));
            assert_eq!(
                forward, backward,
                "{what}: {name} depends on the order of the fold at {count} ranks"
            );
            expected.push(forward);
        }
        for i in 0..expected.len() {
            for j in 0..i {
                assert_ne!(
                    expected[i], expected[j],
                    "{what}: the inputs do not tell {} from {} at {count} ranks",
                    ops[i].0, ops[j].0
                );
            }
        }
    }
}

/// `ops`: name, op handle, checked fold over the values of all ranks. The inputs are asserted to
/// give pairwise different results at this rank count and, launch-free, at every count from 2 to
/// 1024, so swapping two op handles cannot pass. `1` rank is out of scope: the distinctness
/// assertion fires there (every op returns the one value), which is a loud and correct failure.
fn check_ops<T: Copy + PartialEq + std::fmt::Debug>(
    comm: &SimpleCommunicator,
    what: &str,
    datatype: ffi::MPI_Datatype,
    value: impl Fn(i32) -> T,
    ops: &[NamedOp<T>],
) {
    assert_ops_tell_apart_at_every_count(what, &value, ops);
    let all: Vec<T> = (0..comm.size()).map(&value).collect();
    let expected: Vec<T> = ops
        .iter()
        .map(|(name, _, f)| {
            fold_checked(&all, *f)
                .unwrap_or_else(|| panic!("{what}: {name} overflows at {} ranks", all.len()))
        })
        .collect();
    for i in 0..expected.len() {
        for j in 0..i {
            assert_ne!(
                expected[i], expected[j],
                "{what}: the inputs do not tell {} from {}",
                ops[i].0, ops[j].0
            );
        }
    }
    for ((name, op, _), expected) in ops.iter().zip(expected) {
        let got = raw_all_reduce(comm, value(comm.rank()), datatype, *op);
        assert_eq!(got, expected, "{what}: {name}");
    }
}

/// Bits 0 and 1 of the bit-op inputs: rank 0 has `0b011`, rank 1 has `0b101`, every other rank 0.
fn low_bits(rank: i32) -> u8 {
    match rank {
        0 => 0b011,
        1 => 0b101,
        _ => 0,
    }
}

/// `PROD`, `BAND`, `BOR` and `BXOR`. The product differs from the sum (and from `MAX`), and the
/// three bit operations differ on the chosen bit patterns, at every rank count from 2 (not
/// verified at 1 rank: `check_ops` fails there by design). The inputs are fixed by closed forms;
/// `check_ops` also asserts them launch-free for 2 to 1024 ranks, with checked arithmetic.
///
/// - `prod i32` and `prod f64`: rank 0 has `5` (`2.5`), rank 1 has `3` (`1.5`), every other rank
///   `+1` if its rank is even and `-1` if odd. `PROD` is `15` (`3.75`) times the sign of the
///   number of `-1` inputs, `SUM` is `8` (`4.0`) plus `1` for every even rank from 2 minus `1`
///   for every odd rank from 3, so it is `8` or `9` (`4.0` or `5.0`), and `MAX` is `5`. These are
///   pairwise different and never overflow. Every partial result of the `f64` case is a multiple
///   of `0.25` below 2^53, hence exact, so the order in which a library reduces cannot change
///   the result. MPI does not fix that order: changing it "may change the result of the
///   reduction for operations that are not strictly associative and commutative" (MPI-4.1,
///   section 7.9.1, on `MPI_Reduce`; <https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node130.htm>).
///   The loop checks two orders, forward and reversed; that every order agrees follows from this
///   closed form.
/// - bit ops: bit 1 is set on rank 0 only, so `BAND` has it clear and `BOR` and `BXOR` set;
///   bit 0 is set on ranks 0 and 1 only, so `BOR` has it set and `BXOR` clear. This tells the
///   three apart at every count from 2, whatever the other bits are. The top bit is set on every
///   rank, so that a signed datatype or a logical operation would give another answer, and the
///   bit `8 + r % 20` (`u32`) or `3 + r % 4` (`u8`) makes the rank's contribution visible; no
///   shift reaches the width of the type.
fn all_reduce_arithmetic_and_bit_ops(comm: &SimpleCommunicator) {
    // Rank 0: 5, rank 1: 3, then alternately +1 and -1 (see above).
    fn sign(r: i32) -> i32 {
        if r % 2 == 0 {
            1
        } else {
            -1
        }
    }
    check_ops(
        comm,
        "prod i32",
        ffi::RSMPI_INT(),
        |r| match r {
            0 => 5,
            1 => 3,
            _ => sign(r),
        },
        &[
            ("prod", ffi::RSMPI_PROD(), |a: i32, b| a.checked_mul(b)),
            ("sum", ffi::RSMPI_SUM(), |a, b| a.checked_add(b)),
            ("max", ffi::RSMPI_MAX(), |a: i32, b| Some(a.max(b))),
        ],
    );
    check_ops(
        comm,
        "prod f64",
        ffi::RSMPI_DOUBLE(),
        |r| match r {
            0 => 2.5,
            1 => 1.5,
            _ => f64::from(sign(r)),
        },
        &[
            ("prod", ffi::RSMPI_PROD(), |a, b| Some(a * b)),
            ("sum", ffi::RSMPI_SUM(), |a, b| Some(a + b)),
        ],
    );
    check_ops(
        comm,
        "bit ops u32",
        ffi::RSMPI_UNSIGNED(),
        |r| 0x8000_0000u32 | u32::from(low_bits(r)) | (1 << (8 + r % 20)),
        &[
            ("band", ffi::RSMPI_BAND(), |a, b| Some(a & b)),
            ("bor", ffi::RSMPI_BOR(), |a, b| Some(a | b)),
            ("bxor", ffi::RSMPI_BXOR(), |a, b| Some(a ^ b)),
        ],
    );
    check_ops(
        comm,
        "bit ops u8",
        ffi::RSMPI_UNSIGNED_CHAR(),
        |r| 0x80u8 | low_bits(r) | (1 << (3 + r % 4)),
        &[
            ("band", ffi::RSMPI_BAND(), |a, b| Some(a & b)),
            ("bor", ffi::RSMPI_BOR(), |a, b| Some(a | b)),
            ("bxor", ffi::RSMPI_BXOR(), |a, b| Some(a ^ b)),
        ],
    );
}

/// `LAND`, `LOR` and `LXOR` on C `int`, on three input sets. All ranks non-zero, with values
/// whose bitwise AND is 0 (so `LAND` is not `BAND`); exactly one rank non-zero; all zero.
fn all_reduce_logical_ops(comm: &SimpleCommunicator) {
    let int = ffi::RSMPI_INT();
    let (land, lor, lxor) = (ffi::RSMPI_LAND(), ffi::RSMPI_LOR(), ffi::RSMPI_LXOR());
    let size = comm.size();
    let rank = comm.rank();
    // (inputs, expected LAND, LOR, LXOR as booleans)
    let sets: [(&str, i32, [bool; 3]); 3] = [
        // 2, 4, 8, 16: pairwise disjoint bits, all non-zero. LXOR is the parity of `size`.
        ("all non-zero", 2 << rank, [true, true, size % 2 == 1]),
        // Only rank 1 contributes a non-zero value.
        (
            "one non-zero",
            if rank == 1 { 3 } else { 0 },
            [false, true, true],
        ),
        ("all zero", 0, [false, false, false]),
    ];
    for (what, mine, expected) in sets {
        for ((name, op), expected) in [("land", land), ("lor", lor), ("lxor", lxor)]
            .into_iter()
            .zip(expected)
        {
            let got = raw_all_reduce(comm, mine, int, op);
            assert!(
                got == 0 || got == 1,
                "{what} {name}: result {got} is not 0 or 1"
            );
            assert_eq!(got == 1, expected, "{what} {name}");
        }
    }
}

/// A value and the index that came with it, as `MPI_DOUBLE_INT`, `MPI_FLOAT_INT`, ... lay out.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pair<V: Copy> {
    value: V,
    index: c_int,
}

/// `MAXLOC` and `MINLOC` of `Pair<V>` with the pair datatype `datatype`. `value(rank, set)`
/// gives the values; the first set has a tie for the maximum at ranks 1 and 2 (4 ranks) and the
/// second ties for both extremes (ranks 0 and 2, ranks 1 and 3). The index of a tie is the smaller one.
fn check_maxloc_minloc<V>(
    comm: &SimpleCommunicator,
    what: &str,
    datatype: ffi::MPI_Datatype,
    value: impl Fn(i32, usize) -> V,
) where
    V: Copy + PartialOrd + std::fmt::Debug,
{
    for set in 0..2 {
        let all: Vec<Pair<V>> = (0..comm.size())
            .map(|r| Pair {
                value: value(r, set),
                index: 100 + r,
            })
            .collect();
        let pick = |better: fn(&V, &V) -> bool| {
            all.iter().copied().fold(all[0], |best, p| {
                if better(&p.value, &best.value) {
                    p
                } else {
                    best
                }
            })
        };
        let max = pick(|a, b| a > b);
        let min = pick(|a, b| a < b);
        assert_ne!(
            max, min,
            "{what} set {set}: inputs do not tell max from min"
        );
        let mine = all[comm.rank() as usize];
        assert_eq!(
            raw_all_reduce(comm, mine, datatype, ffi::RSMPI_MAXLOC()),
            max,
            "{what} set {set}: maxloc"
        );
        assert_eq!(
            raw_all_reduce(comm, mine, datatype, ffi::RSMPI_MINLOC()),
            min,
            "{what} set {set}: minloc"
        );
    }
}

fn all_reduce_maxloc_minloc(comm: &SimpleCommunicator) {
    // Set 0: 3, 9, 9, 1 (a tie for the maximum, the smaller rank wins; at 2 ranks 3, 9).
    // Set 1: 2, 5, 2, 5 (ties for both extremes at 4 ranks; at 2 ranks 2, 5).
    fn values(rank: i32, set: usize) -> i32 {
        let table: [[i32; 4]; 2] = [[3, 9, 9, 1], [2, 5, 2, 5]];
        table[set][rank as usize % 4]
    }
    check_maxloc_minloc(comm, "double_int", ffi::RSMPI_DOUBLE_INT(), |r, s| {
        values(r, s) as f64 + 0.5
    });
    check_maxloc_minloc(comm, "float_int", ffi::RSMPI_FLOAT_INT(), |r, s| {
        values(r, s) as f32 + 0.5
    });
    check_maxloc_minloc(comm, "long_int", ffi::RSMPI_LONG_INT(), |r, s| {
        (values(r, s) as c_long) << 33
    });
    check_maxloc_minloc(comm, "short_int", ffi::RSMPI_SHORT_INT(), |r, s| {
        values(r, s) as c_short * 1000
    });
    check_maxloc_minloc(comm, "2int", ffi::RSMPI_2INT(), |r, s| values(r, s) - 50);
}

/// `MPI_IN_PLACE` through raw `ffi`: `RSMPI_IN_PLACE()` is the loaded family's own value. A
/// wrong value would make MPI read the pointer as a send buffer (an address such as `0x1` or
/// `-1`), so these calls could not give the asserted results by accident.
fn in_place(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    let int = ffi::RSMPI_INT();
    let in_place = ffi::RSMPI_IN_PLACE();
    assert!(!in_place.is_null(), "MPI_IN_PLACE is not null");
    let triangle = size * (size + 1) / 2;

    // MPI_Allreduce: every rank reduces over its own recv buffer.
    let mut buf = [rank + 1, 10 * (rank + 1)];
    check(
        unsafe {
            ffi::MPI_Allreduce(
                in_place,
                buf.as_mut_ptr().cast(),
                2,
                int,
                ffi::RSMPI_SUM(),
                comm.as_raw(),
            )
        },
        "MPI_Allreduce in place",
    );
    assert_eq!(buf, [triangle, 10 * triangle], "Allreduce in place");

    // MPI_Reduce: in place at the root only. The root's own contribution is in its recv buffer;
    // the other ranks pass their buffer as the send buffer (their recv buffer is not significant,
    // so a null pointer) and it must come back unchanged.
    let root = size - 1;
    let mut buf = [rank + 1, 100 * (rank + 1)];
    let before = buf;
    check(
        unsafe {
            let (sendbuf, recvbuf): (*const c_void, *mut c_void) = if rank == root {
                (in_place, buf.as_mut_ptr().cast())
            } else {
                (buf.as_ptr().cast(), ptr::null_mut())
            };
            ffi::MPI_Reduce(
                sendbuf,
                recvbuf,
                2,
                int,
                ffi::RSMPI_SUM(),
                root,
                comm.as_raw(),
            )
        },
        "MPI_Reduce in place",
    );
    if rank == root {
        assert_eq!(
            buf,
            [triangle, 100 * triangle],
            "Reduce in place at the root"
        );
    } else {
        assert_eq!(
            buf, before,
            "Reduce: a non-root send buffer is not modified"
        );
    }

    // MPI_Allgather: the rank's block sits at its own position of the recv buffer.
    let mut gathered = vec![-1 as c_int; 2 * size as usize];
    gathered[2 * rank as usize] = rank;
    gathered[2 * rank as usize + 1] = 1000 + rank;
    check(
        unsafe {
            ffi::MPI_Allgather(
                in_place,
                0,
                int,
                gathered.as_mut_ptr().cast(),
                2,
                int,
                comm.as_raw(),
            )
        },
        "MPI_Allgather in place",
    );
    let expected: Vec<c_int> = (0..size).flat_map(|r| [r, 1000 + r]).collect();
    assert_eq!(gathered, expected, "Allgather in place");

    // MPI_Allgatherv: rank r contributes r + 1 elements, at the displacements of the counts.
    let counts: Vec<c_int> = (0..size).map(|r| r + 1).collect();
    let displs: Vec<c_int> = counts
        .iter()
        .scan(0, |at, &c| {
            let d = *at;
            *at += c;
            Some(d)
        })
        .collect();
    let total: c_int = counts.iter().sum();
    let mut gathered = vec![-1 as c_int; total as usize];
    for i in 0..counts[rank as usize] {
        gathered[(displs[rank as usize] + i) as usize] = 100 * rank + i;
    }
    check(
        unsafe {
            ffi::MPI_Allgatherv(
                in_place,
                0,
                int,
                gathered.as_mut_ptr().cast(),
                counts.as_ptr(),
                displs.as_ptr(),
                int,
                comm.as_raw(),
            )
        },
        "MPI_Allgatherv in place",
    );
    let expected: Vec<c_int> = (0..size)
        .flat_map(|r| (0..counts[r as usize]).map(move |i| 100 * r + i))
        .collect();
    assert_eq!(gathered, expected, "Allgatherv in place");

    // MPI_Scan (inclusive) and MPI_Exscan (exclusive; rank 0's result is undefined).
    let mut buf = [rank + 1];
    check(
        unsafe {
            ffi::MPI_Scan(
                in_place,
                buf.as_mut_ptr().cast(),
                1,
                int,
                ffi::RSMPI_SUM(),
                comm.as_raw(),
            )
        },
        "MPI_Scan in place",
    );
    assert_eq!(buf[0], (rank + 1) * (rank + 2) / 2, "Scan in place");
    let mut buf = [rank + 1];
    check(
        unsafe {
            ffi::MPI_Exscan(
                in_place,
                buf.as_mut_ptr().cast(),
                1,
                int,
                ffi::RSMPI_SUM(),
                comm.as_raw(),
            )
        },
        "MPI_Exscan in place",
    );
    if rank > 0 {
        assert_eq!(buf[0], rank * (rank + 1) / 2, "Exscan in place");
    }
}

/// `MPI_UNWEIGHTED` and `MPI_WEIGHTS_EMPTY` through `MPI_Dist_graph_create_adjacent` (opened on
/// the `OUT_HANDLE_KINDS` allowlist), read back with `MPI_Dist_graph_neighbors_count` and
/// `MPI_Dist_graph_neighbors`. The ring graph has one in-neighbour (rank - 1) and one
/// out-neighbour (rank + 1) per rank; `reorder` is 0, so the ranks are kept.
fn dist_graph_weights(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    let unweighted = ffi::RSMPI_UNWEIGHTED();
    let weights_empty = ffi::RSMPI_WEIGHTS_EMPTY();
    assert!(
        !unweighted.is_null() && !weights_empty.is_null(),
        "weight sentinels are not null"
    );
    assert_ne!(unweighted, weights_empty, "the weight sentinels differ");

    let (prev, next) = ((rank + size - 1) % size, (rank + 1) % size);
    let create = |indegree: Count,
                  sources: *const c_int,
                  sourceweights: *const c_int,
                  outdegree: Count,
                  destinations: *const c_int,
                  destweights: *const c_int|
     -> ffi::MPI_Comm {
        let mut graph: ffi::MPI_Comm = ffi::RSMPI_COMM_NULL();
        check(
            unsafe {
                ffi::MPI_Dist_graph_create_adjacent(
                    comm.as_raw(),
                    indegree,
                    sources,
                    sourceweights,
                    outdegree,
                    destinations,
                    destweights,
                    ffi::RSMPI_INFO_NULL(),
                    0,
                    &mut graph,
                )
            },
            "MPI_Dist_graph_create_adjacent",
        );
        assert_ne!(
            graph,
            ffi::RSMPI_COMM_NULL(),
            "a graph communicator was written"
        );
        graph
    };
    // Reads the counts and, with room for `indegree`/`outdegree` entries, the neighbour lists
    // (weights go to the given pointers, which may be a sentinel).
    let neighbors = |graph: ffi::MPI_Comm,
                     sourceweights: *mut c_int,
                     destweights: *mut c_int|
     -> (Count, Count, Count, Vec<c_int>, Vec<c_int>) {
        let (mut indegree, mut outdegree, mut weighted): (Count, Count, Count) = (-1, -1, -1);
        check(
            unsafe {
                ffi::MPI_Dist_graph_neighbors_count(
                    graph,
                    &mut indegree,
                    &mut outdegree,
                    &mut weighted,
                )
            },
            "MPI_Dist_graph_neighbors_count",
        );
        let mut sources = vec![-1 as c_int; indegree.max(0) as usize];
        let mut destinations = vec![-1 as c_int; outdegree.max(0) as usize];
        check(
            unsafe {
                ffi::MPI_Dist_graph_neighbors(
                    graph,
                    indegree,
                    sources.as_mut_ptr(),
                    sourceweights,
                    outdegree,
                    destinations.as_mut_ptr(),
                    destweights,
                )
            },
            "MPI_Dist_graph_neighbors",
        );
        (indegree, outdegree, weighted, sources, destinations)
    };
    let free = |mut graph: ffi::MPI_Comm| {
        check(unsafe { ffi::MPI_Comm_free(&mut graph) }, "MPI_Comm_free");
        assert_eq!(graph, ffi::RSMPI_COMM_NULL(), "Comm_free writes COMM_NULL");
    };

    let sources = [prev];
    let destinations = [next];

    // UNWEIGHTED: not a weighted graph; the neighbour lists are the ring.
    let graph = create(
        1,
        sources.as_ptr(),
        unweighted,
        1,
        destinations.as_ptr(),
        unweighted,
    );
    let (indegree, outdegree, weighted, got_sources, got_destinations) =
        neighbors(graph, unweighted, unweighted);
    assert_eq!((indegree, outdegree), (1, 1), "unweighted degrees");
    assert_eq!(
        weighted, 0,
        "a graph built with MPI_UNWEIGHTED is not weighted"
    );
    assert_eq!(got_sources, [prev], "unweighted in-neighbours");
    assert_eq!(got_destinations, [next], "unweighted out-neighbours");
    free(graph);

    // Real weights: a weighted graph, whose weights come back (a pointer that is read as the
    // sentinel would not give them).
    let (source_weight, dest_weight) = ([rank + 5], [rank + 50]);
    let graph = create(
        1,
        sources.as_ptr(),
        source_weight.as_ptr(),
        1,
        destinations.as_ptr(),
        dest_weight.as_ptr(),
    );
    let (mut got_source_weight, mut got_dest_weight) = ([-1 as c_int], [-1 as c_int]);
    let (_, _, weighted, got_sources, got_destinations) = neighbors(
        graph,
        got_source_weight.as_mut_ptr(),
        got_dest_weight.as_mut_ptr(),
    );
    assert_eq!(weighted, 1, "a graph with weights is weighted");
    assert_eq!(
        (got_sources, got_destinations),
        (vec![prev], vec![next]),
        "weighted neighbours"
    );
    assert_eq!(got_source_weight, [rank + 5], "in-weight");
    assert_eq!(got_dest_weight, [rank + 50], "out-weight");
    free(graph);

    // WEIGHTS_EMPTY: a weighted graph without edges (degree 0 on every rank).
    let graph = create(0, ptr::null(), weights_empty, 0, ptr::null(), weights_empty);
    let (indegree, outdegree, weighted, got_sources, got_destinations) =
        neighbors(graph, weights_empty, weights_empty);
    assert_eq!((indegree, outdegree), (0, 0), "empty degrees");
    assert_eq!(
        weighted, 1,
        "a graph built with MPI_WEIGHTS_EMPTY is weighted"
    );
    assert!(
        got_sources.is_empty() && got_destinations.is_empty(),
        "empty neighbour lists"
    );
    free(graph);
}

/// A group handle made by a raw call, freed on drop. `MPI_GROUP_EMPTY` is not freed: it is the
/// predefined handle of the empty group (MPI-4.1 section 7.3.1), and an empty result of a set
/// operation may be that handle (section 7.3.2).
struct RawGroup(ffi::MPI_Group);

unsafe impl AsRaw for RawGroup {
    type Raw = ffi::MPI_Group;
    fn as_raw(&self) -> Self::Raw {
        self.0
    }
}

impl Group for RawGroup {}

impl Drop for RawGroup {
    fn drop(&mut self) {
        if self.0 == ffi::RSMPI_GROUP_EMPTY() || self.0 == ffi::RSMPI_GROUP_NULL() {
            return;
        }
        let rc = unsafe { ffi::MPI_Group_free(&mut self.0) };
        if !thread::panicking() {
            check(rc, "MPI_Group_free");
            assert_eq!(self.0, ffi::RSMPI_GROUP_NULL(), "Group_free writes NULL");
        }
    }
}

/// Runs a group constructor whose only out-handle starts as `MPI_GROUP_NULL`, so that a dropped
/// write-back shows as a null result.
fn new_group(call: impl FnOnce(*mut ffi::MPI_Group) -> c_int, what: &str) -> RawGroup {
    let mut group = ffi::RSMPI_GROUP_NULL();
    check(call(&mut group), what);
    assert_ne!(group, ffi::RSMPI_GROUP_NULL(), "{what} wrote a group");
    RawGroup(group)
}

/// The ranks `MPI_Group_range_incl` and `_excl` select from the triples
/// `(first, last, stride)` (MPI-4.1 section 7.3.2), in triple order.
fn expand_ranges(triples: &[[c_int; 3]]) -> Vec<c_int> {
    let mut ranks = Vec::new();
    for &[first, last, stride] in triples {
        assert_ne!(stride, 0, "a range needs a nonzero stride");
        let mut r = i64::from(first);
        while (stride > 0 && r <= i64::from(last)) || (stride < 0 && r >= i64::from(last)) {
            ranks.push(r as c_int);
            r += i64::from(stride);
        }
    }
    ranks
}

/// The members of `group` as ranks of `world`, in the group's order.
fn group_world_ranks(group: &impl Group, world: &impl Group) -> Vec<c_int> {
    let ids: Vec<c_int> = (0..group.size()).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    group
        .translate_ranks(&ids, world)
        .into_iter()
        .map(|r| r.expect("a member of the group is in the world group"))
        .collect()
}

/// The world ranks of the members of `comm`, listed by its rank order.
fn comm_world_ranks(comm: &impl Communicator, world_rank: c_int) -> Vec<c_int> {
    let mut ranks = vec![-1 as c_int; comm.size() as usize];
    comm.all_gather_into(&world_rank, &mut ranks[..]);
    ranks
}

/// The communicator, group and topology constructors, opened on the `OUT_HANDLE_KINDS`
/// allowlist: `MPI_Comm_split`, `_split_type`, `_create`, `_create_group`, `_dup_with_info`,
/// `MPI_Comm_get_info`, `MPI_Cart_create`, `MPI_Cart_sub`, `MPI_Graph_create`,
/// `MPI_Dist_graph_create` and the group set operations `MPI_Group_union`, `_intersection`,
/// `_difference`, `_excl`, `_range_incl` and `_range_excl`. Section numbers are those of MPI-4.1:
/// 7.3.2 (group constructors), 7.4.2 (communicator constructors), 7.4.4 (communicator info),
/// 8.5.1, 8.5.3 and 8.5.4 (topology constructors), 8.5.7 (`MPI_Cart_sub`). The values are chosen
/// so that a wrong handle, a dropped write-back or a swapped argument changes a result; the
/// reverse key order and the groups of unequal size only discriminate at `-n 4`.
fn comm_constructors(comm: &SimpleCommunicator) {
    use mpi::topology::Color;

    let size = comm.size();
    let rank = comm.rank();
    assert!(size >= 2, "the scenario needs at least two ranks");
    let world = comm.group();
    let undefined = ffi::RSMPI_UNDEFINED();
    let null_comm = ffi::RSMPI_COMM_NULL();
    let evens: Vec<c_int> = (0..size).filter(|r| r % 2 == 0).collect();
    let odds: Vec<c_int> = (0..size).filter(|r| r % 2 == 1).collect();

    // MPI_Comm_split (7.4.2): colour by parity, keys in reverse order.
    let colour = rank % 2;
    let members: Vec<c_int> = if colour == 0 {
        evens.clone()
    } else {
        odds.clone()
    };
    let split = comm
        .split_by_color_with_key(Color::with_value(colour), -rank)
        .expect("MPI_Comm_split with a defined colour");
    assert_eq!(split.size() as usize, members.len(), "split size");
    let larger = members.iter().filter(|&&r| r > rank).count();
    assert_eq!(split.rank() as usize, larger, "split rank follows the key");
    let reversed: Vec<c_int> = members.iter().rev().copied().collect();
    assert_eq!(
        comm_world_ranks(&split, rank),
        reversed,
        "split members in key order"
    );
    drop(split);
    // Colour MPI_UNDEFINED on rank 0 only: it gets MPI_COMM_NULL, the others a communicator
    // without it.
    let some = if rank == 0 {
        Color::undefined()
    } else {
        Color::with_value(0)
    };
    let split = comm.split_by_color(some);
    if rank == 0 {
        assert!(split.is_none(), "MPI_UNDEFINED colour gives MPI_COMM_NULL");
    } else {
        let split = split.expect("a defined colour gives a communicator");
        assert_eq!(split.size(), size - 1, "split without rank 0");
        assert_eq!(split.rank(), rank - 1, "split without rank 0: rank");
    }

    // MPI_Comm_split_type (7.4.2): membership and key order only, not the node grouping.
    let shared = comm.split_shared(-rank);
    let ranks = comm_world_ranks(&shared, rank);
    assert!(
        ranks.windows(2).all(|w| w[0] > w[1]),
        "split_type members follow the key: {ranks:?}"
    );
    assert_eq!(
        ranks.get(shared.rank() as usize),
        Some(&rank),
        "the caller is in its split_type communicator at its rank"
    );
    drop(shared);
    // MPI_UNDEFINED as the type gives MPI_COMM_NULL on every rank. The out-slot starts non-null.
    let mut none: ffi::MPI_Comm = comm.as_raw();
    check(
        unsafe {
            ffi::MPI_Comm_split_type(
                comm.as_raw(),
                undefined,
                0,
                ffi::RSMPI_INFO_NULL(),
                &mut none,
            )
        },
        "MPI_Comm_split_type(MPI_UNDEFINED)",
    );
    assert_eq!(none, null_comm, "split_type MPI_UNDEFINED gives COMM_NULL");

    // MPI_Group_range_incl (7.3.2): evens, one triple with stride 2.
    let even_group = new_group(
        |g| unsafe {
            ffi::MPI_Group_range_incl(world.as_raw(), 1, [[0, size - 1, 2]].as_mut_ptr(), g)
        },
        "MPI_Group_range_incl",
    );
    assert_eq!(group_world_ranks(&even_group, &world), evens, "range_incl");

    // MPI_Comm_create (7.4.2): collective; the evens get a communicator, the odds none.
    let created = comm.split_by_subgroup_collective(&even_group);
    if rank % 2 == 0 {
        let created = created.expect("an even rank is in the group");
        assert_eq!(created.size() as usize, evens.len(), "create size");
        assert_eq!(created.rank(), rank / 2, "create rank");
        assert_eq!(comm_world_ranks(&created, rank), evens, "create members");
    } else {
        assert!(created.is_none(), "an odd rank gets MPI_COMM_NULL");
    }

    // MPI_Group_excl and MPI_Comm_create_group (7.3.2, 7.4.2): only the members call.
    let odd_group = new_group(
        |g| unsafe { ffi::MPI_Group_excl(world.as_raw(), evens.len() as c_int, evens.as_ptr(), g) },
        "MPI_Group_excl",
    );
    assert_eq!(group_world_ranks(&odd_group, &world), odds, "excl");
    if rank % 2 == 1 {
        let created = comm
            .split_by_subgroup(&odd_group)
            .expect("an odd rank is in the group");
        assert_eq!(created.size() as usize, odds.len(), "create_group size");
        assert_eq!(created.rank(), rank / 2, "create_group rank");
        assert_eq!(
            comm_world_ranks(&created, rank),
            odds,
            "create_group members"
        );
    }
    drop(odd_group);

    // The group set operations (7.3.2) on A = evens and B = {0, 1}.
    let pair = world.include(&[0, 1]);
    let union = new_group(
        |g| unsafe { ffi::MPI_Group_union(even_group.as_raw(), pair.as_raw(), g) },
        "MPI_Group_union",
    );
    // All of the first group, then the members of the second group that are not in it.
    let mut expected = evens.clone();
    expected.push(1);
    assert_eq!(group_world_ranks(&union, &world), expected, "union");
    let intersection = new_group(
        |g| unsafe { ffi::MPI_Group_intersection(even_group.as_raw(), pair.as_raw(), g) },
        "MPI_Group_intersection",
    );
    assert_eq!(
        group_world_ranks(&intersection, &world),
        [0],
        "intersection"
    );
    // At -n 2 the difference is empty (it may be MPI_GROUP_EMPTY).
    let difference = new_group(
        |g| unsafe { ffi::MPI_Group_difference(even_group.as_raw(), pair.as_raw(), g) },
        "MPI_Group_difference",
    );
    assert_eq!(
        group_world_ranks(&difference, &world),
        evens[1..],
        "difference"
    );
    // range_excl: the odds are removed by one triple; with more than two ranks a second triple
    // removes rank 0 as well.
    let mut removed: Vec<[c_int; 3]> = vec![[1, size - 1, 2]];
    let mut kept = evens.clone();
    if size > 2 {
        removed.push([0, 0, 1]);
        kept.remove(0);
    }
    let range_excl = new_group(
        |g| unsafe {
            ffi::MPI_Group_range_excl(
                world.as_raw(),
                removed.len() as c_int,
                removed.as_mut_ptr(),
                g,
            )
        },
        "MPI_Group_range_excl",
    );
    assert_eq!(group_world_ranks(&range_excl, &world), kept, "range_excl");
    let evens_only = new_group(
        |g| unsafe {
            ffi::MPI_Group_range_excl(world.as_raw(), 1, [[1, size - 1, 2]].as_mut_ptr(), g)
        },
        "MPI_Group_range_excl (one triple)",
    );
    let compare = |a: &RawGroup, b: &dyn Group| {
        let mut relation: c_int = -1;
        check(
            unsafe { ffi::MPI_Group_compare(a.as_raw(), b.as_raw(), &mut relation) },
            "MPI_Group_compare",
        );
        relation
    };
    assert_eq!(
        compare(&evens_only, &even_group),
        ffi::RSMPI_IDENT(),
        "range_excl of the odds is the evens"
    );
    assert_eq!(
        compare(&evens_only, &pair),
        ffi::RSMPI_UNEQUAL(),
        "the evens are not {{0, 1}}"
    );
    // range_incl with two triples, in the order given: the odds, then the evens, so a wrong
    // triple order or a misread stride changes the ranks. A negative stride walks down.
    let mut triples: Vec<[c_int; 3]> = vec![[1, size - 1, 2], [0, size - 1, 2]];
    let both = new_group(
        |g| unsafe {
            ffi::MPI_Group_range_incl(
                world.as_raw(),
                triples.len() as c_int,
                triples.as_mut_ptr(),
                g,
            )
        },
        "MPI_Group_range_incl (two triples)",
    );
    let mut expected = expand_ranges(&triples);
    assert_eq!(
        expected.len() as c_int,
        size,
        "the triples cover every rank"
    );
    assert_eq!(group_world_ranks(&both, &world), expected, "two triples");
    let mut down: Vec<[c_int; 3]> = vec![[size - 1, 0, -2]];
    let descending = new_group(
        |g| unsafe { ffi::MPI_Group_range_incl(world.as_raw(), 1, down.as_mut_ptr(), g) },
        "MPI_Group_range_incl (negative stride)",
    );
    expected = expand_ranges(&down);
    assert_eq!(
        group_world_ranks(&descending, &world),
        expected,
        "negative stride"
    );
    assert!(
        !expected.is_empty() && expected[0] == size - 1,
        "the descending range starts at the last rank"
    );
    drop((
        union,
        intersection,
        difference,
        range_excl,
        evens_only,
        both,
        descending,
    ));
    drop((pair, even_group));

    // MPI_Comm_dup_with_info and MPI_Comm_get_info (7.4.2, 7.4.4).
    let mut info: ffi::MPI_Info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Info_create(&mut info) },
        "MPI_Info_create",
    );
    check(
        unsafe { ffi::MPI_Info_set(info, c"rsmpi_rt_probe".as_ptr(), c"1".as_ptr()) },
        "MPI_Info_set",
    );
    let mut dup: ffi::MPI_Comm = comm.as_raw();
    check(
        unsafe { ffi::MPI_Comm_dup_with_info(comm.as_raw(), info, &mut dup) },
        "MPI_Comm_dup_with_info",
    );
    assert!(
        dup != null_comm && dup != comm.as_raw(),
        "the duplicate is a new communicator"
    );
    let mut relation: c_int = -1;
    check(
        unsafe { ffi::MPI_Comm_compare(comm.as_raw(), dup, &mut relation) },
        "MPI_Comm_compare",
    );
    assert_eq!(relation, ffi::RSMPI_CONGRUENT(), "a duplicate is congruent");
    let world_name = comm.get_name();
    check(
        unsafe { ffi::MPI_Comm_set_name(dup, c"cg-dup".as_ptr()) },
        "MPI_Comm_set_name",
    );
    assert_eq!(comm.get_name(), world_name, "naming the duplicate");
    let mut buffer = [0 as c_char; ffi::RSMPI_MAX_OBJECT_NAME];
    let mut length: c_int = -1;
    check(
        unsafe { ffi::MPI_Comm_get_name(dup, buffer.as_mut_ptr(), &mut length) },
        "MPI_Comm_get_name",
    );
    assert_eq!(
        unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_bytes(),
        b"cg-dup",
        "the duplicate has the new name"
    );
    // An implementation may drop hints it does not know (7.4.4), so only the handle is checked.
    let mut used: ffi::MPI_Info = ffi::RSMPI_INFO_NULL();
    check(
        unsafe { ffi::MPI_Comm_get_info(dup, &mut used) },
        "MPI_Comm_get_info",
    );
    assert_ne!(used, ffi::RSMPI_INFO_NULL(), "Comm_get_info wrote a handle");
    let mut nkeys: Count = -1;
    check(
        unsafe { ffi::MPI_Info_get_nkeys(used, &mut nkeys) },
        "MPI_Info_get_nkeys on the communicator's info",
    );
    assert!(nkeys >= 0, "a key count");
    for handle in [&mut used, &mut info] {
        check(unsafe { ffi::MPI_Info_free(handle) }, "MPI_Info_free");
    }
    check(unsafe { ffi::MPI_Comm_free(&mut dup) }, "MPI_Comm_free");
    assert_eq!(dup, null_comm, "Comm_free writes COMM_NULL");

    // MPI_Cart_create (8.5.1) on a periodic by non-periodic grid; reorder = false keeps ranks.
    let mut dims = [0 as Count; 2];
    check(
        unsafe { ffi::MPI_Dims_create(size, 2, dims.as_mut_ptr()) },
        "MPI_Dims_create",
    );
    let cart = comm
        .create_cartesian_communicator(&dims, &[true, false], false)
        .expect("every rank is in the grid");
    let mut topology: c_int = -1;
    check(
        unsafe { ffi::MPI_Topo_test(cart.as_raw(), &mut topology) },
        "MPI_Topo_test",
    );
    assert_eq!(topology, ffi::RSMPI_CART(), "a Cartesian communicator");
    assert_eq!(cart.num_dimensions(), 2, "Cartdim_get");
    assert_eq!(cart.rank(), rank, "reorder = false keeps the rank");
    let layout = cart.get_layout();
    assert_eq!(layout.dims, dims, "Cart_get dims");
    assert_eq!(layout.periods, [true, false], "Cart_get periods");
    let (d0, d1) = (i64::from(dims[0]), i64::from(dims[1]));
    assert_eq!(d0 * d1, i64::from(size), "the grid holds every rank");
    let coords = [
        (i64::from(rank) / d1) as Count,
        (i64::from(rank) % d1) as Count,
    ];
    assert_eq!(layout.coords, coords, "Cart_get coords (row-major)");
    assert_eq!(cart.coordinates_to_rank(&coords), rank, "Cart_rank");
    // Shift along the periodic dimension 0 wraps around; along dimension 1 it ends at the edge.
    let at = |c0: i64, c1: i64| (c0 * d1 + c1) as c_int;
    let (c0, c1) = (i64::from(coords[0]), i64::from(coords[1]));
    assert_eq!(
        cart.shift(0, 1),
        (
            Some(at((c0 + d0 - 1) % d0, c1)),
            Some(at((c0 + 1) % d0, c1))
        ),
        "Cart_shift in the periodic dimension"
    );
    // Raw on purpose: this scenario exercises the `MPI_Cart_shift` thunk itself; at the edge of
    // the non-periodic dimension it gives MPI_PROC_NULL (the safe `shift` maps that to `None`).
    let (mut source, mut destination): (c_int, c_int) = (-2, -2);
    check(
        unsafe { ffi::MPI_Cart_shift(cart.as_raw(), 1, 1, &mut source, &mut destination) },
        "MPI_Cart_shift",
    );
    let proc_null = ffi::RSMPI_PROC_NULL();
    assert_eq!(
        (source, destination),
        (
            if c1 > 0 { at(c0, c1 - 1) } else { proc_null },
            if c1 + 1 < d1 {
                at(c0, c1 + 1)
            } else {
                proc_null
            }
        ),
        "Cart_shift in the non-periodic dimension ends at MPI_PROC_NULL"
    );

    // MPI_Cart_sub (8.5.7): keep dimension 0; the size is dims[0] and the rank coords[0].
    let column = cart.subgroup(&[true, false]);
    assert_eq!(i64::from(column.size()), d0, "Cart_sub size");
    assert_eq!(i64::from(column.rank()), c0, "Cart_sub rank");
    let expected: Vec<c_int> = (0..d0).map(|r0| at(r0, c1)).collect();
    assert_eq!(
        comm_world_ranks(&column, rank),
        expected,
        "Cart_sub members share the kept-out coordinate"
    );
    drop(column);
    drop(cart);

    // MPI_Graph_create (8.5.3): a directed ring, each node with one edge to its successor.
    let index: Vec<c_int> = (1..=size).collect();
    let edges: Vec<c_int> = (0..size).map(|i| (i + 1) % size).collect();
    let next = (rank + 1) % size;
    let prev = (rank + size - 1) % size;
    let mut graph: ffi::MPI_Comm = null_comm;
    check(
        unsafe {
            ffi::MPI_Graph_create(
                comm.as_raw(),
                size,
                index.as_ptr(),
                edges.as_ptr(),
                0,
                &mut graph,
            )
        },
        "MPI_Graph_create",
    );
    assert_ne!(graph, null_comm, "Graph_create wrote a communicator");
    let mut topology: c_int = -1;
    check(
        unsafe { ffi::MPI_Topo_test(graph, &mut topology) },
        "MPI_Topo_test",
    );
    assert_eq!(topology, ffi::RSMPI_GRAPH(), "a graph communicator");
    let (mut nnodes, mut nedges): (Count, Count) = (-1, -1);
    check(
        unsafe { ffi::MPI_Graphdims_get(graph, &mut nnodes, &mut nedges) },
        "MPI_Graphdims_get",
    );
    assert_eq!((nnodes, nedges), (size, size), "Graphdims_get");
    let mut graph_rank: c_int = -1;
    check(
        unsafe { ffi::MPI_Comm_rank(graph, &mut graph_rank) },
        "MPI_Comm_rank",
    );
    assert_eq!(graph_rank, rank, "reorder = 0 keeps the rank");
    let mut count: Count = -1;
    check(
        unsafe { ffi::MPI_Graph_neighbors_count(graph, rank, &mut count) },
        "MPI_Graph_neighbors_count",
    );
    assert_eq!(count, 1, "one neighbour per node");
    let mut neighbours = [-1 as c_int];
    check(
        unsafe { ffi::MPI_Graph_neighbors(graph, rank, 1, neighbours.as_mut_ptr()) },
        "MPI_Graph_neighbors",
    );
    assert_eq!(neighbours, [next], "the graph neighbour is the successor");
    check(unsafe { ffi::MPI_Comm_free(&mut graph) }, "MPI_Comm_free");
    assert_eq!(graph, null_comm, "Comm_free writes COMM_NULL");

    // MPI_Dist_graph_create (8.5.4): each rank gives its own edge to its successor.
    let mut distributed: ffi::MPI_Comm = null_comm;
    let (sources, degrees, destinations) = ([rank], [1 as c_int], [next]);
    check(
        unsafe {
            ffi::MPI_Dist_graph_create(
                comm.as_raw(),
                1,
                sources.as_ptr(),
                degrees.as_ptr(),
                destinations.as_ptr(),
                ffi::RSMPI_UNWEIGHTED(),
                ffi::RSMPI_INFO_NULL(),
                0,
                &mut distributed,
            )
        },
        "MPI_Dist_graph_create",
    );
    assert_ne!(distributed, null_comm, "Dist_graph_create wrote a handle");
    let mut topology: c_int = -1;
    check(
        unsafe { ffi::MPI_Topo_test(distributed, &mut topology) },
        "MPI_Topo_test",
    );
    assert_eq!(topology, ffi::RSMPI_DIST_GRAPH(), "a distributed graph");
    let (mut indegree, mut outdegree, mut weighted): (Count, Count, Count) = (-1, -1, -1);
    check(
        unsafe {
            ffi::MPI_Dist_graph_neighbors_count(
                distributed,
                &mut indegree,
                &mut outdegree,
                &mut weighted,
            )
        },
        "MPI_Dist_graph_neighbors_count",
    );
    assert_eq!(
        (indegree, outdegree, weighted),
        (1, 1, 0),
        "one in-edge, one out-edge, unweighted"
    );
    let (mut got_source, mut got_destination) = ([-1 as c_int], [-1 as c_int]);
    check(
        unsafe {
            ffi::MPI_Dist_graph_neighbors(
                distributed,
                1,
                got_source.as_mut_ptr(),
                ffi::RSMPI_UNWEIGHTED(),
                1,
                got_destination.as_mut_ptr(),
                ffi::RSMPI_UNWEIGHTED(),
            )
        },
        "MPI_Dist_graph_neighbors",
    );
    assert_eq!(got_source, [prev], "the in-neighbour is the predecessor");
    assert_eq!(
        got_destination,
        [next],
        "the out-neighbour is the successor"
    );
    check(
        unsafe { ffi::MPI_Comm_free(&mut distributed) },
        "MPI_Comm_free",
    );
    assert_eq!(distributed, null_comm, "Comm_free writes COMM_NULL");
}

/// Inter-communicators made from two intra-communicators, without spawning: `MPI_Intercomm_create`,
/// `MPI_Comm_remote_group`, `MPI_Intercomm_merge` and `MPI_Comm_disconnect`, with the
/// inter-communicator `MPI_Bcast` that takes `RSMPI_ROOT()` and `RSMPI_PROC_NULL()` as its `root`.
/// Section numbers are those of MPI-4.1: 7.6.1 (accessors), 7.6.2 (`MPI_Intercomm_create` and
/// `_merge`), 6.2.3 and 6.4 (the `root` values of an inter-communicator broadcast) and 11.10.4
/// (`MPI_Comm_disconnect`, which the standard bars only for `MPI_COMM_WORLD` and
/// `MPI_COMM_SELF`). The world is split by rank parity, so `-n 2` gives one rank per side and
/// `-n 4` two. Raw `ffi` for the first inter-communicator; the second one goes through the safe
/// `InterCommunicator` (`remote_size`, `remote_group`, `merge` and its drop, which calls
/// `MPI_Comm_disconnect`). A wrong `RSMPI_ROOT()` can leave the broadcast without a matching
/// partner, so the watchdog is what ends that failure.
fn intercomm(comm: &SimpleCommunicator) {
    use mpi::topology::{Color, InterCommunicator, MergeOrder};

    // The tag of the leaders' message through the peer communicator (`MPI_COMM_WORLD`): no other
    // step of any scenario sends with it, and it is below the guaranteed `MPI_TAG_UB` (32767).
    const LEADER_TAG: c_int = 7_006;
    let size = comm.size();
    let rank = comm.rank();
    assert!(size >= 2, "the scenario needs at least two ranks");
    let world = comm.group();
    let null_comm = ffi::RSMPI_COMM_NULL();
    let int = ffi::RSMPI_INT32_T();
    let evens: Vec<c_int> = (0..size).filter(|r| r % 2 == 0).collect();
    let odds: Vec<c_int> = (0..size).filter(|r| r % 2 == 1).collect();
    let parity = rank % 2;
    let (mine, other) = if parity == 0 {
        (&evens, &odds)
    } else {
        (&odds, &evens)
    };

    // MPI_Comm_split (7.4.2) by parity, then MPI_Intercomm_create (7.6.2): local leader 0, the
    // other side's lowest world rank as remote leader, `MPI_COMM_WORLD` as the peer communicator.
    let local = comm
        .split_by_color(Color::with_value(parity))
        .expect("MPI_Comm_split with a defined colour");
    assert_eq!(comm_world_ranks(&local, rank), *mine, "split by parity");
    let make_inter = |tag: c_int| -> ffi::MPI_Comm {
        let mut inter = null_comm;
        check(
            unsafe {
                ffi::MPI_Intercomm_create(
                    local.as_raw(),
                    0,
                    comm.as_raw(),
                    other[0],
                    tag,
                    &mut inter,
                )
            },
            "MPI_Intercomm_create",
        );
        assert_ne!(
            inter, null_comm,
            "MPI_Intercomm_create wrote a communicator"
        );
        inter
    };
    let mut inter = make_inter(LEADER_TAG);

    // Accessors (7.6.1): the flag, both sizes, and the remote group as ranks of the world.
    let mut flag = c_int::MIN;
    check(
        unsafe { ffi::MPI_Comm_test_inter(inter, &mut flag) },
        "MPI_Comm_test_inter",
    );
    assert_ne!(flag, 0, "the new communicator is an inter-communicator");
    check(
        unsafe { ffi::MPI_Comm_test_inter(local.as_raw(), &mut flag) },
        "MPI_Comm_test_inter of the local part",
    );
    assert_eq!(flag, 0, "the split part is an intra-communicator");
    let mut count = c_int::MIN;
    check(
        unsafe { ffi::MPI_Comm_remote_size(inter, &mut count) },
        "MPI_Comm_remote_size",
    );
    assert_eq!(count as usize, other.len(), "remote size");
    check(
        unsafe { ffi::MPI_Comm_size(inter, &mut count) },
        "MPI_Comm_size of the inter-communicator",
    );
    assert_eq!(
        count as usize,
        mine.len(),
        "the local size of an inter-communicator"
    );
    let remote = new_group(
        |g| unsafe { ffi::MPI_Comm_remote_group(inter, g) },
        "MPI_Comm_remote_group",
    );
    assert_eq!(
        group_world_ranks(&remote, &world),
        *other,
        "the remote group is the other parity, in order"
    );
    drop(remote);

    // MPI_Bcast over the inter-communicator (6.2.3, 6.4), from each side in turn. The root passes
    // `MPI_ROOT`, the other processes of its group `MPI_PROC_NULL` and leave their buffer alone,
    // the processes of the other group the root's rank in the remote group.
    for root_parity in [0, 1] {
        let root_world = root_parity as c_int; // the lowest world rank of that parity
        let sent: [i32; 3] = [1000 + root_world, 2000 + root_world, 3000 + root_world];
        let untouched: [i32; 3] = [-7000 - rank, -8000 - rank, -9000 - rank];
        let mut buffer;
        let root_arg;
        if parity == root_parity {
            if local.rank() == 0 {
                buffer = sent;
                root_arg = ffi::RSMPI_ROOT();
            } else {
                buffer = untouched;
                root_arg = ffi::RSMPI_PROC_NULL();
            }
        } else {
            buffer = [-1; 3];
            root_arg = 0; // the root is rank 0 of the remote group
        }
        check(
            unsafe { ffi::MPI_Bcast(buffer.as_mut_ptr().cast(), 3, int, root_arg, inter) },
            "MPI_Bcast over an inter-communicator",
        );
        if parity != root_parity {
            assert_eq!(buffer, sent, "the other group receives the root's values");
        } else if local.rank() == 0 {
            assert_eq!(buffer, sent, "the root's buffer is not changed");
        } else {
            assert_eq!(
                buffer, untouched,
                "MPI_PROC_NULL processes neither send nor receive"
            );
        }
    }

    // MPI_Intercomm_merge (7.6.2): the even side is the low group, so it comes first.
    let mut merged = null_comm;
    check(
        unsafe { ffi::MPI_Intercomm_merge(inter, parity as c_int, &mut merged) },
        "MPI_Intercomm_merge",
    );
    assert_ne!(
        merged, null_comm,
        "MPI_Intercomm_merge wrote a communicator"
    );
    let merged = unsafe { SimpleCommunicator::from_raw(merged) };
    assert_eq!(
        merged.size(),
        size,
        "the merged communicator has every rank"
    );
    let expected: Vec<c_int> = evens.iter().chain(odds.iter()).copied().collect();
    assert_eq!(
        comm_world_ranks(&merged, rank),
        expected,
        "merged order: the low (even) group first, each side in its order"
    );
    drop(merged);

    // MPI_Comm_disconnect (11.10.4) of the first inter-communicator: the handle becomes null.
    check(
        unsafe { ffi::MPI_Comm_disconnect(&mut inter) },
        "MPI_Comm_disconnect",
    );
    assert_eq!(inter, null_comm, "Comm_disconnect writes COMM_NULL");

    // The safe layer on a second inter-communicator (its leaders' message has its own tag).
    let safe = unsafe { InterCommunicator::try_from_raw(make_inter(LEADER_TAG + 1)) }
        .expect("MPI_Intercomm_create gives a communicator");
    assert_eq!(safe.remote_size() as usize, other.len(), "safe remote_size");
    assert_eq!(
        group_world_ranks(&safe.remote_group(), &world),
        *other,
        "safe remote_group"
    );
    let order = if parity == 0 {
        MergeOrder::Low
    } else {
        MergeOrder::High
    };
    let merged = safe.merge(order);
    assert_eq!(
        comm_world_ranks(&merged, rank),
        expected,
        "safe merge order"
    );
    drop(merged);
    // The drop of an `InterCommunicator` calls `MPI_Comm_disconnect` and asserts the handle is null.
    drop(safe);
    drop(local);
}

/// Every predefined error class the backend carries, except `MPI_ERR_LASTCODE`.
fn error_classes() -> Vec<(&'static str, Count)> {
    vec![
        ("ERR_ACCESS", ffi::RSMPI_ERR_ACCESS()),
        ("ERR_AMODE", ffi::RSMPI_ERR_AMODE()),
        ("ERR_ARG", ffi::RSMPI_ERR_ARG()),
        ("ERR_ASSERT", ffi::RSMPI_ERR_ASSERT()),
        ("ERR_BAD_FILE", ffi::RSMPI_ERR_BAD_FILE()),
        ("ERR_BASE", ffi::RSMPI_ERR_BASE()),
        ("ERR_BUFFER", ffi::RSMPI_ERR_BUFFER()),
        ("ERR_COMM", ffi::RSMPI_ERR_COMM()),
        ("ERR_CONVERSION", ffi::RSMPI_ERR_CONVERSION()),
        ("ERR_COUNT", ffi::RSMPI_ERR_COUNT()),
        ("ERR_DIMS", ffi::RSMPI_ERR_DIMS()),
        ("ERR_DISP", ffi::RSMPI_ERR_DISP()),
        ("ERR_DUP_DATAREP", ffi::RSMPI_ERR_DUP_DATAREP()),
        ("ERR_FILE", ffi::RSMPI_ERR_FILE()),
        ("ERR_FILE_EXISTS", ffi::RSMPI_ERR_FILE_EXISTS()),
        ("ERR_FILE_IN_USE", ffi::RSMPI_ERR_FILE_IN_USE()),
        ("ERR_GROUP", ffi::RSMPI_ERR_GROUP()),
        ("ERR_INFO", ffi::RSMPI_ERR_INFO()),
        ("ERR_INFO_KEY", ffi::RSMPI_ERR_INFO_KEY()),
        ("ERR_INFO_NOKEY", ffi::RSMPI_ERR_INFO_NOKEY()),
        ("ERR_INFO_VALUE", ffi::RSMPI_ERR_INFO_VALUE()),
        ("ERR_INTERN", ffi::RSMPI_ERR_INTERN()),
        ("ERR_IN_STATUS", ffi::RSMPI_ERR_IN_STATUS()),
        ("ERR_IO", ffi::RSMPI_ERR_IO()),
        ("ERR_KEYVAL", ffi::RSMPI_ERR_KEYVAL()),
        ("ERR_LOCKTYPE", ffi::RSMPI_ERR_LOCKTYPE()),
        ("ERR_NAME", ffi::RSMPI_ERR_NAME()),
        ("ERR_NOT_SAME", ffi::RSMPI_ERR_NOT_SAME()),
        ("ERR_NO_MEM", ffi::RSMPI_ERR_NO_MEM()),
        ("ERR_NO_SPACE", ffi::RSMPI_ERR_NO_SPACE()),
        ("ERR_NO_SUCH_FILE", ffi::RSMPI_ERR_NO_SUCH_FILE()),
        ("ERR_OP", ffi::RSMPI_ERR_OP()),
        ("ERR_OTHER", ffi::RSMPI_ERR_OTHER()),
        ("ERR_PENDING", ffi::RSMPI_ERR_PENDING()),
        ("ERR_PORT", ffi::RSMPI_ERR_PORT()),
        ("ERR_QUOTA", ffi::RSMPI_ERR_QUOTA()),
        ("ERR_RANK", ffi::RSMPI_ERR_RANK()),
        ("ERR_READ_ONLY", ffi::RSMPI_ERR_READ_ONLY()),
        ("ERR_REQUEST", ffi::RSMPI_ERR_REQUEST()),
        ("ERR_RMA_ATTACH", ffi::RSMPI_ERR_RMA_ATTACH()),
        ("ERR_RMA_CONFLICT", ffi::RSMPI_ERR_RMA_CONFLICT()),
        ("ERR_RMA_FLAVOR", ffi::RSMPI_ERR_RMA_FLAVOR()),
        ("ERR_RMA_RANGE", ffi::RSMPI_ERR_RMA_RANGE()),
        ("ERR_RMA_SHARED", ffi::RSMPI_ERR_RMA_SHARED()),
        ("ERR_RMA_SYNC", ffi::RSMPI_ERR_RMA_SYNC()),
        ("ERR_ROOT", ffi::RSMPI_ERR_ROOT()),
        ("ERR_SERVICE", ffi::RSMPI_ERR_SERVICE()),
        ("ERR_SIZE", ffi::RSMPI_ERR_SIZE()),
        ("ERR_SPAWN", ffi::RSMPI_ERR_SPAWN()),
        ("ERR_TAG", ffi::RSMPI_ERR_TAG()),
        ("ERR_TOPOLOGY", ffi::RSMPI_ERR_TOPOLOGY()),
        ("ERR_TRUNCATE", ffi::RSMPI_ERR_TRUNCATE()),
        ("ERR_TYPE", ffi::RSMPI_ERR_TYPE()),
        ("ERR_UNKNOWN", ffi::RSMPI_ERR_UNKNOWN()),
        (
            "ERR_UNSUPPORTED_DATAREP",
            ffi::RSMPI_ERR_UNSUPPORTED_DATAREP(),
        ),
        (
            "ERR_UNSUPPORTED_OPERATION",
            ffi::RSMPI_ERR_UNSUPPORTED_OPERATION(),
        ),
        ("ERR_WIN", ffi::RSMPI_ERR_WIN()),
    ]
}

/// The integer value of a predefined attribute of `MPI_COMM_WORLD`, or `None` when the library
/// does not set it (`flag == 0`).
fn world_int_attribute(key: Count) -> Option<Count> {
    let mut value: *mut std::os::raw::c_void = ptr::null_mut();
    let mut flag: Count = -1;
    check(
        unsafe {
            ffi::MPI_Comm_get_attr(
                ffi::RSMPI_COMM_WORLD(),
                key,
                &mut value as *mut _ as *mut std::os::raw::c_void,
                &mut flag,
            )
        },
        "MPI_Comm_get_attr",
    );
    if flag == 0 {
        return None;
    }
    assert!(!value.is_null(), "attribute {key} is set but null");
    Some(unsafe { *(value as *const Count) })
}

/// Each carried error class is its own class, has an error string, and lies between
/// `MPI_SUCCESS`, `MPI_ERR_LASTCODE` and the `MPI_LASTUSEDCODE` attribute.
fn error_class_values(_comm: &SimpleCommunicator) {
    let classes = error_classes();
    let last_code = ffi::RSMPI_ERR_LASTCODE();
    let last_used = world_int_attribute(ffi::RSMPI_LASTUSEDCODE())
        .expect("MPI_LASTUSEDCODE is always set on MPI_COMM_WORLD");
    for (name, c) in &classes {
        assert!(
            *c > ffi::RSMPI_SUCCESS(),
            "{name} = {c} is not above MPI_SUCCESS"
        );
        assert!(
            *c <= last_code,
            "{name} = {c} exceeds MPI_ERR_LASTCODE {last_code}"
        );
        let mut class: Count = -1;
        check(
            unsafe { ffi::MPI_Error_class(*c, &mut class) },
            "MPI_Error_class",
        );
        assert_eq!(class, *c, "MPI_Error_class({name})");
        // 1024 is above MPI_MAX_ERROR_STRING of every family (at most 512).
        let mut buffer = [0 as std::os::raw::c_char; 1024];
        let mut len: Count = -1;
        check(
            unsafe { ffi::MPI_Error_string(*c, buffer.as_mut_ptr(), &mut len) },
            "MPI_Error_string",
        );
        assert!(
            len > 0 && (len as usize) < buffer.len(),
            "error string of {name}: length {len}"
        );
    }
    let mut values: Vec<Count> = classes.iter().map(|(_, c)| *c).collect();
    values.sort_unstable();
    values.dedup();
    assert_eq!(values.len(), classes.len(), "error classes are distinct");
    assert!(
        last_code >= *values.last().expect("classes are not empty"),
        "MPI_ERR_LASTCODE bounds the classes"
    );
    // MPI-4 §4.12.5: MPI_LASTUSEDCODE is the last error code in use, so it covers every
    // predefined class. It is not compared with MPI_ERR_LASTCODE: that constant is only an upper
    // bound on codes (0x3fffffff on MPICH), not a promise about the runtime's last-used code.
    assert!(
        last_used >= *values.last().expect("classes are not empty"),
        "MPI_LASTUSEDCODE {last_used} is below the largest predefined class"
    );
    if comm_rank_zero() {
        println!(
            "error classes: {} checked, MPI_ERR_LASTCODE {last_code}, MPI_LASTUSEDCODE {last_used}",
            classes.len()
        );
    }
}

fn comm_rank_zero() -> bool {
    let mut rank: Count = -1;
    unsafe { ffi::MPI_Comm_rank(ffi::RSMPI_COMM_WORLD(), &mut rank) };
    rank == 0
}

/// Real errors, reported through `MPI_ERRORS_RETURN` on a communicator of its own (freed on
/// return, as in `errors_return`): the class of the returned code is the accessor's value. Every
/// failing call is rejected by argument checking before it communicates, on every rank alike. A
/// library that does not reject a call is reported in the output and not failed.
fn errors_raised(comm: &SimpleCommunicator) {
    let dup = comm.duplicate();
    let raw = dup.as_raw();
    check(
        unsafe { ffi::MPI_Comm_set_errhandler(raw, ffi::RSMPI_ERRORS_RETURN()) },
        "MPI_Comm_set_errhandler",
    );
    let size = dup.size();
    let data = [1i32; 2];
    let int_type = i32::equivalent_datatype().as_raw();
    let any_data = data.as_ptr() as *const std::os::raw::c_void;
    let mut buffer = [0i32; 2];
    let any_buffer = buffer.as_mut_ptr() as *mut std::os::raw::c_void;

    type Call<'a> = Box<dyn Fn() -> Count + 'a>;
    let cases: Vec<(&str, Count, Call)> = vec![
        (
            "MPI_Send to rank `size`",
            ffi::RSMPI_ERR_RANK(),
            Box::new(|| unsafe { ffi::MPI_Send(any_data, 1, int_type, size, 0, raw) }),
        ),
        (
            "MPI_Iprobe with tag -5",
            ffi::RSMPI_ERR_TAG(),
            Box::new(|| unsafe {
                let (mut flag, mut status): (Count, std::mem::MaybeUninit<ffi::MPI_Status>) =
                    (0, std::mem::MaybeUninit::zeroed());
                ffi::MPI_Iprobe(
                    ffi::RSMPI_ANY_SOURCE(),
                    -5,
                    raw,
                    &mut flag,
                    status.as_mut_ptr(),
                )
            }),
        ),
        (
            "MPI_Send with count -1",
            ffi::RSMPI_ERR_COUNT(),
            Box::new(|| unsafe { ffi::MPI_Send(any_data, -1, int_type, 0, 0, raw) }),
        ),
        (
            "MPI_Send with MPI_DATATYPE_NULL",
            ffi::RSMPI_ERR_TYPE(),
            Box::new(|| unsafe {
                ffi::MPI_Send(any_data, 1, ffi::RSMPI_DATATYPE_NULL(), 0, 0, raw)
            }),
        ),
        (
            "MPI_Bcast with root `size`",
            ffi::RSMPI_ERR_ROOT(),
            Box::new(|| unsafe { ffi::MPI_Bcast(any_buffer, 1, int_type, size, raw) }),
        ),
        (
            "MPI_Send of a null buffer",
            ffi::RSMPI_ERR_BUFFER(),
            Box::new(|| unsafe { ffi::MPI_Send(ptr::null(), 1, int_type, 0, 0, raw) }),
        ),
    ];
    // A rejected call must return the accessor's class. A call the library does not reject
    // (no parameter checking) is reported and skipped, not failed.
    for (what, expected, call) in &cases {
        let rc = call();
        if rc == ffi::RSMPI_SUCCESS() {
            println!(
                "rank {}: errors_raised: {what}: NOT EXERCISED: not rejected by this library",
                dup.rank()
            );
            continue;
        }
        let mut class: Count = -1;
        check(
            unsafe { ffi::MPI_Error_class(rc, &mut class) },
            "MPI_Error_class",
        );
        assert_eq!(class, *expected, "{what}: class of rc {rc}");
    }

    // The communicator still works after the failed calls.
    let mut sum = 0i32;
    dup.all_reduce_into(&1, &mut sum, SystemOperation::sum());
    assert_eq!(sum, size, "all_reduce after the failed calls");
}

/// The predefined attribute keys of `MPI_COMM_WORLD` return what the standard allows.
fn attribute_keys(comm: &SimpleCommunicator) {
    let size = comm.size();
    let any_source = ffi::RSMPI_ANY_SOURCE();
    let proc_null = ffi::RSMPI_PROC_NULL();
    let rank_like = |v: Count| (0..size).contains(&v) || v == any_source || v == proc_null;

    // Standard allows leaving it unset; both CI libraries set it, so it is required here.
    let wtime = world_int_attribute(ffi::RSMPI_WTIME_IS_GLOBAL())
        .expect("MPI_WTIME_IS_GLOBAL is set by every library on the CI lanes");
    assert!(wtime == 0 || wtime == 1, "MPI_WTIME_IS_GLOBAL = {wtime}");
    let io = world_int_attribute(ffi::RSMPI_IO()).expect("MPI_IO is always set");
    assert!(rank_like(io), "MPI_IO = {io}");
    let host = world_int_attribute(ffi::RSMPI_HOST()).expect("MPI_HOST is always set");
    assert!(
        (0..size).contains(&host) || host == proc_null,
        "MPI_HOST = {host}"
    );
    let last_used =
        world_int_attribute(ffi::RSMPI_LASTUSEDCODE()).expect("MPI_LASTUSEDCODE is always set");
    // MPI-4 §4.12.5: the last used code is a valid error code: it covers the predefined classes
    // (here at least MPI_ERR_UNKNOWN) and is at most MPI_ERR_LASTCODE. It is not required to
    // reach MPI_ERR_LASTCODE (MPICH's is 0x3fffffff).
    assert!(
        last_used >= ffi::RSMPI_ERR_UNKNOWN() && last_used <= ffi::RSMPI_ERR_LASTCODE(),
        "MPI_LASTUSEDCODE = {last_used}"
    );
    if comm.rank() == 0 {
        println!("attributes: IO {io}, HOST {host}, LASTUSEDCODE {last_used}");
    }
}

/// `MPI_Type_match_size` returns a datatype of the requested size for each type class.
fn type_match_size(comm: &SimpleCommunicator) {
    failed_match_leaves_the_output_alone(comm);
    // (class name, class, size)
    let cases = [
        ("INTEGER", ffi::RSMPI_TYPECLASS_INTEGER(), 4),
        ("INTEGER", ffi::RSMPI_TYPECLASS_INTEGER(), 8),
        ("REAL", ffi::RSMPI_TYPECLASS_REAL(), 4),
        ("REAL", ffi::RSMPI_TYPECLASS_REAL(), 8),
        ("COMPLEX", ffi::RSMPI_TYPECLASS_COMPLEX(), 8),
        ("COMPLEX", ffi::RSMPI_TYPECLASS_COMPLEX(), 16),
    ];
    for (name, class, size) in cases {
        let mut datatype = ffi::RSMPI_DATATYPE_NULL();
        let rc = unsafe { ffi::MPI_Type_match_size(class, size, &mut datatype) };
        check(rc, &format!("MPI_Type_match_size({name}, {size})"));
        assert_ne!(
            datatype,
            ffi::RSMPI_DATATYPE_NULL(),
            "{name} {size}: null datatype"
        );
        let mut bytes: Count = -1;
        check(
            unsafe { ffi::MPI_Type_size(datatype, &mut bytes) },
            "MPI_Type_size",
        );
        assert_eq!(bytes, size, "{name} {size}: size of the matched type");
        // The libraries return Fortran datatypes. For the 8- and 16-byte cases MPICH and Open MPI
        // agree on the exact one; for the 4-byte INTEGER and REAL and the 8-byte COMPLEX MPICH
        // returns the sized type (`MPI_INTEGER4`, ...) and Open MPI the default one (`MPI_INTEGER`,
        // ...), which has the same size.
        let allowed: &[(&str, ffi::MPI_Datatype)] = match (name, size) {
            ("INTEGER", 4) => &[
                ("INTEGER4", ffi::RSMPI_INTEGER4()),
                ("INTEGER", ffi::RSMPI_INTEGER()),
            ],
            ("INTEGER", 8) => &[("INTEGER8", ffi::RSMPI_INTEGER8())],
            ("REAL", 4) => &[("REAL4", ffi::RSMPI_REAL4()), ("REAL", ffi::RSMPI_REAL())],
            ("REAL", 8) => &[("REAL8", ffi::RSMPI_REAL8())],
            ("COMPLEX", 8) => &[
                ("COMPLEX8", ffi::RSMPI_COMPLEX8()),
                ("COMPLEX", ffi::RSMPI_COMPLEX()),
            ],
            ("COMPLEX", 16) => &[("COMPLEX16", ffi::RSMPI_COMPLEX16())],
            _ => unreachable!("every case is listed"),
        };
        let matched = allowed.iter().find(|(_, h)| *h == datatype);
        assert!(
            matched.is_some(),
            "{name} {size}: handle {datatype:#x} is none of {:?}",
            allowed.iter().map(|(n, _)| *n).collect::<Vec<_>>()
        );
        if comm.rank() == 0 {
            println!(
                "MPI_Type_match_size({name}, {size}): size {bytes}; is MPI_{}",
                matched.map_or("?", |(n, _)| *n)
            );
        }
    }
}

/// A predefined datatype reports `MPI_COMBINER_NAMED` and no integers, addresses or datatypes.
fn combiner_named(_comm: &SimpleCommunicator) {
    for entry in predefined_table() {
        let (name, datatype) = (entry.name, (entry.datatype)());
        let (mut ints, mut addrs, mut types, mut combiner): (Count, Count, Count, Count) =
            (-1, -1, -1, -1);
        check(
            unsafe {
                ffi::MPI_Type_get_envelope(
                    datatype,
                    &mut ints,
                    &mut addrs,
                    &mut types,
                    &mut combiner,
                )
            },
            "MPI_Type_get_envelope",
        );
        assert_eq!(combiner, ffi::RSMPI_COMBINER_NAMED(), "{name}: combiner");
        assert_eq!((ints, addrs, types), (0, 0, 0), "{name}: envelope counts");
    }
}

/// The name `MPI_Type_get_name` returns for `datatype`.
fn type_name_of(datatype: ffi::MPI_Datatype) -> String {
    let mut buffer = [0 as c_char; ffi::RSMPI_MAX_OBJECT_NAME];
    let mut length: c_int = -1;
    check(
        unsafe { ffi::MPI_Type_get_name(datatype, buffer.as_mut_ptr(), &mut length) },
        "MPI_Type_get_name",
    );
    let name = unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_str()
        .unwrap_or("<not UTF-8>")
        .to_owned();
    assert_eq!(length as usize, name.len(), "name length");
    name
}

/// `(size, lb, extent)` of `datatype` in bytes, as `i64`, from `MPI_Type_size`,
/// `MPI_Type_get_extent`, `MPI_Type_size_x` and `MPI_Type_get_extent_x`. The two forms must agree.
fn type_layout_of(datatype: ffi::MPI_Datatype, what: &str) -> (i64, i64, i64) {
    let mut size: Count = -1;
    check(
        unsafe { ffi::MPI_Type_size(datatype, &mut size) },
        "MPI_Type_size",
    );
    let (mut lb, mut extent): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
    check(
        unsafe { ffi::MPI_Type_get_extent(datatype, &mut lb, &mut extent) },
        "MPI_Type_get_extent",
    );
    let mut size_x: ffi::MPI_Count = -1;
    check(
        unsafe { ffi::MPI_Type_size_x(datatype, &mut size_x) },
        "MPI_Type_size_x",
    );
    let (mut lb_x, mut extent_x): (ffi::MPI_Count, ffi::MPI_Count) = (-1, -1);
    check(
        unsafe { ffi::MPI_Type_get_extent_x(datatype, &mut lb_x, &mut extent_x) },
        "MPI_Type_get_extent_x",
    );
    let (size, lb, extent) = (size as i64, lb as i64, extent as i64);
    assert_eq!(
        size_x as i64, size,
        "{what}: MPI_Type_size_x against MPI_Type_size"
    );
    assert_eq!(
        (lb_x, extent_x),
        (lb, extent),
        "{what}: MPI_Type_get_extent_x against MPI_Type_get_extent"
    );
    (size, lb, extent)
}

/// `MPI_Type_get_envelope` of `datatype` as `(combiner, ni, na, nd)`.
fn type_envelope_of(datatype: ffi::MPI_Datatype) -> (Count, Count, Count, Count) {
    let (mut ints, mut addrs, mut types, mut combiner): (Count, Count, Count, Count) =
        (-1, -1, -1, -1);
    check(
        unsafe {
            ffi::MPI_Type_get_envelope(datatype, &mut ints, &mut addrs, &mut types, &mut combiner)
        },
        "MPI_Type_get_envelope",
    );
    (combiner, ints, addrs, types)
}

/// `(true_lb, true_extent)` of `datatype` in bytes, as `i64`, from `MPI_Type_get_true_extent` and
/// `MPI_Type_get_true_extent_x`. The two forms must agree.
fn type_true_extent_of(datatype: ffi::MPI_Datatype, what: &str) -> (i64, i64) {
    let (mut true_lb, mut true_extent): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
    check(
        unsafe { ffi::MPI_Type_get_true_extent(datatype, &mut true_lb, &mut true_extent) },
        "MPI_Type_get_true_extent",
    );
    let (mut true_lb_x, mut true_extent_x): (ffi::MPI_Count, ffi::MPI_Count) = (-1, -1);
    check(
        unsafe { ffi::MPI_Type_get_true_extent_x(datatype, &mut true_lb_x, &mut true_extent_x) },
        "MPI_Type_get_true_extent_x",
    );
    let (true_lb, true_extent) = (true_lb as i64, true_extent as i64);
    assert_eq!(
        (true_lb_x, true_extent_x),
        (true_lb, true_extent),
        "{what}: MPI_Type_get_true_extent_x against MPI_Type_get_true_extent"
    );
    (true_lb, true_extent)
}

/// Sends one instance of `datatype` over `source` to the next rank and receives the previous
/// rank's message as `received_len` contiguous `i32` (the type signature of the message).
fn derived_ring_exchange<D: Datatype>(
    comm: &SimpleCommunicator,
    source: &[i32],
    datatype: &D,
    received_len: usize,
) -> Vec<i32> {
    derived_ring_exchange_of(comm, source, 1, datatype, received_len)
}

/// Like `derived_ring_exchange`, with `count` instances of `datatype` (placed one extent apart)
/// starting at the first element of `source`.
fn derived_ring_exchange_of<D: Datatype>(
    comm: &SimpleCommunicator,
    source: &[i32],
    count: Count,
    datatype: &D,
    received_len: usize,
) -> Vec<i32> {
    let size = comm.size();
    let rank = comm.rank();
    let mut received = vec![-1i32; received_len];
    // SAFETY: every layout of the scenario stays inside the `source` array.
    let view = unsafe { mpi::datatype::View::with_count_and_datatype(source, count, datatype) };
    mpi::point_to_point::send_receive_into(
        &view,
        &comm.process_at_rank((rank + 1) % size),
        &mut received[..],
        &comm.process_at_rank((rank + size - 1) % size),
    );
    received
}

/// A new, uncommitted `MPI_Type_create_resized` of `contiguous(2)` of `i32` with `lb = -4` and
/// `extent = 16`, made through raw `ffi`. The contiguous type it was built from is freed before
/// the function returns, which MPI allows: "Freeing a datatype does not affect any other
/// datatype that was built from the freed datatype" (MPI-4.1 section 5.1.9). The caller owns the returned handle and frees it.
fn raw_resized_contiguous2() -> ffi::MPI_Datatype {
    let null = ffi::RSMPI_DATATYPE_NULL();
    let mut base = null;
    check(
        unsafe { ffi::MPI_Type_contiguous(2, i32::equivalent_datatype().as_raw(), &mut base) },
        "MPI_Type_contiguous",
    );
    let mut resized = null;
    check(
        unsafe { ffi::MPI_Type_create_resized(base, -4, 16, &mut resized) },
        "MPI_Type_create_resized",
    );
    check(unsafe { ffi::MPI_Type_free(&mut base) }, "MPI_Type_free");
    assert_eq!(base, null, "MPI_Type_free of the contiguous base");
    resized
}

/// The struct that `#[derive(Equivalence)]` would be applied to: `#[repr(C)]` so that its layout is
/// fixed (`i32` at 0, `[i16; 3]` at 4 to 10, then 6 bytes of padding, `f64` at 16, 24 bytes in all).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Probe {
    a: i32,
    b: [i16; 3],
    c: f64,
}

impl Probe {
    /// What `rank` sends: every field encodes the rank, so a value from the wrong peer differs.
    fn of_rank(rank: i32) -> Probe {
        let r = rank as i16;
        Probe {
            a: 1000 * rank + 1,
            b: [10 * r + 1, 10 * r + 2, 10 * r + 3],
            c: f64::from(rank) + 0.5,
        }
    }

    /// What `MPI_Sendrecv` leaves in a receive buffer that has not been written: every field is
    /// recognisably not a value of `of_rank`.
    fn unset() -> Probe {
        Probe {
            a: -1,
            b: [-1; 3],
            c: -1.0,
        }
    }
}

/// `Probe`'s datatype, built the way `#[derive(Equivalence)]` expands (`mpi-derive/src/lib.rs`,
/// `equivalence_for_struct`): `UserDatatype::structured` with one block per field, `offset_of!`
/// displacements, and for the array field an uncommitted `contiguous` of the element type. The
/// scenario binary is built without the `derive` feature, and the macro's own universe check panics in
/// a host-initialized process (`src/datatype.rs`, `check_derive_equivalence_universe_state`), so
/// the macro itself is not run; this is the call it makes.
fn probe_datatype() -> mpi::datatype::UserDatatype {
    use mpi::{
        datatype::{UncommittedDatatypeRef, UncommittedUserDatatype, UserDatatype},
        Address,
    };

    UserDatatype::structured::<UncommittedDatatypeRef>(
        &[1, 1, 1],
        &[
            offset_of!(Probe, a) as Address,
            offset_of!(Probe, b) as Address,
            offset_of!(Probe, c) as Address,
        ],
        &[
            UncommittedDatatypeRef::from(i32::equivalent_datatype()),
            UncommittedDatatypeRef::from(&UncommittedUserDatatype::contiguous(
                3,
                &i16::equivalent_datatype(),
            )),
            UncommittedDatatypeRef::from(f64::equivalent_datatype()),
        ],
    )
}

/// Compares two `Probe`s field by field, naming the field that differs.
fn assert_probe_fields(got: Probe, want: Probe, what: &str) {
    assert_eq!(got.a, want.a, "{what}: field a");
    assert_eq!(got.b, want.b, "{what}: field b");
    assert_eq!(got.c, want.c, "{what}: field c");
}

/// One `MPI_Sendrecv` around the ring through raw `ffi`: `sendcount` instances of `sendtype` at
/// `sendbuf` go to the next rank, and `recvcount` instances of `recvtype` are received into
/// `recvbuf` from the previous one. `sendbuf` may be `MPI_BOTTOM`.
///
/// # Safety
/// The buffers and datatypes must describe memory that is valid for the call, and `size >= 2`.
unsafe fn raw_ring_sendrecv(
    comm: &SimpleCommunicator,
    sendbuf: *const c_void,
    sendcount: c_int,
    sendtype: ffi::MPI_Datatype,
    recvbuf: *mut c_void,
    recvcount: c_int,
    recvtype: ffi::MPI_Datatype,
) {
    let size = comm.size();
    let rank = comm.rank();
    check(
        ffi::MPI_Sendrecv(
            sendbuf,
            sendcount,
            sendtype,
            (rank + 1) % size,
            0,
            recvbuf,
            recvcount,
            recvtype,
            (rank + size - 1) % size,
            0,
            comm.as_raw(),
            ffi::RSMPI_STATUS_IGNORE(),
        ),
        "MPI_Sendrecv",
    );
}

/// Sends `Probe::of_rank(rank)` as one instance of `send_type` and receives the previous rank's
/// as one instance of `recv_type`.
fn probe_ring_exchange(
    comm: &SimpleCommunicator,
    send_type: ffi::MPI_Datatype,
    recv_type: ffi::MPI_Datatype,
) -> Probe {
    let sent = Probe::of_rank(comm.rank());
    let mut received = Probe::unset();
    // SAFETY: both buffers are live `Probe`s, and both types describe fields of a `Probe`.
    unsafe {
        raw_ring_sendrecv(
            comm,
            &sent as *const Probe as *const c_void,
            1,
            send_type,
            &mut received as *mut Probe as *mut c_void,
            1,
            recv_type,
        )
    };
    received
}

/// One datatype argument of a constructor, as `MPI_Type_get_contents` must return it.
enum Member {
    /// A predefined datatype: the very same handle (MPI-4.1 section 5.1.13: "the returned datatype
    /// is equal to that (constant) predefined datatype and cannot be freed").
    Named(ffi::MPI_Datatype),
    /// A derived datatype: some handle whose envelope has this combiner. The standard says it is a
    /// new datatype object the caller frees, and leaves open whether a library makes a new object
    /// or counts a reference (the advice to implementors), so only the combiner is checked.
    Derived(fn() -> c_int),
}

/// What `MPI_Type_get_contents` must return for one datatype: the integers, the addresses and
/// the datatypes, as the constructor was called (MPI-4.1 section 5.1.13).
struct Contents {
    ints: Vec<c_int>,
    addrs: Vec<ffi::MPI_Aint>,
    types: Vec<Member>,
}

/// Decodes `datatype` with `MPI_Type_get_contents`, sized from `MPI_Type_get_envelope` (the
/// standard requires `max_* >= num_*` and the arrays are exactly that big), compares it with
/// `expected`, and frees every returned handle that is not predefined. `datatype` must not be
/// predefined: `MPI_Type_get_contents` of a `MPI_COMBINER_NAMED` type is erroneous, so it is
/// never called on one.
fn check_contents(datatype: ffi::MPI_Datatype, expected: &Contents, what: &str) {
    let (combiner, ni, na, nd) = type_envelope_of(datatype);
    assert_ne!(
        combiner,
        ffi::RSMPI_COMBINER_NAMED(),
        "{what}: get_contents is erroneous on a predefined datatype"
    );
    assert_eq!(
        (ni as usize, na as usize, nd as usize),
        (
            expected.ints.len(),
            expected.addrs.len(),
            expected.types.len()
        ),
        "{what}: envelope counts against the expected contents"
    );
    // Every slot starts at a value the call must overwrite: no handle is `usize::MAX`.
    let mut ints: Vec<c_int> = vec![-1; ni as usize];
    let mut addrs: Vec<ffi::MPI_Aint> = vec![-1; na as usize];
    let mut types: Vec<ffi::MPI_Datatype> = vec![usize::MAX; nd as usize];
    check(
        unsafe {
            ffi::MPI_Type_get_contents(
                datatype,
                ni,
                na,
                nd,
                ints.as_mut_ptr(),
                addrs.as_mut_ptr(),
                types.as_mut_ptr(),
            )
        },
        "MPI_Type_get_contents",
    );
    assert_eq!(ints, expected.ints, "{what}: integers");
    assert_eq!(addrs, expected.addrs, "{what}: addresses");
    for (i, (got, want)) in types.iter_mut().zip(&expected.types).enumerate() {
        assert_ne!(*got, usize::MAX, "{what}: datatype {i} was written");
        let (member_combiner, ..) = type_envelope_of(*got);
        match want {
            Member::Named(handle) => {
                assert_eq!(*got, *handle, "{what}: datatype {i} is the same handle");
                assert_eq!(
                    member_combiner,
                    ffi::RSMPI_COMBINER_NAMED(),
                    "{what}: datatype {i} is predefined"
                );
            }
            Member::Derived(accessor) => {
                assert_eq!(member_combiner, accessor(), "{what}: datatype {i} combiner");
            }
        }
        // Only a derived handle is freed; a predefined one comes back as itself and is never freed.
        if member_combiner != ffi::RSMPI_COMBINER_NAMED() {
            check(unsafe { ffi::MPI_Type_free(got) }, "MPI_Type_free");
            assert_eq!(
                *got,
                ffi::RSMPI_DATATYPE_NULL(),
                "{what}: MPI_Type_free of returned datatype {i}"
            );
        }
    }
}

/// The array of the `subarray` and `darray` steps: 4 x 6 (x 2) `i32`. The grid of `subarray` is
/// `SUBARRAY_SIZES`; the global array of `darray` is `DARRAY_GSIZES`.
const SUBARRAY_SIZES: [c_int; 2] = [4, 6];
const SUBARRAY_SUBSIZES: [c_int; 2] = [2, 3];
const SUBARRAY_STARTS: [c_int; 2] = [1, 2];
const DARRAY_GSIZES: [c_int; 3] = [4, 6, 2];

/// A new, uncommitted `MPI_Type_create_subarray` of `i32` over `SUBARRAY_SIZES` with the given
/// `order` (`RSMPI_ORDER_C()` or `RSMPI_ORDER_FORTRAN()`), through raw `ffi`. The caller owns the
/// returned handle and frees it.
fn raw_subarray(order: c_int) -> ffi::MPI_Datatype {
    let mut subarray = ffi::RSMPI_DATATYPE_NULL();
    check(
        unsafe {
            ffi::MPI_Type_create_subarray(
                SUBARRAY_SIZES.len() as c_int,
                SUBARRAY_SIZES.as_ptr(),
                SUBARRAY_SUBSIZES.as_ptr(),
                SUBARRAY_STARTS.as_ptr(),
                order,
                i32::equivalent_datatype().as_raw(),
                &mut subarray,
            )
        },
        "MPI_Type_create_subarray",
    );
    subarray
}

/// How one dimension of the darray step is distributed. Every dimension of the step passes
/// `RSMPI_DISTRIBUTE_DFLT_DARG()` as its distribution argument.
#[derive(Clone, Copy)]
enum Distribution {
    Block,
    Cyclic,
    None,
}

impl Distribution {
    /// The value passed to `MPI_Type_create_darray`.
    fn accessor(self) -> c_int {
        match self {
            Distribution::Block => ffi::RSMPI_DISTRIBUTE_BLOCK(),
            Distribution::Cyclic => ffi::RSMPI_DISTRIBUTE_CYCLIC(),
            Distribution::None => ffi::RSMPI_DISTRIBUTE_NONE(),
        }
    }
}

/// The distribution of the darray step: dimension 0 (4 elements) cyclic, dimension 1 (6 elements,
/// 2 processes) block, dimension 2 (2 elements, 1 process) not distributed.
const DARRAY_DISTRIBS: [Distribution; 3] = [
    Distribution::Cyclic,
    Distribution::Block,
    Distribution::None,
];

/// The process grid of the darray step for `size` ranks: `[size / 2, 2, 1]`.
fn darray_psizes(size: c_int) -> [c_int; 3] {
    [size / 2, 2, 1]
}

/// A new, uncommitted `MPI_Type_create_darray` of `i32` over `DARRAY_GSIZES` for `rank` of `size`,
/// with `distribs`, the default distribution argument in every dimension, and the process grid
/// `darray_psizes(size)`, through raw `ffi`. The caller owns the returned handle and frees it.
fn raw_darray(
    size: c_int,
    rank: c_int,
    distribs: [Distribution; 3],
    order: c_int,
) -> ffi::MPI_Datatype {
    let distribs = distribs.map(Distribution::accessor);
    let dargs = [ffi::RSMPI_DISTRIBUTE_DFLT_DARG(); 3];
    let psizes = darray_psizes(size);
    let mut darray = ffi::RSMPI_DATATYPE_NULL();
    check(
        unsafe {
            ffi::MPI_Type_create_darray(
                size,
                rank,
                DARRAY_GSIZES.len() as c_int,
                DARRAY_GSIZES.as_ptr(),
                distribs.as_ptr(),
                dargs.as_ptr(),
                psizes.as_ptr(),
                order,
                i32::equivalent_datatype().as_raw(),
                &mut darray,
            )
        },
        "MPI_Type_create_darray",
    );
    darray
}

/// The element offsets in the global array that `rank` owns under `MPI_Type_create_darray`, with
/// the default distribution argument in every dimension, in increasing order: the order of the
/// type map. MPI-4.1 section 5.1.4 defines the layout; this follows it in `i64`:
///
/// - The process grid. "The ordering of processes in the process grid is assumed to be
///   row-major, as in the case of virtual Cartesian process topologies", for Fortran arrays as
///   well as C arrays, so the coordinates `r[i]` come from the standard's code fragment and do not
///   depend on `order`: `t_size` starts as the product of `psizes`, then for each `i`
///   `t_size /= psizes[i]; r[i] = t_rank / t_size; t_rank %= t_size`.
/// - Block with the default argument is cyclic with `darg = (gsize + psize - 1) / psize`; cyclic
///   with the default argument is cyclic with `darg = 1`; "not distributed" is cyclic with
///   `darg = gsize`. A cyclic dimension gives process `r` the blocks `r`, `r + psize`,
///   `r + 2 * psize`, ... of `darg` consecutive indices each, so an index `x < gsize` is
///   owned when `(x / darg) % psize == r`.
/// - Storage order. `MPI_ORDER_C` is row-major (the last index has stride 1); `MPI_ORDER_FORTRAN`
///   is column-major (the first index has stride 1).
fn darray_owned_offsets(
    rank: i64,
    gsizes: &[i64],
    distribs: &[Distribution],
    psizes: &[i64],
    fortran: bool,
) -> Vec<i64> {
    let ndims = gsizes.len();
    assert!(
        distribs.len() == ndims && psizes.len() == ndims,
        "one distribution and one process-grid size per dimension"
    );
    let size: i64 = psizes.iter().product();
    assert!((0..size).contains(&rank), "rank {rank} is in 0..{size}");
    // The coordinates of `rank` in the row-major process grid.
    let mut coordinates = vec![0i64; ndims];
    let (mut t_rank, mut t_size) = (rank, size);
    for i in 0..ndims {
        t_size /= psizes[i];
        coordinates[i] = t_rank / t_size;
        t_rank %= t_size;
    }
    // The indices of each dimension that this process owns.
    let owned: Vec<Vec<i64>> = (0..ndims)
        .map(|i| {
            let darg = match distribs[i] {
                Distribution::Block => (gsizes[i] + psizes[i] - 1) / psizes[i],
                Distribution::Cyclic => 1,
                Distribution::None => gsizes[i],
            };
            (0..gsizes[i])
                .filter(|x| (x / darg) % psizes[i] == coordinates[i])
                .collect()
        })
        .collect();
    // The offset of index `x` of dimension `i` is `x * stride[i]`.
    let stride: Vec<i64> = (0..ndims)
        .map(|i| {
            if fortran {
                gsizes[..i].iter().product()
            } else {
                gsizes[i + 1..].iter().product()
            }
        })
        .collect();
    let mut offsets = vec![0i64];
    for (indices, stride) in owned.iter().zip(&stride) {
        offsets = offsets
            .iter()
            .flat_map(|base| indices.iter().map(move |x| base + x * stride))
            .collect();
    }
    offsets.sort_unstable();
    offsets
}

/// The scenario `derived_datatypes`: the integer-count and byte-displacement constructors,
/// `MPI_Type_create_resized`, `dup`, `commit` and `free`, and the pack family on a derived
/// datatype.
///
/// Section numbers are those of MPI-4.1: 5.1.2 (constructors), 5.1.7 (extent and bounds, and
/// `MPI_Type_create_resized`), 5.1.8 (true extent), 5.1.9
/// (commit and free), 5.1.10 (`MPI_Type_dup`), 5.1.13 (decoding), 5.2 and 5.3 (pack and
/// canonical pack), 7.8 (names) and 14.5.2 (`external32`). The data checks go around a ring with
/// `MPI_Sendrecv` (the safe `send_receive_into`): rank `r` sends to `r + 1` and receives from
/// `r - 1`, and a source value is `1000 * source_rank + index`, so a value that came from the
/// wrong peer or the wrong element differs. Every datatype is freed: through `Drop` for the safe
/// ones, through `MPI_Type_free` for the raw ones.
fn derived_datatypes(comm: &SimpleCommunicator) {
    use mpi::datatype::{DatatypeRef, UserDatatype};

    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // The ring needs a second rank; a send to oneself is not guaranteed to complete.
        if rank == 0 {
            println!("rank 0: derived_datatypes: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    // `1000 * rank + index` stays below `i32::MAX` and identifies the rank uniquely as long as
    // the index is below 1000.
    assert!(size < 1000, "the scenario encodes the rank in 1000 * rank");
    let previous = (rank + size - 1) % size;
    let int = i32::equivalent_datatype();
    let int_raw = int.as_raw();
    let null = ffi::RSMPI_DATATYPE_NULL();

    // What this rank sends: 16 elements, more than any layout below reaches.
    let source: Vec<i32> = (0..16).map(|index| 1000 * rank + index).collect();
    // What `previous` sent, at the given element indices of its source array.
    let from_previous = |elements: &[i32]| -> Vec<i32> {
        elements
            .iter()
            .map(|index| 1000 * previous + index)
            .collect()
    };
    // One layout: the datatype, the element indices of the type map in order, and `(size, lb,
    // extent)` in bytes. Sizes and extents are `i64` arithmetic on the 4-byte element: the size is
    // the number of elements times 4; the lower bound is the smallest displacement times 4 and
    // the upper bound the largest displacement plus its block length times 4 (MPI-4.1 section
    // 5.1.7, with no explicit markers), and the extent is `ub - lb`.
    let elem: i64 = 4;
    type Layout = (&'static str, UserDatatype, Vec<i32>, (i64, i64, i64));
    let layouts: Vec<Layout> = vec![
        (
            // 3 blocks of 2, 4 apart: elements 0 1, 4 5, 8 9. ub = ((3 - 1) * 4 + 2) elements.
            "vector(3, 2, 4)",
            UserDatatype::vector(3, 2, 4, &int),
            vec![0, 1, 4, 5, 8, 9],
            (3 * 2 * elem, 0, ((3 - 1) * 4 + 2) * elem),
        ),
        (
            "contiguous(5)",
            UserDatatype::contiguous(5, &int),
            vec![0, 1, 2, 3, 4],
            (5 * elem, 0, 5 * elem),
        ),
        (
            // Blocks in the order given, not sorted: 2 at 5, 1 at 0, 3 at 9. lb 0, ub (9 + 3).
            "indexed([2, 1, 3], [5, 0, 9])",
            UserDatatype::indexed(&[2, 1, 3], &[5, 0, 9], &int),
            vec![5, 6, 0, 9, 10, 11],
            ((2 + 1 + 3) * elem, 0, (9 + 3) * elem),
        ),
        (
            // 2 per block at 6 and 1. lb is the smallest displacement (1) times 4; ub is (6 + 2)
            // times 4, so the extent is ub - lb = (8 - 1) * 4.
            "indexed_block(2, [6, 1])",
            UserDatatype::indexed_block(2, &[6, 1], &int),
            vec![6, 7, 1, 2],
            (2 * 2 * elem, elem, (6 + 2 - 1) * elem),
        ),
        (
            // The byte-displacement forms: displacements are in bytes, so element `e` sits at
            // byte `4 * e`. 3 blocks of 1 element, 12 bytes apart: elements 0, 3, 6. lb 0; ub =
            // (3 - 1) * 12 + 4 = 28, so the extent is 28.
            "heterogeneous_vector(3, 1, 12)",
            UserDatatype::heterogeneous_vector(3, 1, 12, &int),
            vec![0, 3, 6],
            (3 * elem, 0, (3 - 1) * 12 + elem),
        ),
        (
            // 1 element at byte 16 (element 4), then 2 elements at byte 4 (elements 1, 2), in the
            // order given. lb is the smallest displacement, 4; ub = max(16 + 1 * 4, 4 + 2 * 4) =
            // 20, so the extent is 20 - 4 = 16.
            "heterogeneous_indexed([1, 2], [16, 4])",
            UserDatatype::heterogeneous_indexed(&[1, 2], &[16, 4], &int),
            vec![4, 1, 2],
            ((1 + 2) * elem, 4, 16 + elem - 4),
        ),
        (
            // 2 elements at byte 20 (elements 5, 6), then 2 at byte 0 (elements 0, 1). lb 0; ub =
            // 20 + 2 * 4 = 28, so the extent is 28.
            "heterogeneous_indexed_block(2, [20, 0])",
            UserDatatype::heterogeneous_indexed_block(2, &[20, 0], &int),
            vec![5, 6, 0, 1],
            (2 * 2 * elem, 0, 20 + 2 * elem),
        ),
    ];
    for (name, datatype, elements, expected) in &layouts {
        assert_eq!(
            derived_ring_exchange(comm, &source, datatype, elements.len()),
            from_previous(elements),
            "{name}: received values"
        );
        assert_eq!(
            type_layout_of(datatype.as_raw(), name),
            *expected,
            "{name}: (size, lb, extent)"
        );
    }
    // The first layout is the vector, used again below.
    let vector = &layouts[0].1;
    let vector_elements = &layouts[0].2;

    // `dup` through the safe `.dup()`. MPI-4.1 section 7.8 (`MPI_TYPE_GET_NAME`): `type_name` is
    // "the name previously stored on the datatype, or an empty string if no such name exists",
    // so a derived type that was never named has the empty name. Naming the dup through raw
    // `ffi` must leave the original alone: a dup that handed back the original's handle would
    // rename the original. The name is checked before the envelope, the layout and the data, which
    // such a dup would pass or fail for unrelated reasons.
    let duplicate = vector.dup();
    let dup_name = CString::new("rsmpi-dup").expect("no interior NUL");
    check(
        unsafe { ffi::MPI_Type_set_name(duplicate.as_raw(), dup_name.as_ptr()) },
        "MPI_Type_set_name",
    );
    assert_eq!(
        type_name_of(duplicate.as_raw()),
        "rsmpi-dup",
        "name of the dup"
    );
    assert_eq!(type_name_of(vector.as_raw()), "", "name of the original");
    assert_ne!(duplicate.as_raw(), vector.as_raw(), "dup has a new handle");
    let (combiner, ints, addrs, types) = type_envelope_of(duplicate.as_raw());
    assert_eq!(combiner, ffi::RSMPI_COMBINER_DUP(), "dup: combiner");
    assert_eq!((ints, addrs, types), (0, 0, 1), "dup: envelope counts");
    assert_eq!(
        type_layout_of(duplicate.as_raw(), "dup"),
        type_layout_of(vector.as_raw(), "original"),
        "dup: (size, lb, extent) equal the original's"
    );
    assert_eq!(
        derived_ring_exchange(comm, &source, &duplicate, vector_elements.len()),
        derived_ring_exchange(comm, &source, vector, vector_elements.len()),
        "dup: data equal the original's"
    );
    drop(duplicate);

    // Raw `MPI_Type_commit` and `MPI_Type_free` (section 5.1.9): commit leaves the handle as it
    // is, free sets it to `MPI_DATATYPE_NULL`.
    {
        let mut handle = null;
        check(
            unsafe { ffi::MPI_Type_contiguous(3, int_raw, &mut handle) },
            "MPI_Type_contiguous",
        );
        assert_ne!(handle, null, "MPI_Type_contiguous wrote a handle");
        let uncommitted = handle;
        check(
            unsafe { ffi::MPI_Type_commit(&mut handle) },
            "MPI_Type_commit",
        );
        assert_eq!(
            handle, uncommitted,
            "MPI_Type_commit leaves the handle alone"
        );
        // SAFETY: the handle stays valid until the `MPI_Type_free` below.
        let committed = unsafe { DatatypeRef::from_raw(handle) };
        assert_eq!(
            derived_ring_exchange(comm, &source, &committed, 3),
            from_previous(&[0, 1, 2]),
            "the committed raw type sends"
        );
        assert_ne!(handle, null, "the handle is live before MPI_Type_free");
        check(unsafe { ffi::MPI_Type_free(&mut handle) }, "MPI_Type_free");
        assert_eq!(
            handle, null,
            "MPI_Type_free sets the handle to MPI_DATATYPE_NULL"
        );
    }

    // `MPI_Type_create_resized` (MPI-4.1 section 5.1.7) of `contiguous(2)` of `i32` with `lb = -4`
    // and `extent = 16`, through raw `ffi` (the safe layer has no wrapper). The section says the
    // call "returns in newtype a handle to a new datatype that is identical to oldtype, except
    // that the lower bound of this new datatype is set to be lb, and its upper bound is set to be
    // lb + extent", which "affects the behavior of the datatype when used in communication
    // operations, with count > 1". The type map is the two ints at bytes 0 and 4, so the size is 8
    // whatever the bounds are, the lower bound is -4 and the extent is 16, in `i64` because `lb`
    // is negative. Section 5.1.8: `true_lb` is "the lower bound of the corresponding typemap,
    // ignoring explicit lower bound markers" and `true_extent` is "the extent of the
    // corresponding typemap, ignoring explicit lower bound and upper bound markers": min disp =
    // 0 and (4 + 4) - 0 = 8, whatever the resize did.
    {
        let mut resized = raw_resized_contiguous2();
        assert_ne!(resized, null, "the resized handle is live");
        check(
            unsafe { ffi::MPI_Type_commit(&mut resized) },
            "MPI_Type_commit",
        );
        // The data come before the queries, so that a wrong extent shows here first. Two
        // instances sent from byte 4 of the source (`&source[1..]`) lie one extent (16 bytes)
        // apart: the elements are at bytes 4 and 8 (elements 1, 2) and at 4 + 16 and 8 + 16
        // (elements 5, 6). An extent of 8 (the true extent) would send elements 1, 2, 3, 4; the
        // arguments swapped (`lb = 16`, `extent = -4`) would send 1, 2, 0, 1. A wrong `lb` with
        // the right extent sends the same data: only `MPI_Type_get_extent` below pins `lb`.
        // SAFETY: the handle stays valid until the `MPI_Type_free` below.
        let committed = unsafe { DatatypeRef::from_raw(resized) };
        assert_eq!(
            derived_ring_exchange_of(comm, &source[1..], 2, &committed, 4),
            from_previous(&[1, 2, 5, 6]),
            "resized: two instances from byte 4"
        );
        assert_eq!(
            type_layout_of(resized, "resized"),
            (2 * elem, -4, 16),
            "resized: (size, lb, extent)"
        );
        assert_eq!(
            type_true_extent_of(resized, "resized"),
            (0, 2 * elem),
            "resized: (true_lb, true_extent)"
        );
        let (combiner, ints, addrs, types) = type_envelope_of(resized);
        assert_eq!(combiner, ffi::RSMPI_COMBINER_RESIZED(), "resized: combiner");
        assert_eq!((ints, addrs, types), (0, 2, 1), "resized: envelope counts");
        check(unsafe { ffi::MPI_Type_free(&mut resized) }, "MPI_Type_free");
        assert_eq!(resized, null, "MPI_Type_free of the resized type");
    }

    // `UserDatatype::structured` (MPI-4.1 section 5.1.2, `MPI_Type_create_struct`) on `Probe`, built
    // as `#[derive(Equivalence)]` expands it (`probe_datatype`). The ring compares the fields one by
    // one: a field received from the wrong peer, or at the wrong offset, differs.
    //
    // The type map is `i32` at 0, three `i16` at 4, 6 and 8, and `f64` at 16, so the size is
    // 4 + 3 * 2 + 8 = 18 (the 6 bytes between the `i16`s and the `f64` are a hole). Section 5.1.6:
    // `lb = 0` and `ub = 16 + 8 = 24` from the type map, and "ϵ is the least nonnegative increment
    // needed to round extent(Typemap) to the next multiple of max_i k_i", here `k = 8` (the `f64`).
    // 24 is already a multiple of 8, so no padding is added and the extent 24 equals
    // `size_of::<Probe>()` (`#[repr(C)]` pads a struct to a multiple of its largest alignment).
    assert_eq!(
        size_of::<Probe>(),
        24,
        "the layout the arithmetic above assumes"
    );
    let want = Probe::of_rank(previous);
    let probe_type = probe_datatype();
    assert_probe_fields(
        probe_ring_exchange(comm, probe_type.as_raw(), probe_type.as_raw()),
        want,
        "structured",
    );
    let probe_size: i64 = 4 + 3 * 2 + 8;
    assert_eq!(
        type_layout_of(probe_type.as_raw(), "structured"),
        (probe_size, 0, size_of::<Probe>() as i64),
        "structured: (size, lb, extent)"
    );

    // The same layout through the raw `MPI_Type_create_struct`: blocks of 1, 3 and 1 of `i32`, `i16`
    // and `f64`. It must have the same size and extent and move the same values. The members differ
    // in size (4, 2 and 8 bytes), so a reordered or narrowed handle changes the size, the extent
    // or the data.
    let raw_struct_types = [
        ffi::RSMPI_INT32_T(),
        ffi::RSMPI_INT16_T(),
        ffi::RSMPI_DOUBLE(),
    ];
    let mut raw_struct = null;
    check(
        unsafe {
            ffi::MPI_Type_create_struct(
                3,
                [1, 3, 1].as_ptr(),
                [
                    offset_of!(Probe, a) as ffi::MPI_Aint,
                    offset_of!(Probe, b) as ffi::MPI_Aint,
                    offset_of!(Probe, c) as ffi::MPI_Aint,
                ]
                .as_ptr(),
                raw_struct_types.as_ptr(),
                &mut raw_struct,
            )
        },
        "MPI_Type_create_struct",
    );
    assert_ne!(raw_struct, null, "MPI_Type_create_struct wrote a handle");
    check(
        unsafe { ffi::MPI_Type_commit(&mut raw_struct) },
        "MPI_Type_commit",
    );
    assert_eq!(
        type_layout_of(raw_struct, "raw struct"),
        (probe_size, 0, size_of::<Probe>() as i64),
        "raw struct: (size, lb, extent)"
    );
    assert_probe_fields(
        probe_ring_exchange(comm, raw_struct, raw_struct),
        want,
        "raw struct",
    );
    // The two spellings describe the same signature: send one, receive with the other.
    assert_probe_fields(
        probe_ring_exchange(comm, raw_struct, probe_type.as_raw()),
        want,
        "raw struct to structured",
    );
    check(
        unsafe { ffi::MPI_Type_free(&mut raw_struct) },
        "MPI_Type_free",
    );
    assert_eq!(raw_struct, null, "MPI_Type_free of the raw struct");
    drop(probe_type);

    // `MPI_BOTTOM` (MPI-4.1 sections 2.5.6 and 5.1.12): a struct type with absolute displacements,
    // the addresses of a local `[i32; 3]` and a local `f64` from `MPI_Get_address`, is sent with
    // `buf = MPI_BOTTOM` and `count = 1`, and received through a relative struct of the same signature
    // (three `i32`, one `f64`). The values differ per rank and per element. A `MPI_BOTTOM` that is
    // not the null address shifts every absolute address and changes the values (or crashes).
    {
        #[repr(C)]
        struct Landing {
            ints: [i32; 3],
            value: f64,
        }
        let local_ints: [i32; 3] = [1000 * rank + 101, 1000 * rank + 102, 1000 * rank + 103];
        let local_value: f64 = f64::from(rank) + 0.25;
        let (mut address_ints, mut address_value): (ffi::MPI_Aint, ffi::MPI_Aint) = (0, 0);
        check(
            unsafe {
                ffi::MPI_Get_address(local_ints.as_ptr() as *const c_void, &mut address_ints)
            },
            "MPI_Get_address",
        );
        check(
            unsafe {
                ffi::MPI_Get_address(
                    &local_value as *const f64 as *const c_void,
                    &mut address_value,
                )
            },
            "MPI_Get_address",
        );
        let members = [ffi::RSMPI_INT32_T(), ffi::RSMPI_DOUBLE()];
        let make = |displacements: [ffi::MPI_Aint; 2]| {
            let mut handle = null;
            check(
                unsafe {
                    ffi::MPI_Type_create_struct(
                        2,
                        [3, 1].as_ptr(),
                        displacements.as_ptr(),
                        members.as_ptr(),
                        &mut handle,
                    )
                },
                "MPI_Type_create_struct",
            );
            check(
                unsafe { ffi::MPI_Type_commit(&mut handle) },
                "MPI_Type_commit",
            );
            handle
        };
        let mut absolute = make([address_ints, address_value]);
        let mut relative = make([
            offset_of!(Landing, ints) as ffi::MPI_Aint,
            offset_of!(Landing, value) as ffi::MPI_Aint,
        ]);
        let mut landing = Landing {
            ints: [-1; 3],
            value: -1.0,
        };
        // SAFETY: the absolute type addresses `local_ints` and `local_value`, which are live; the
        // relative type addresses the two fields of `landing`.
        unsafe {
            raw_ring_sendrecv(
                comm,
                ffi::RSMPI_BOTTOM() as *const c_void,
                1,
                absolute,
                &mut landing as *mut Landing as *mut c_void,
                1,
                relative,
            )
        };
        assert_eq!(
            landing.ints,
            [
                1000 * previous + 101,
                1000 * previous + 102,
                1000 * previous + 103
            ],
            "MPI_BOTTOM: the absolute type's integers"
        );
        assert_eq!(
            landing.value,
            f64::from(previous) + 0.25,
            "MPI_BOTTOM: the absolute type's double"
        );
        for handle in [&mut absolute, &mut relative] {
            check(unsafe { ffi::MPI_Type_free(handle) }, "MPI_Type_free");
            assert_eq!(*handle, null, "MPI_Type_free of a BOTTOM type");
        }
    }

    // `MPI_Type_create_subarray` (MPI-4.1 section 5.1.3) of the 4 x 6 grid whose value at offset `k`
    // is `1000 * rank + k` (the C-order linear index), with `sizes [4, 6]`, `subsizes [2, 3]` and
    // `starts [1, 2]`, through raw `ffi`. The section's `order` flag says how the arrays are
    // read: `MPI_ORDER_C` is row-major (the last index runs fastest), `MPI_ORDER_FORTRAN` is
    // column-major (the first index runs fastest). With index `(i, j)` at offset `6 * i + j` in C
    // order, the subarray is rows 1 and 2 and columns 2 to 4: offsets 8 9 10 and 14 15 16. Read
    // column-major the same arrays put `(i, j)` at offset `i + 4 * j`, and the subarray is `i` in
    // 1..=2 and `j` in 2..=4: offsets 9 10, 13 14, 17 18. The two lists differ, so a swapped order
    // value changes the data. Both types have the size of the 6 selected elements (24 bytes)
    // and, as the section's type map has the bounds of the whole array, the extent of all 24
    // elements (96 bytes) and the lower bound 0. All of it in `i64`.
    let grid: Vec<i32> = (0..48).map(|offset| 1000 * rank + offset).collect();
    for (name, order, elements) in [
        (
            "subarray, ORDER_C",
            ffi::RSMPI_ORDER_C(),
            [8, 9, 10, 14, 15, 16],
        ),
        (
            "subarray, ORDER_FORTRAN",
            ffi::RSMPI_ORDER_FORTRAN(),
            [9, 10, 13, 14, 17, 18],
        ),
    ] {
        let mut subarray = raw_subarray(order);
        assert_ne!(subarray, null, "{name}: a handle was written");
        check(
            unsafe { ffi::MPI_Type_commit(&mut subarray) },
            "MPI_Type_commit",
        );
        // SAFETY: the handle stays valid until the `MPI_Type_free` below.
        let committed = unsafe { DatatypeRef::from_raw(subarray) };
        assert_eq!(
            derived_ring_exchange(comm, &grid, &committed, elements.len()),
            from_previous(&elements),
            "{name}: received values"
        );
        let grid_elements: i64 = SUBARRAY_SIZES.iter().map(|&n| i64::from(n)).product();
        let selected: i64 = SUBARRAY_SUBSIZES.iter().map(|&n| i64::from(n)).product();
        assert_eq!(
            type_layout_of(subarray, name),
            (selected * elem, 0, grid_elements * elem),
            "{name}: (size, lb, extent)"
        );
        check(
            unsafe { ffi::MPI_Type_free(&mut subarray) },
            "MPI_Type_free",
        );
        assert_eq!(subarray, null, "MPI_Type_free of the {name} type");
    }

    // `MPI_Type_create_darray` (MPI-4.1 section 5.1.4): the 4 x 6 x 2 array distributed over the
    // process grid `[size / 2, 2, 1]` (`CYCLIC` over dimension 0, `BLOCK` over dimension 1, `NONE`
    // over dimension 2, the default distribution argument everywhere), with `size` and `rank` those
    // of the communicator. The grid has `size / 2 * 2 * 1 = size` processes only when `size` is
    // even, which CI's 2 and 4 ranks are; a run on an odd number of ranks fails here with this
    // message and does not skip. Every dimension keeps the default argument on purpose: the
    // section calls `array_of_dargs[i] * array_of_psizes[i] < array_of_gsizes[i]` erroneous for a
    // `BLOCK` dimension, so a `BLOCK` dimension with an explicit argument of 1 would make the
    // `BLOCK`/`CYCLIC` swap of the constants invalid at the constructor, before any data is
    // compared. The expected offsets come from `darray_owned_offsets` for both orders. The array
    // holds `1000 * rank + offset` at every offset (`offset` = the linear index in the order
    // under test), so this rank receives `previous`'s owned offsets, which the helper computes
    // for rank `previous`, in type-map (increasing offset) order. The type owns `owned` elements
    // (size = 4 * owned) and its extent is the whole array, 4 * 6 * 2 * 4 bytes.
    assert!(
        size % 2 == 0,
        "the darray step uses the process grid [size / 2, 2, 1] and needs an even number of ranks \
         (CI runs 2 and 4); got {size}"
    );
    let gsizes: Vec<i64> = DARRAY_GSIZES.iter().map(|&n| i64::from(n)).collect();
    let psizes: Vec<i64> = darray_psizes(size).iter().map(|&n| i64::from(n)).collect();
    let array_elements: i64 = gsizes.iter().product();
    for (name, order, fortran) in [
        ("darray, ORDER_C", ffi::RSMPI_ORDER_C(), false),
        ("darray, ORDER_FORTRAN", ffi::RSMPI_ORDER_FORTRAN(), true),
    ] {
        let owned_by = |r: c_int| {
            darray_owned_offsets(i64::from(r), &gsizes, &DARRAY_DISTRIBS, &psizes, fortran)
        };
        let (mine, theirs) = (owned_by(rank), owned_by(previous));
        assert!(
            !mine.is_empty() && !theirs.is_empty(),
            "{name}: every rank owns elements"
        );
        let mut darray = raw_darray(size, rank, DARRAY_DISTRIBS, order);
        assert_ne!(darray, null, "{name}: a handle was written");
        check(
            unsafe { ffi::MPI_Type_commit(&mut darray) },
            "MPI_Type_commit",
        );
        // SAFETY: the handle stays valid until the `MPI_Type_free` below.
        let committed = unsafe { DatatypeRef::from_raw(darray) };
        let expected: Vec<i32> = theirs
            .iter()
            .map(|&offset| 1000 * previous + offset as i32)
            .collect();
        assert_eq!(
            derived_ring_exchange(comm, &grid, &committed, theirs.len()),
            expected,
            "{name}: received values"
        );
        assert_eq!(
            type_layout_of(darray, name),
            (mine.len() as i64 * elem, 0, array_elements * elem),
            "{name}: (size, lb, extent)"
        );
        check(unsafe { ffi::MPI_Type_free(&mut darray) }, "MPI_Type_free");
        assert_eq!(darray, null, "MPI_Type_free of the {name} type");
    }

    // `combiners_of_every_constructor`: every constructor of the scenario reports its combiner, the
    // envelope counts and the contents `MPI_Type_get_contents` decodes. The counts are MPI-4.1
    // section 5.1.13, which lists per combiner:
    //   MPI_COMBINER_DUP            ni = 0,           na = 0, nd = 1
    //   MPI_COMBINER_CONTIGUOUS     ni = 1,           na = 0, nd = 1
    //   MPI_COMBINER_VECTOR         ni = 3,           na = 0, nd = 1
    //   MPI_COMBINER_INDEXED        ni = 2 * count + 1, na = 0, nd = 1
    //   MPI_COMBINER_INDEXED_BLOCK  ni = count + 2,   na = 0, nd = 1
    //   MPI_COMBINER_HVECTOR        ni = 2,           na = 1, nd = 1
    //   MPI_COMBINER_HINDEXED       ni = count + 1,   na = count, nd = 1
    //   MPI_COMBINER_HINDEXED_BLOCK ni = 2,           na = count, nd = 1
    //   MPI_COMBINER_STRUCT         ni = count + 1,   na = count, nd = count
    //   MPI_COMBINER_RESIZED        ni = 0,           na = 2, nd = 1
    //   MPI_COMBINER_SUBARRAY       ni = 3 * ndims + 2, na = 0, nd = 1
    //   MPI_COMBINER_DARRAY         ni = 4 * ndims + 4, na = 0, nd = 1
    // `count` is the constructor's own `count` argument. The same section gives where each
    // constructor argument is returned: the integers in the order of the call (`count` first where
    // the constructor has one, then the block lengths, then the integer displacements), the
    // `MPI_Aint` arguments in `array_of_addresses`, and the old types in `array_of_datatypes`.
    // Later constructors append rows.
    type Combiner<'a> = (
        &'static str,
        Box<dyn Fn() -> UserDatatype + 'a>,
        fn() -> c_int,
        (Count, Count, Count),
        Box<dyn Fn() -> Contents + 'a>,
    );
    let combiners: Vec<Combiner<'_>> = vec![
        (
            // The oldtype is the vector: derived, so a new datatype that is a vector.
            "dup",
            Box::new(|| UserDatatype::vector(3, 2, 4, &i32::equivalent_datatype()).dup()),
            ffi::RSMPI_COMBINER_DUP,
            (0, 0, 1),
            Box::new(|| Contents {
                ints: vec![],
                addrs: vec![],
                types: vec![Member::Derived(ffi::RSMPI_COMBINER_VECTOR)],
            }),
        ),
        (
            "contiguous",
            Box::new(|| UserDatatype::contiguous(5, &i32::equivalent_datatype())),
            ffi::RSMPI_COMBINER_CONTIGUOUS,
            (1, 0, 1),
            Box::new(|| Contents {
                ints: vec![5],
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            "vector",
            Box::new(|| UserDatatype::vector(3, 2, 4, &i32::equivalent_datatype())),
            ffi::RSMPI_COMBINER_VECTOR,
            (3, 0, 1),
            Box::new(|| Contents {
                ints: vec![3, 2, 4],
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // count = 3 blocks: i[0] = count, then the block lengths, then the displacements.
            "indexed",
            Box::new(|| UserDatatype::indexed(&[2, 1, 3], &[5, 0, 9], &i32::equivalent_datatype())),
            ffi::RSMPI_COMBINER_INDEXED,
            (2 * 3 + 1, 0, 1),
            Box::new(|| Contents {
                ints: vec![3, 2, 1, 3, 5, 0, 9],
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // count = 2 blocks: i[0] = count, i[1] = blocklength, then the displacements.
            "indexed_block",
            Box::new(|| UserDatatype::indexed_block(2, &[6, 1], &i32::equivalent_datatype())),
            ffi::RSMPI_COMBINER_INDEXED_BLOCK,
            (2 + 2, 0, 1),
            Box::new(|| Contents {
                ints: vec![2, 2, 6, 1],
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // The stride is in bytes, so it is the one address.
            "hvector",
            Box::new(|| UserDatatype::heterogeneous_vector(3, 1, 12, &i32::equivalent_datatype())),
            ffi::RSMPI_COMBINER_HVECTOR,
            (2, 1, 1),
            Box::new(|| Contents {
                ints: vec![3, 1],
                addrs: vec![12],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // count = 2 blocks; the displacements are the addresses.
            "hindexed",
            Box::new(|| {
                UserDatatype::heterogeneous_indexed(&[1, 2], &[16, 4], &i32::equivalent_datatype())
            }),
            ffi::RSMPI_COMBINER_HINDEXED,
            (2 + 1, 2, 1),
            Box::new(|| Contents {
                ints: vec![2, 1, 2],
                addrs: vec![16, 4],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // count = 2 blocks.
            "hindexed_block",
            Box::new(|| {
                UserDatatype::heterogeneous_indexed_block(2, &[20, 0], &i32::equivalent_datatype())
            }),
            ffi::RSMPI_COMBINER_HINDEXED_BLOCK,
            (2, 2, 1),
            Box::new(|| Contents {
                ints: vec![2, 2],
                addrs: vec![20, 0],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // The raw resized type, owned by a `UserDatatype` so that `Drop` frees it. Its oldtype is
            // `contiguous(2)`, derived and already freed by `raw_resized_contiguous2`.
            "resized",
            Box::new(|| {
                // SAFETY: a fresh, live, non-null handle that nothing else owns.
                unsafe { UserDatatype::from_raw(raw_resized_contiguous2()) }
            }),
            ffi::RSMPI_COMBINER_RESIZED,
            (0, 2, 1),
            Box::new(|| Contents {
                ints: vec![],
                addrs: vec![-4, 16],
                types: vec![Member::Derived(ffi::RSMPI_COMBINER_CONTIGUOUS)],
            }),
        ),
        (
            // `Probe` as `probe_datatype` builds it: count = 3 fields, each a block of 1; the
            // members are `i32`, a derived `contiguous(3)` of `i16` and `f64`.
            "struct",
            Box::new(probe_datatype),
            ffi::RSMPI_COMBINER_STRUCT,
            (3 + 1, 3, 3),
            Box::new(|| Contents {
                ints: vec![3, 1, 1, 1],
                addrs: vec![
                    offset_of!(Probe, a) as ffi::MPI_Aint,
                    offset_of!(Probe, b) as ffi::MPI_Aint,
                    offset_of!(Probe, c) as ffi::MPI_Aint,
                ],
                types: vec![
                    Member::Named(i32::equivalent_datatype().as_raw()),
                    Member::Derived(ffi::RSMPI_COMBINER_CONTIGUOUS),
                    Member::Named(f64::equivalent_datatype().as_raw()),
                ],
            }),
        ),
        (
            // ndims = 2: i = [ndims, sizes, subsizes, starts, order], 3 * ndims + 2 of them.
            "subarray",
            Box::new(|| {
                // SAFETY: a fresh, live, non-null handle that nothing else owns.
                unsafe { UserDatatype::from_raw(raw_subarray(ffi::RSMPI_ORDER_C())) }
            }),
            ffi::RSMPI_COMBINER_SUBARRAY,
            (3 * 2 + 2, 0, 1),
            Box::new(|| Contents {
                ints: [
                    &[2][..],
                    &SUBARRAY_SIZES,
                    &SUBARRAY_SUBSIZES,
                    &SUBARRAY_STARTS,
                    &[ffi::RSMPI_ORDER_C()],
                ]
                .concat(),
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
        (
            // ndims = 3: i = [size, rank, ndims, gsizes, distribs, dargs, psizes, order], 4 * ndims
            // + 4 of them, the distributions and arguments as passed. Fortran order here, so that
            // the table also passes both order values through `get_contents`.
            "darray",
            Box::new(|| {
                // SAFETY: a fresh, live, non-null handle that nothing else owns.
                unsafe {
                    UserDatatype::from_raw(raw_darray(
                        size,
                        rank,
                        DARRAY_DISTRIBS,
                        ffi::RSMPI_ORDER_FORTRAN(),
                    ))
                }
            }),
            ffi::RSMPI_COMBINER_DARRAY,
            (4 * 3 + 4, 0, 1),
            Box::new(|| Contents {
                ints: [
                    &[size, rank, 3][..],
                    &DARRAY_GSIZES,
                    &DARRAY_DISTRIBS.map(Distribution::accessor),
                    &[ffi::RSMPI_DISTRIBUTE_DFLT_DARG(); 3],
                    &darray_psizes(size),
                    &[ffi::RSMPI_ORDER_FORTRAN()],
                ]
                .concat(),
                addrs: vec![],
                types: vec![Member::Named(i32::equivalent_datatype().as_raw())],
            }),
        ),
    ];
    for (name, make, combiner, counts, contents) in &combiners {
        let datatype = make();
        let (found, ints, addrs, types) = type_envelope_of(datatype.as_raw());
        assert_eq!(found, combiner(), "{name}: combiner");
        assert_eq!((ints, addrs, types), *counts, "{name}: envelope counts");
        check_contents(datatype.as_raw(), &contents(), name);
    }
    // The accessors are pairwise distinct (the combiner of a predefined type included), so a row
    // that repeats another one's value cannot pass.
    let mut seen: Vec<(&str, c_int)> = vec![("named", ffi::RSMPI_COMBINER_NAMED())];
    seen.extend(
        combiners
            .iter()
            .map(|(name, _, accessor, ..)| (*name, accessor())),
    );
    assert_eq!(seen.len(), 13, "the named combiner and twelve constructors");
    for (i, (first, first_value)) in seen.iter().enumerate() {
        for (second, second_value) in &seen[i + 1..] {
            assert_ne!(
                first_value, second_value,
                "RSMPI_COMBINER accessors of {first} and {second} are equal"
            );
        }
    }

    // The array orders, and the three distributions, are values of one parameter each (the
    // `order` and `array_of_distribs` arguments), so each group is pairwise distinct. Open MPI
    // numbers `ORDER_C` and `DISTRIBUTE_BLOCK` alike (both 0), which never meet in one call.
    let orders = [ffi::RSMPI_ORDER_C(), ffi::RSMPI_ORDER_FORTRAN()];
    assert_ne!(orders[0], orders[1], "ORDER_C and ORDER_FORTRAN are equal");
    let distributions = DARRAY_DISTRIBS.map(Distribution::accessor);
    assert_ne!(
        distributions[0], distributions[1],
        "CYCLIC and BLOCK are equal"
    );
    assert_ne!(
        distributions[0], distributions[2],
        "CYCLIC and NONE are equal"
    );
    assert_ne!(
        distributions[1], distributions[2],
        "BLOCK and NONE are equal"
    );
    assert!(
        !distributions.contains(&ffi::RSMPI_DISTRIBUTE_DFLT_DARG()),
        "DFLT_DARG is a distribution"
    );

    // A struct whose member is a derived type: the vector of the first layout. Section 5.1.13: the
    // datatypes returned for derived inputs are "new datatype objects ... freed with
    // MPI_TYPE_FREE" (a library may count a reference instead; either way the member decodes as
    // a vector and the original is untouched when the returned one is freed). The members are the
    // vector (extent 40, see `layouts`) at byte 0 and two `i32` at byte 40.
    {
        let member = UserDatatype::vector(3, 2, 4, &int);
        let nested = UserDatatype::structured(
            &[1, 2],
            &[0, 40],
            &[
                mpi::datatype::UncommittedDatatypeRef::from(&member),
                mpi::datatype::UncommittedDatatypeRef::from(i32::equivalent_datatype()),
            ],
        );
        check_contents(
            nested.as_raw(),
            &Contents {
                ints: vec![2, 1, 2],
                addrs: vec![0, 40],
                types: vec![
                    Member::Derived(ffi::RSMPI_COMBINER_VECTOR),
                    Member::Named(int_raw),
                ],
            },
            "struct with a vector member",
        );
        // The vector the struct was built from is still intact after the returned one was freed.
        assert_eq!(
            type_layout_of(member.as_raw(), "vector member"),
            (6 * elem, 0, ((3 - 1) * 4 + 2) * elem),
            "the member vector after freeing the returned datatype"
        );
    }

    // The pack family on the vector (MPI-4.1 section 5.2): the packed bytes are
    // implementation-defined, so only the round trip is checked, as 6 contiguous `i32`.
    let comm_raw = comm.as_raw();
    // This rank's own values at the vector's element indices, in type-map order.
    let own_values: Vec<i32> = vector_elements
        .iter()
        .map(|&index| source[index as usize])
        .collect();
    {
        let mut upper_bound: Count = -1;
        check(
            unsafe { ffi::MPI_Pack_size(1, vector.as_raw(), comm_raw, &mut upper_bound) },
            "MPI_Pack_size",
        );
        // MPI_PACK_SIZE "returns an upper bound on the increment in position" of one MPI_PACK.
        assert!(upper_bound > 0, "MPI_Pack_size is positive");
        let mut packed = vec![0u8; upper_bound as usize];
        let mut position: Count = 0;
        check(
            unsafe {
                ffi::MPI_Pack(
                    source.as_ptr() as *const c_void,
                    1,
                    vector.as_raw(),
                    packed.as_mut_ptr() as *mut c_void,
                    upper_bound,
                    &mut position,
                    comm_raw,
                )
            },
            "MPI_Pack",
        );
        assert!(
            position > 0 && position <= upper_bound,
            "pack position within the bound"
        );
        let mut unpacked = vec![-1i32; 6];
        let mut read: Count = 0;
        check(
            unsafe {
                ffi::MPI_Unpack(
                    packed.as_ptr() as *const c_void,
                    position,
                    &mut read,
                    unpacked.as_mut_ptr() as *mut c_void,
                    6,
                    int_raw,
                    comm_raw,
                )
            },
            "MPI_Unpack",
        );
        assert_eq!(unpacked, own_values, "MPI_Pack then MPI_Unpack as 6 i32");
    }
    // `external32` (MPI-4.1 section 14.5.2) is fixed: integers are two's complement big-endian,
    // and MPI_INT32_T takes 4 bytes (Table 14.2). Section 5.3: MPI_PACK_EXTERNAL "read/write[s]
    // data ... in the \"external32\" data format", and "the buffer will contain exactly the packed
    // data, without headers". So the 6 values give 24 bytes, equal to their big-endian encoding.
    {
        let datarep = CString::new("external32").expect("no interior NUL");
        let mut external_size: ffi::MPI_Aint = -1;
        check(
            unsafe {
                ffi::MPI_Pack_external_size(
                    datarep.as_ptr(),
                    1,
                    vector.as_raw(),
                    &mut external_size,
                )
            },
            "MPI_Pack_external_size",
        );
        assert_eq!(external_size as i64, 6 * 4, "external32 size of the vector");
        let mut packed = vec![0u8; external_size as usize];
        let mut position: ffi::MPI_Aint = 0;
        check(
            unsafe {
                ffi::MPI_Pack_external(
                    datarep.as_ptr(),
                    source.as_ptr() as *const c_void,
                    1,
                    vector.as_raw(),
                    packed.as_mut_ptr() as *mut c_void,
                    external_size,
                    &mut position,
                )
            },
            "MPI_Pack_external",
        );
        assert_eq!(position as i64, 6 * 4, "external32 position after the pack");
        let big_endian: Vec<u8> = own_values.iter().flat_map(|v| v.to_be_bytes()).collect();
        assert_eq!(
            packed, big_endian,
            "external32 bytes are the big-endian values"
        );
        let mut unpacked = vec![-1i32; 6];
        let mut read: ffi::MPI_Aint = 0;
        check(
            unsafe {
                ffi::MPI_Unpack_external(
                    datarep.as_ptr(),
                    packed.as_ptr() as *const c_void,
                    position,
                    &mut read,
                    unpacked.as_mut_ptr() as *mut c_void,
                    6,
                    int_raw,
                )
            },
            "MPI_Unpack_external",
        );
        assert_eq!(
            unpacked, own_values,
            "MPI_Unpack_external returns the values"
        );
    }
    // `layouts` and `vector` drop here: each `UserDatatype` calls `MPI_Type_free`.
}

/// A failing `MPI_Type_match_size` (an invalid type class) must not write its output. The call
/// has no communicator, so its error goes to the handler of `MPI_COMM_WORLD` or `MPI_COMM_SELF`:
/// both are set to `MPI_ERRORS_RETURN` for the call and restored afterwards. A library that does
/// not reject the type class is reported and skipped.
fn failed_match_leaves_the_output_alone(comm: &SimpleCommunicator) {
    const INVALID_CLASS: Count = 9999;
    // An error that belongs to no communicator is reported through the handler of
    // MPI_COMM_WORLD or MPI_COMM_SELF, depending on the library (MPI 4.x: MPI_COMM_SELF).
    // Set MPI_ERRORS_RETURN on both and restore what was found afterwards.
    let saved: Vec<(ffi::MPI_Comm, ffi::MPI_Errhandler)> =
        [ffi::RSMPI_COMM_WORLD(), ffi::RSMPI_COMM_SELF()]
            .into_iter()
            .map(|c| {
                let mut handler: ffi::MPI_Errhandler = 0;
                check(
                    unsafe { ffi::MPI_Comm_get_errhandler(c, &mut handler) },
                    "MPI_Comm_get_errhandler",
                );
                check(
                    unsafe { ffi::MPI_Comm_set_errhandler(c, ffi::RSMPI_ERRORS_RETURN()) },
                    "MPI_Comm_set_errhandler",
                );
                (c, handler)
            })
            .collect();
    // A recognisable value that is not a datatype handle of any family.
    let sentinel = ffi::RSMPI_DATATYPE_NULL();
    let mut datatype = sentinel;
    let rc = unsafe { ffi::MPI_Type_match_size(INVALID_CLASS, 4, &mut datatype) };
    for (c, mut handler) in saved {
        check(
            unsafe { ffi::MPI_Comm_set_errhandler(c, handler) },
            "MPI_Comm_set_errhandler (restore)",
        );
        check(
            unsafe { ffi::MPI_Errhandler_free(&mut handler) },
            "MPI_Errhandler_free",
        );
    }
    if rc == ffi::RSMPI_SUCCESS() {
        println!(
            "rank {}: type_match_size: failed match: NOT EXERCISED: an invalid type class was not rejected by this library",
            comm.rank()
        );
        return;
    }
    assert_eq!(
        datatype, sentinel,
        "a failed match leaves the output alone (rc {rc})"
    );
}

/// Reductions on the long-double types: `SUM` on `MPI_LONG_DOUBLE`, `MPI_C_LONG_DOUBLE_COMPLEX`
/// and `MPI_CXX_LONG_DOUBLE_COMPLEX`, and `MAXLOC`/`MINLOC` on `MPI_LONG_DOUBLE_INT`.
///
/// Rust has no `long double`, so the inputs are small integers encoded as bytes in the layout
/// of the target, and the result bytes are compared. Only the x86-64 layout (x87 80-bit extended
/// precision in a 16-byte slot, Unix ABI) is encoded; any other target reports `NOT EXERCISED`
/// rather than guess a layout.
#[cfg(all(target_arch = "x86_64", not(windows)))]
fn all_reduce_long_double(comm: &SimpleCommunicator) {
    /// An x87 extended-precision value in its 16-byte slot. Only the first 10 bytes carry the
    /// value (64-bit mantissa with the explicit integer bit, then sign and 15-bit exponent); the
    /// 6 padding bytes are unspecified in a result and are never compared.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct LongDouble([u8; 16]);

    impl LongDouble {
        /// The exactly representable value of `magnitude`, negated if `negative`.
        fn new(negative: bool, magnitude: u64) -> Self {
            let mut bytes = [0u8; 16];
            if magnitude != 0 {
                let leading = magnitude.leading_zeros();
                let mantissa = magnitude << leading;
                let exponent = 16383 + (63 - leading) as u16 | (negative as u16) << 15;
                bytes[..8].copy_from_slice(&mantissa.to_le_bytes());
                bytes[8..10].copy_from_slice(&exponent.to_le_bytes());
            }
            LongDouble(bytes)
        }

        fn significant(&self) -> &[u8] {
            &self.0[..10]
        }
    }

    /// `n` as an x87 value; `n` must be exact in 64 mantissa bits.
    fn encode(n: i128) -> LongDouble {
        let magnitude = n.unsigned_abs();
        assert!(magnitude < 1 << 64, "{n} is not exact in an x87 mantissa");
        LongDouble::new(n < 0, magnitude as u64)
    }

    /// `long double _Complex`: the real part, then the imaginary part.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Complex(LongDouble, LongDouble);

    /// `struct { long double value; int index; }` as `MPI_LONG_DOUBLE_INT` lays it out.
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct LongDoubleInt {
        value: LongDouble,
        index: c_int,
    }

    // Which handle this is, and the layout the bytes below assume, both as the library reports
    // them: the name (`MPI_Type_get_name`), the data size and the extent (the slot of one
    // element, with the padding). A swapped accessor fails the name, and every other
    // long-double-sized type also fails the size or the extent.
    let name_of = |datatype: ffi::MPI_Datatype| {
        let mut buffer = [0 as c_char; ffi::RSMPI_MAX_OBJECT_NAME];
        let mut length: c_int = -1;
        check(
            unsafe { ffi::MPI_Type_get_name(datatype, buffer.as_mut_ptr(), &mut length) },
            "MPI_Type_get_name",
        );
        unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_str()
            .unwrap_or("<not UTF-8>")
            .to_string()
    };
    let extent = |datatype: ffi::MPI_Datatype| {
        let (mut lb, mut extent): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
        check(
            unsafe { ffi::MPI_Type_get_extent(datatype, &mut lb, &mut extent) },
            "MPI_Type_get_extent",
        );
        assert_eq!(lb, 0, "lower bound");
        extent as usize
    };
    let layouts = [
        ("MPI_LONG_DOUBLE", ffi::RSMPI_LONG_DOUBLE(), 16, 16),
        (
            "MPI_C_LONG_DOUBLE_COMPLEX",
            ffi::RSMPI_C_LONG_DOUBLE_COMPLEX(),
            32,
            32,
        ),
        (
            "MPI_CXX_LONG_DOUBLE_COMPLEX",
            ffi::RSMPI_CXX_LONG_DOUBLE_COMPLEX(),
            32,
            32,
        ),
        // 16 + 4 bytes of data; the int sits at offset 16 and the extent is padded to 32.
        ("MPI_LONG_DOUBLE_INT", ffi::RSMPI_LONG_DOUBLE_INT(), 20, 32),
    ];
    for (name, datatype, size, expected_extent) in layouts {
        assert_eq!(name_of(datatype), name, "{name}: MPI_Type_get_name");
        let mut got: c_int = -1;
        check(
            unsafe { ffi::MPI_Type_size(datatype, &mut got) },
            "MPI_Type_size",
        );
        assert_eq!(got as usize, size, "{name}: MPI_Type_size");
        assert_eq!(extent(datatype), expected_extent, "{name}: extent");
    }
    assert_eq!(size_of::<LongDouble>(), 16);
    assert_eq!(size_of::<Complex>(), 32);
    assert_eq!(size_of::<LongDoubleInt>(), 32);

    let rank = comm.rank();
    // Expectations are computed in `i128`, with checked arithmetic. The x87 mantissa has 64
    // bits, so a sum is exact only below 2^64. The `SUM` inputs are `2^60 + rank`, whose sum is
    // `ranks * 2^60 + ranks * (ranks - 1) / 2`: below 2^64 for up to 15 ranks, and 16 ranks
    // already give 2^64 + 120. Above that bound the run says so and does not exercise this
    // scenario (CI runs 2 and 4 ranks).
    let ranks = comm.size() as i128;
    const BASE: i128 = 1 << 60;
    let rank_sum = ranks * (ranks - 1) / 2;
    // The sum of `count` inputs, if it is exact in the mantissa: the one place of the formula,
    // used by the bound check below and by the every-count loop.
    let exact_sum = |count: i128| -> Option<i128> {
        BASE.checked_mul(count)
            .and_then(|t| t.checked_add(count * (count - 1) / 2))
            .filter(|&t| t < 1 << 64)
    };
    if exact_sum(ranks).is_none() {
        if rank == 0 {
            println!(
                "rank 0: all_reduce_long_double: NOT EXERCISED: the sum of {ranks} ranks of 2^60 + rank \
                 is not exact in a 64-bit x87 mantissa (the bound is 15 ranks)"
            );
        }
        return;
    }
    let sum = ffi::RSMPI_SUM();

    // The 10 significant bytes of the sum of `inputs` if the 16 bytes were another 16-byte
    // layout: a pair of `f64` (`MPI_C_DOUBLE_COMPLEX`), an `i128`, or an IEEE binary128 (whose
    // sum is the `i128` sum here: the 6 padding bytes are zero, so every input is a subnormal).
    // The values below are chosen so that none of them gives the x87 bytes, so that the SUM
    // would fail under a swapped accessor of such a layout, not only under a swapped name. The
    // `assert_ne` loop below asserts it for every rank count from 2 to the bound, in this run:
    // it is arithmetic on encoded values and needs no launched ranks.
    let other_layouts = |inputs: &[LongDouble]| -> [[u8; 10]; 2] {
        let (mut lo, mut hi, mut int) = (0f64, 0f64, 0u128);
        for v in inputs {
            lo += f64::from_le_bytes(v.0[..8].try_into().unwrap_or_default());
            hi += f64::from_le_bytes(v.0[8..].try_into().unwrap_or_default());
            int = int.wrapping_add(u128::from_le_bytes(v.0));
        }
        let mut pair = [0u8; 16];
        pair[..8].copy_from_slice(&lo.to_le_bytes());
        pair[8..].copy_from_slice(&hi.to_le_bytes());
        let mut first = [0u8; 10];
        first.copy_from_slice(&pair[..10]);
        let mut second = [0u8; 10];
        second.copy_from_slice(&int.to_le_bytes()[..10]);
        [first, second]
    };

    // SUM: `2^60 + rank` needs 61 mantissa bits, so a reduction that went through `f64` (53
    // bits) would lose the rank; the sum is not a power of two.
    let bound = (2..)
        .take_while(|&n: &i128| exact_sum(n).is_some())
        .last()
        .unwrap_or(1);
    for count in 2..=bound {
        let inputs: Vec<LongDouble> = (0..count).map(|r| encode(BASE + r)).collect();
        let x87_sum = encode(exact_sum(count).unwrap_or_default());
        for other in other_layouts(&inputs) {
            assert_ne!(
                other,
                x87_sum.significant(),
                "long double sum, {count} ranks: the inputs do not tell x87 from another 16-byte layout"
            );
        }
    }
    let expected = encode(exact_sum(ranks).unwrap_or_default());
    let got = raw_all_reduce(
        comm,
        encode(BASE + rank as i128),
        ffi::RSMPI_LONG_DOUBLE(),
        sum,
    );
    assert_eq!(got.significant(), expected.significant(), "long double sum");

    // Complex SUM, with a negative imaginary part: real `2^60 + rank`, imaginary
    // `-(3 * rank + 1)`.
    let mine = Complex(encode(BASE + rank as i128), encode(-(3 * rank as i128 + 1)));
    let expected = Complex(
        encode(exact_sum(ranks).unwrap_or_default()),
        encode(-(3 * rank_sum + ranks)),
    );
    for (name, datatype) in [
        ("c long double complex", ffi::RSMPI_C_LONG_DOUBLE_COMPLEX()),
        (
            "cxx long double complex",
            ffi::RSMPI_CXX_LONG_DOUBLE_COMPLEX(),
        ),
    ] {
        let got = raw_all_reduce(comm, mine, datatype, sum);
        assert_eq!(
            got.0.significant(),
            expected.0.significant(),
            "{name}: real part"
        );
        assert_eq!(
            got.1.significant(),
            expected.1.significant(),
            "{name}: imaginary part"
        );
    }

    // MAXLOC and MINLOC. The values `(k << 40) + 1` are exact in every format; they are for
    // ties (the smaller index must win), signs and ordering, not for precision.
    // Set 0: 3, 9, 9, 1 (tie for the maximum at 4 ranks; 3, 9 at 2 ranks).
    // Set 1: 2, 5, 2, 5 (ties for both extremes at 4 ranks; 2, 5 at 2 ranks).
    // Set 2: -3, -9, -9, -1 (negative values: the sign sits at bit 79 of the 80-bit value, so
    // an integer reading of the bytes would order them the other way; a tie at ranks 1 and 2).
    let table: [[i128; 4]; 3] = [[3, 9, 9, 1], [2, 5, 2, 5], [-3, -9, -9, -1]];
    for (set, row) in table.iter().enumerate() {
        let n = comm.size() as usize;
        let value = |r: usize| (row[r % 4] << 40) + 1;
        // The expected pair: the first (smallest index) of the extreme values.
        let mut max = 0;
        let mut min = 0;
        for r in 1..n {
            if value(r) > value(max) {
                max = r;
            }
            if value(r) < value(min) {
                min = r;
            }
        }
        assert_ne!(
            max, min,
            "long double int set {set}: inputs do not tell max from min"
        );
        let mine = LongDoubleInt {
            value: encode(value(rank as usize)),
            index: 100 + rank,
        };
        for (name, op, at) in [
            ("maxloc", ffi::RSMPI_MAXLOC(), max),
            ("minloc", ffi::RSMPI_MINLOC(), min),
        ] {
            let got = raw_all_reduce(comm, mine, ffi::RSMPI_LONG_DOUBLE_INT(), op);
            assert_eq!(
                got.value.significant(),
                encode(value(at)).significant(),
                "long double int set {set}: {name} value"
            );
            assert_eq!(
                got.index,
                100 + at as c_int,
                "long double int set {set}: {name} index"
            );
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", not(windows))))]
fn all_reduce_long_double(comm: &SimpleCommunicator) {
    if comm.rank() == 0 {
        println!(
            "rank 0: all_reduce_long_double: NOT EXERCISED: long double layout of this target is not encoded"
        );
    }
}

/// What rank `r` contributes at index `j` in `nonblocking_collectives`: `1000 * (r + 1) + j`.
/// Computed in `i64` and narrowed with a check, so an expectation that does not fit fails here
/// and never wraps.
fn contribution(r: i32, j: i32) -> i32 {
    let wide = 1000 * (i64::from(r) + 1) + i64::from(j);
    i32::try_from(wide).expect("a contribution fits in i32")
}

/// The sum of `contribution(q, j)` over the ranks `q` in `ranks`, in `i64`, narrowed with a check.
fn contribution_sum(ranks: std::ops::Range<i32>, j: i32) -> i32 {
    let wide: i64 = ranks.map(|q| i64::from(contribution(q, j))).sum();
    i32::try_from(wide).expect("a sum of contributions fits in i32")
}

/// The exclusive prefix sums of `counts`: the displacements of consecutive blocks.
fn prefix_displs(counts: &[Count]) -> Vec<Count> {
    counts
        .iter()
        .scan(0, |acc, &c| {
            let d = *acc;
            *acc += c;
            Some(d)
        })
        .collect()
}

/// Runs a raw nonblocking call that writes its request, and returns that request. The request
/// starts as `MPI_REQUEST_NULL`, so a call that leaves it so did not write the out-handle.
fn start_request(
    what: &str,
    call: impl FnOnce(*mut ffi::MPI_Request) -> c_int,
) -> ffi::MPI_Request {
    let mut request = ffi::RSMPI_REQUEST_NULL();
    check(call(&mut request), what);
    assert_ne!(
        request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: the request was written"
    );
    request
}

/// `MPI_Wait` on a raw request, with the status ignored (a collective request has no
/// `MPI_SOURCE` or `MPI_TAG`; MPI-4.1 section 6.12), and the request is `MPI_REQUEST_NULL`
/// afterwards (MPI-4.1 section 3.7.3).
fn complete_request(what: &str, request: &mut ffi::MPI_Request) {
    check(
        unsafe { ffi::MPI_Wait(request, ffi::RSMPI_STATUS_IGNORE()) },
        &format!("MPI_Wait of {what}"),
    );
    assert_eq!(
        *request,
        ffi::RSMPI_REQUEST_NULL(),
        "{what}: the request is MPI_REQUEST_NULL after MPI_Wait"
    );
}

/// The nonblocking collectives (`MPI_Ibarrier` ... `MPI_Iexscan`, `MPI_Ireduce_scatter`, the
/// four `MPI_Ineighbor_*` forms without `w`) and `MPI_Comm_idup`, all of which write a request.
///
/// Rank `r` contributes `contribution(r, j) = 1000 * (r + 1) + j` at index `j`, so a wrong
/// root, a swapped displacement, a wrong count or a stale buffer changes a value; variable
/// counts are `r + 1` per rank. The safe `immediate_*` methods are used where they exist; the
/// raw `ffi` calls are `MPI_Ireduce_scatter`, the neighbour forms, the in-place `MPI_Iallreduce`,
/// the two outstanding requests and `MPI_Comm_idup`. No step asserts progress, overlap or
/// timing, and every request is completed by `MPI_Wait` before its buffers are read. All ranks
/// start and complete the requests in the same order (MPI-4.1 section 6.12). No request is made
/// to fail.
fn nonblocking_collectives(comm: &SimpleCommunicator) {
    let size = comm.size();
    let rank = comm.rank();
    // The largest index below is that of Ialltoallv, 376 at 16 ranks, so no index reaches the
    // 1000 that separates the values of neighbouring ranks.
    assert!(
        (1..=16).contains(&size),
        "nonblocking_collectives: 1 to 16 ranks"
    );
    let n = size as usize;
    let root = size - 1;
    let int = ffi::RSMPI_INT();
    let sum = ffi::RSMPI_SUM();
    let pair = [contribution(rank, 0), contribution(rank, 1)];
    let var_counts: Vec<Count> = (0..size).map(|q| q + 1).collect();
    let var_displs = prefix_displs(&var_counts);
    let var_total = var_counts.iter().sum::<Count>() as usize;
    let var_send: Vec<i32> = (0..=rank).map(|j| contribution(rank, j)).collect();

    // Ibarrier (safe API).
    comm.immediate_barrier().wait_without_status();

    // Ibcast from the last rank, not rank 0 (safe API).
    let mut bcast = if rank == root {
        vec![
            contribution(root, 0),
            contribution(root, 1),
            contribution(root, 2),
        ]
    } else {
        vec![-1; 3]
    };
    mpi::request::scope(|scope| {
        comm.process_at_rank(root)
            .immediate_broadcast_into(scope, &mut bcast[..])
            .wait_without_status();
    });
    assert_eq!(
        bcast,
        [
            contribution(root, 0),
            contribution(root, 1),
            contribution(root, 2)
        ],
        "Ibcast from the last rank"
    );

    // Igather to the last rank (safe API).
    let mut gathered = vec![-1; 2 * n];
    mpi::request::scope(|scope| {
        let process = comm.process_at_rank(root);
        if rank == root {
            process
                .immediate_gather_into_root(scope, &pair[..], &mut gathered[..])
                .wait_without_status();
        } else {
            process
                .immediate_gather_into(scope, &pair[..])
                .wait_without_status();
        }
    });
    if rank == root {
        let expected: Vec<i32> = (0..size)
            .flat_map(|q| [contribution(q, 0), contribution(q, 1)])
            .collect();
        assert_eq!(gathered, expected, "Igather");
    }

    // Igatherv to the last rank: counts `r + 1`, displacements not uniform (safe API).
    let mut gathered = vec![-1; var_total];
    {
        let mut part = PartitionMut::new(&mut gathered[..], &var_counts[..], &var_displs[..]);
        mpi::request::scope(|scope| {
            let process = comm.process_at_rank(root);
            if rank == root {
                process
                    .immediate_gather_varcount_into_root(scope, &var_send[..], &mut part)
                    .wait_without_status();
            } else {
                process
                    .immediate_gather_varcount_into(scope, &var_send[..])
                    .wait_without_status();
            }
        });
    }
    if rank == root {
        let expected: Vec<i32> = (0..size)
            .flat_map(|q| (0..=q).map(move |j| contribution(q, j)))
            .collect();
        assert_eq!(gathered, expected, "Igatherv");
    }

    // Iscatter from the last rank: the root's value at flat index `2 * q + j` goes to rank `q`.
    let scatter_send: Vec<i32> = (0..2 * size).map(|i| contribution(root, i)).collect();
    let mut scattered = [-1; 2];
    mpi::request::scope(|scope| {
        let process = comm.process_at_rank(root);
        if rank == root {
            process
                .immediate_scatter_into_root(scope, &scatter_send[..], &mut scattered[..])
                .wait_without_status();
        } else {
            process
                .immediate_scatter_into(scope, &mut scattered[..])
                .wait_without_status();
        }
    });
    assert_eq!(
        scattered,
        [
            contribution(root, 2 * rank),
            contribution(root, 2 * rank + 1)
        ],
        "Iscatter"
    );

    // Iscatterv from the last rank: rank `q` receives `q + 1` values from displacement
    // `q * (q + 1) / 2`.
    let scatterv_send: Vec<i32> = (0..var_total as i32)
        .map(|i| contribution(root, i))
        .collect();
    let scatterv_part = Partition::new(&scatterv_send[..], &var_counts[..], &var_displs[..]);
    let mut scattered = vec![-1; rank as usize + 1];
    mpi::request::scope(|scope| {
        let process = comm.process_at_rank(root);
        if rank == root {
            process
                .immediate_scatter_varcount_into_root(scope, &scatterv_part, &mut scattered[..])
                .wait_without_status();
        } else {
            process
                .immediate_scatter_varcount_into(scope, &mut scattered[..])
                .wait_without_status();
        }
    });
    let expected: Vec<i32> = (0..=rank)
        .map(|j| contribution(root, var_displs[rank as usize] + j))
        .collect();
    assert_eq!(scattered, expected, "Iscatterv");

    // Iallgather and Iallgatherv (safe API).
    let mut recv = vec![-1; 2 * n];
    mpi::request::scope(|scope| {
        comm.immediate_all_gather_into(scope, &pair[..], &mut recv[..])
            .wait_without_status();
    });
    let expected: Vec<i32> = (0..size)
        .flat_map(|q| [contribution(q, 0), contribution(q, 1)])
        .collect();
    assert_eq!(recv, expected, "Iallgather");
    let mut recv = vec![-1; var_total];
    {
        let mut part = PartitionMut::new(&mut recv[..], &var_counts[..], &var_displs[..]);
        mpi::request::scope(|scope| {
            comm.immediate_all_gather_varcount_into(scope, &var_send[..], &mut part)
                .wait_without_status();
        });
    }
    let expected: Vec<i32> = (0..size)
        .flat_map(|q| (0..=q).map(move |j| contribution(q, j)))
        .collect();
    assert_eq!(recv, expected, "Iallgatherv");

    // Ialltoall: rank `r` sends flat index `2 * p + j` to rank `p`.
    let send: Vec<i32> = (0..2 * size).map(|i| contribution(rank, i)).collect();
    let mut recv = vec![-1; 2 * n];
    mpi::request::scope(|scope| {
        comm.immediate_all_to_all_into(scope, &send[..], &mut recv[..])
            .wait_without_status();
    });
    let expected: Vec<i32> = (0..size)
        .flat_map(|q| [contribution(q, 2 * rank), contribution(q, 2 * rank + 1)])
        .collect();
    assert_eq!(recv, expected, "Ialltoall");

    // Ialltoallv: `(r + 1) + p` values from rank `r` to rank `p`, at the displacements of the
    // prefix sums on each side.
    let count = |from: i32, to: i32| (from + 1) + to;
    let send_counts: Vec<Count> = (0..size).map(|p| count(rank, p)).collect();
    let send_displs = prefix_displs(&send_counts);
    let send: Vec<i32> = (0..send_counts.iter().sum::<Count>())
        .map(|i| contribution(rank, i))
        .collect();
    let recv_counts: Vec<Count> = (0..size).map(|q| count(q, rank)).collect();
    let recv_displs = prefix_displs(&recv_counts);
    let mut recv = vec![-1; recv_counts.iter().sum::<Count>() as usize];
    {
        let send_part = Partition::new(&send[..], &send_counts[..], &send_displs[..]);
        let mut recv_part = PartitionMut::new(&mut recv[..], &recv_counts[..], &recv_displs[..]);
        mpi::request::scope(|scope| {
            comm.immediate_all_to_all_varcount_into(scope, &send_part, &mut recv_part)
                .wait_without_status();
        });
    }
    // What `q` sent to this rank starts at `q`'s displacement for this rank: the sum of
    // `count(q, p)` over `p < rank`.
    let expected: Vec<i32> = (0..size)
        .flat_map(|q| {
            let start: i32 = (0..rank).map(|p| count(q, p)).sum();
            (0..count(q, rank)).map(move |k| contribution(q, start + k))
        })
        .collect();
    assert_eq!(recv, expected, "Ialltoallv");

    // Iallreduce(SUM) (safe API) and Iallreduce with MPI_IN_PLACE (raw).
    let expected = [contribution_sum(0..size, 0), contribution_sum(0..size, 1)];
    let mut recv = [-1; 2];
    mpi::request::scope(|scope| {
        comm.immediate_all_reduce_into(scope, &pair[..], &mut recv[..], SystemOperation::sum())
            .wait_without_status();
    });
    assert_eq!(recv, expected, "Iallreduce");
    let mut buf = pair;
    let mut request = start_request("MPI_Iallreduce in place", |request| unsafe {
        ffi::MPI_Iallreduce(
            ffi::RSMPI_IN_PLACE(),
            buf.as_mut_ptr().cast(),
            2,
            int,
            sum,
            comm.as_raw(),
            request,
        )
    });
    complete_request("Iallreduce in place", &mut request);
    assert_eq!(buf, expected, "Iallreduce in place");

    // Ireduce(MAX) to the last rank: its result is the last rank's contribution (safe API).
    let mut reduced = [-1; 2];
    mpi::request::scope(|scope| {
        let process = comm.process_at_rank(root);
        if rank == root {
            process
                .immediate_reduce_into_root(
                    scope,
                    &pair[..],
                    &mut reduced[..],
                    SystemOperation::max(),
                )
                .wait_without_status();
        } else {
            process
                .immediate_reduce_into(scope, &pair[..], SystemOperation::max())
                .wait_without_status();
        }
    });
    if rank == root {
        assert_eq!(
            reduced,
            [contribution(root, 0), contribution(root, 1)],
            "Ireduce(MAX)"
        );
    }

    // Iscan(SUM) and Iexscan(SUM) (safe API). Rank 0's result of the exclusive scan is
    // undefined (MPI-4.1 section 6.11.2) and is not checked.
    let mut scanned = [-1; 2];
    mpi::request::scope(|scope| {
        comm.immediate_scan_into(scope, &pair[..], &mut scanned[..], SystemOperation::sum())
            .wait_without_status();
    });
    assert_eq!(
        scanned,
        [
            contribution_sum(0..rank + 1, 0),
            contribution_sum(0..rank + 1, 1)
        ],
        "Iscan(SUM)"
    );
    let mut scanned = [-1; 2];
    mpi::request::scope(|scope| {
        comm.immediate_exclusive_scan_into(
            scope,
            &pair[..],
            &mut scanned[..],
            SystemOperation::sum(),
        )
        .wait_without_status();
    });
    if rank > 0 {
        assert_eq!(
            scanned,
            [contribution_sum(0..rank, 0), contribution_sum(0..rank, 1)],
            "Iexscan(SUM)"
        );
    }

    // Ireduce_scatter_block(SUM): rank `p` gets the sum over ranks of indices `2 * p + j`.
    let send: Vec<i32> = (0..2 * size).map(|i| contribution(rank, i)).collect();
    let mut recv = [-1; 2];
    mpi::request::scope(|scope| {
        comm.immediate_reduce_scatter_block_into(
            scope,
            &send[..],
            &mut recv[..],
            SystemOperation::sum(),
        )
        .wait_without_status();
    });
    assert_eq!(
        recv,
        [
            contribution_sum(0..size, 2 * rank),
            contribution_sum(0..size, 2 * rank + 1)
        ],
        "Ireduce_scatter_block(SUM)"
    );

    // Ireduce_scatter(SUM) (raw; no safe method): `recvcounts[r] = r + 1`.
    let send: Vec<i32> = (0..var_total as i32)
        .map(|i| contribution(rank, i))
        .collect();
    let mut recv = vec![-1; rank as usize + 1];
    let mut request = start_request("MPI_Ireduce_scatter", |request| unsafe {
        ffi::MPI_Ireduce_scatter(
            send.as_ptr().cast(),
            recv.as_mut_ptr().cast(),
            var_counts.as_ptr(),
            int,
            sum,
            comm.as_raw(),
            request,
        )
    });
    complete_request("Ireduce_scatter", &mut request);
    let expected: Vec<i32> = (0..=rank)
        .map(|k| contribution_sum(0..size, var_displs[rank as usize] + k))
        .collect();
    assert_eq!(recv, expected, "Ireduce_scatter(SUM)");

    // The neighbour forms (raw), on a ring from MPI_Dist_graph_create_adjacent: one source and
    // one destination per rank (at 2 ranks they are the same rank).
    let prev = (rank + size - 1) % size;
    let next = (rank + 1) % size;
    let mut graph = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            ffi::MPI_Dist_graph_create_adjacent(
                comm.as_raw(),
                1,
                &prev,
                ffi::RSMPI_UNWEIGHTED(),
                1,
                &next,
                ffi::RSMPI_UNWEIGHTED(),
                ffi::RSMPI_INFO_NULL(),
                0,
                &mut graph,
            )
        },
        "MPI_Dist_graph_create_adjacent",
    );
    assert_ne!(graph, ffi::RSMPI_COMM_NULL(), "a ring communicator");

    // Ineighbor_allgather: the one source's pair arrives.
    let mut recv = [-1; 2];
    let mut request = start_request("MPI_Ineighbor_allgather", |request| unsafe {
        ffi::MPI_Ineighbor_allgather(
            pair.as_ptr().cast(),
            2,
            int,
            recv.as_mut_ptr().cast(),
            2,
            int,
            graph,
            request,
        )
    });
    complete_request("Ineighbor_allgather", &mut request);
    assert_eq!(
        recv,
        [contribution(prev, 0), contribution(prev, 1)],
        "Ineighbor_allgather"
    );

    // Ineighbor_allgatherv: the source sends `prev + 1` values, received at displacement 2
    // (the two entries before it stay untouched).
    let recv_counts = [prev + 1];
    let recv_displs = [2];
    let mut recv = vec![-1; 2 + prev as usize + 1];
    let mut request = start_request("MPI_Ineighbor_allgatherv", |request| unsafe {
        ffi::MPI_Ineighbor_allgatherv(
            var_send.as_ptr().cast(),
            rank + 1,
            int,
            recv.as_mut_ptr().cast(),
            recv_counts.as_ptr(),
            recv_displs.as_ptr(),
            int,
            graph,
            request,
        )
    });
    complete_request("Ineighbor_allgatherv", &mut request);
    let mut expected = vec![-1, -1];
    expected.extend((0..=prev).map(|j| contribution(prev, j)));
    assert_eq!(recv, expected, "Ineighbor_allgatherv");

    // Ineighbor_alltoall: the one destination gets the pair, shifted by 10 so that the values
    // differ from the allgather's.
    let send = [contribution(rank, 10), contribution(rank, 11)];
    let mut recv = [-1; 2];
    let mut request = start_request("MPI_Ineighbor_alltoall", |request| unsafe {
        ffi::MPI_Ineighbor_alltoall(
            send.as_ptr().cast(),
            2,
            int,
            recv.as_mut_ptr().cast(),
            2,
            int,
            graph,
            request,
        )
    });
    complete_request("Ineighbor_alltoall", &mut request);
    assert_eq!(
        recv,
        [contribution(prev, 10), contribution(prev, 11)],
        "Ineighbor_alltoall"
    );

    // Ineighbor_alltoallv: `rank + 2` values sent from displacement 1, `prev + 2` values
    // received at displacement 3; the entries outside those blocks stay untouched.
    let mut send = vec![-1; 1 + rank as usize + 2];
    for j in 0..rank + 2 {
        send[1 + j as usize] = contribution(rank, j);
    }
    let (send_counts, send_displs) = ([rank + 2], [1]);
    let (recv_counts, recv_displs) = ([prev + 2], [3]);
    let mut recv = vec![-1; 3 + prev as usize + 2];
    let mut request = start_request("MPI_Ineighbor_alltoallv", |request| unsafe {
        ffi::MPI_Ineighbor_alltoallv(
            send.as_ptr().cast(),
            send_counts.as_ptr(),
            send_displs.as_ptr(),
            int,
            recv.as_mut_ptr().cast(),
            recv_counts.as_ptr(),
            recv_displs.as_ptr(),
            int,
            graph,
            request,
        )
    });
    complete_request("Ineighbor_alltoallv", &mut request);
    let mut expected = vec![-1; 3];
    expected.extend((0..prev + 2).map(|j| contribution(prev, j)));
    assert_eq!(recv, expected, "Ineighbor_alltoallv");
    check(unsafe { ffi::MPI_Comm_free(&mut graph) }, "MPI_Comm_free");
    assert_eq!(graph, ffi::RSMPI_COMM_NULL(), "the ring is freed");

    // Two outstanding requests, completed in the opposite order: both handles are distinct and
    // each was copied to its own variable.
    let mut sums = [-1; 2];
    let mut announced = if rank == root {
        vec![contribution(root, 50), contribution(root, 51)]
    } else {
        vec![-1; 2]
    };
    let mut sum_request = start_request("MPI_Iallreduce", |request| unsafe {
        ffi::MPI_Iallreduce(
            pair.as_ptr().cast(),
            sums.as_mut_ptr().cast(),
            2,
            int,
            sum,
            comm.as_raw(),
            request,
        )
    });
    let mut bcast_request = start_request("MPI_Ibcast", |request| unsafe {
        ffi::MPI_Ibcast(
            announced.as_mut_ptr().cast(),
            2,
            int,
            root,
            comm.as_raw(),
            request,
        )
    });
    assert_ne!(sum_request, bcast_request, "two distinct requests");
    complete_request("the second request (Ibcast)", &mut bcast_request);
    assert_eq!(
        announced,
        [contribution(root, 50), contribution(root, 51)],
        "Ibcast completed first"
    );
    complete_request("the first request (Iallreduce)", &mut sum_request);
    assert_eq!(
        sums,
        [contribution_sum(0..size, 0), contribution_sum(0..size, 1)],
        "Iallreduce completed second"
    );

    // MPI_Ibarrier through the raw call: the request is MPI_REQUEST_NULL after MPI_Wait
    // (checked by `complete_request`).
    let mut request = start_request("MPI_Ibarrier", |request| unsafe {
        ffi::MPI_Ibarrier(comm.as_raw(), request)
    });
    complete_request("Ibarrier", &mut request);

    // MPI_Comm_idup: the new communicator is not touched before MPI_Wait (MPI-4.1 section
    // 7.4.2); afterwards it is congruent to the old one and collectives run on it.
    let mut duplicate = ffi::RSMPI_COMM_NULL();
    let mut request = start_request("MPI_Comm_idup", |request| unsafe {
        ffi::MPI_Comm_idup(comm.as_raw(), &mut duplicate, request)
    });
    complete_request("Comm_idup", &mut request);
    assert_ne!(
        duplicate,
        ffi::RSMPI_COMM_NULL(),
        "Comm_idup wrote a communicator"
    );
    let mut relation = -1;
    check(
        unsafe { ffi::MPI_Comm_compare(comm.as_raw(), duplicate, &mut relation) },
        "MPI_Comm_compare",
    );
    assert_eq!(
        relation,
        ffi::RSMPI_CONGRUENT(),
        "the duplicate is congruent"
    );
    let mut total = -1;
    check(
        unsafe {
            ffi::MPI_Allreduce(
                (&pair[0] as *const i32).cast(),
                (&mut total as *mut i32).cast(),
                1,
                int,
                sum,
                duplicate,
            )
        },
        "MPI_Allreduce on the duplicate",
    );
    assert_eq!(
        total,
        contribution_sum(0..size, 0),
        "an Allreduce over the duplicate"
    );
    check(
        unsafe { ffi::MPI_Comm_free(&mut duplicate) },
        "MPI_Comm_free of the duplicate",
    );
    assert_eq!(duplicate, ffi::RSMPI_COMM_NULL(), "the duplicate is freed");
}

/// `CartesianCommunicator::coordinates_to_rank` of the safe layer on a grid with a non-periodic
/// dimension 0 and a periodic dimension 1 (MPI-4.1 8.5.5, `MPI_Cart_rank`: coordinates are
/// `0 <= coords(i) < dims(i)`; a periodic dimension wraps any other value, out-of-range
/// coordinates are erroneous for a non-periodic one). The dimensions come from `MPI_Dims_create`
/// (`[2, 1]` at `-n 2`, `[2, 2]` at `-n 4`), so dimension 0 always has at least two coordinates
/// and the corners with coordinate 0 and `dims[i] - 1` are both in the grid. Every coordinate of
/// the grid is converted to a rank and back, on every rank. The check of the safe layer used to
/// reject coordinate 0 of a non-periodic dimension and let `dims[i]` through to MPI.
fn cartesian_coords(comm: &SimpleCommunicator) {
    let size = comm.size();
    assert!(size >= 2, "the scenario needs at least two ranks");
    let mut dims = [0 as Count; 2];
    check(
        unsafe { ffi::MPI_Dims_create(size, 2, dims.as_mut_ptr()) },
        "MPI_Dims_create",
    );
    let cart = comm
        .create_cartesian_communicator(&dims, &[false, true], false)
        .expect("every rank is in the grid");
    let layout = cart.get_layout();
    assert_eq!(layout.dims, dims, "Cart_get dims");
    assert_eq!(layout.periods, [false, true], "Cart_get periods");
    assert!(
        dims[0] >= 2,
        "dimension 0 has coordinates 0 and dims[0] - 1"
    );

    // Every coordinate of the grid maps to a rank that maps back to the same coordinate; each
    // rank occurs once, so the map is onto 0..size.
    let mut seen = vec![false; size as usize];
    for c0 in 0..dims[0] {
        for c1 in 0..dims[1] {
            let rank = cart.coordinates_to_rank(&[c0, c1]);
            assert!(
                (0..size).contains(&rank),
                "Cart_rank of ({c0}, {c1}) is a rank of the communicator, got {rank}"
            );
            assert_eq!(
                cart.rank_to_coordinates(rank),
                [c0, c1],
                "Cart_coords inverts Cart_rank at ({c0}, {c1})"
            );
            assert!(!seen[rank as usize], "rank {rank} is taken twice");
            seen[rank as usize] = true;
        }
    }
    assert!(seen.iter().all(|&s| s), "every rank has a coordinate");

    // Every rank maps to coordinates inside the grid and back to itself.
    for rank in 0..size {
        let coords = cart.rank_to_coordinates(rank);
        assert!(
            (0..dims[0]).contains(&coords[0]) && (0..dims[1]).contains(&coords[1]),
            "coordinates {coords:?} of rank {rank} are inside the grid"
        );
        assert_eq!(
            cart.coordinates_to_rank(&coords),
            rank,
            "Cart_rank inverts Cart_coords at rank {rank}"
        );
    }

    // The periodic dimension 1 wraps coordinates outside 0..dims[1] (here -1 and dims[1], and
    // one more full turn each way).
    for c0 in 0..dims[0] {
        for c1 in [-1, dims[1], -dims[1] - 1, 2 * dims[1]] {
            let wrapped = c1.rem_euclid(dims[1]);
            assert_eq!(
                cart.coordinates_to_rank(&[c0, c1]),
                cart.coordinates_to_rank(&[c0, wrapped]),
                "the periodic coordinate {c1} wraps to {wrapped} (dims[1] = {})",
                dims[1]
            );
        }
    }

    // A coordinate outside 0..dims[0] of the non-periodic dimension is rejected before any MPI
    // call that could fail, so the panic leaves the library usable: the next call still works.
    for bad in [-1, dims[0]] {
        let outcome = catch_unwind(AssertUnwindSafe(|| cart.coordinates_to_rank(&[bad, 0])));
        assert!(
            outcome.is_err(),
            "the non-periodic coordinate {bad} is out of range and must panic"
        );
    }
    assert_eq!(
        cart.coordinates_to_rank(&layout.coords),
        cart.rank(),
        "MPI is usable after the caught panics"
    );
}

/// A communicator handle freed on drop, for the communicators of `w_collectives` that the safe
/// layer does not own (`MPI_Cart_create`, `MPI_Graph_create`, `MPI_Dist_graph_create_adjacent`,
/// `MPI_Intercomm_create`). The drop asserts that `MPI_Comm_free` succeeds and writes
/// `MPI_COMM_NULL`, except while unwinding.
struct OwnedComm(ffi::MPI_Comm);

impl OwnedComm {
    /// Wraps a handle a creation call wrote, after checking that it is not `MPI_COMM_NULL`.
    fn new(handle: ffi::MPI_Comm, what: &str) -> Self {
        assert_ne!(
            handle,
            ffi::RSMPI_COMM_NULL(),
            "{what} wrote a communicator"
        );
        OwnedComm(handle)
    }

    fn raw(&self) -> ffi::MPI_Comm {
        self.0
    }
}

impl Drop for OwnedComm {
    fn drop(&mut self) {
        let rc = unsafe { ffi::MPI_Comm_free(&mut self.0) };
        if !std::thread::panicking() {
            check(rc, "MPI_Comm_free");
            assert_eq!(self.0, ffi::RSMPI_COMM_NULL(), "Comm_free writes COMM_NULL");
        }
    }
}

/// The per-peer datatypes of `w_collectives`: even peers use two `MPI_INT32_T` (both ways), odd
/// peers use a vector of two `i32` with stride 2 on the send side (elements 0 and 2 of the
/// block) and stride 3 on the receive side (elements 0 and 3). The two layouts differ, so a
/// datatype array read with the wrong index or from the wrong array moves different elements.
struct WTypes {
    send_odd: mpi::datatype::UserDatatype,
    recv_odd: mpi::datatype::UserDatatype,
}

/// Elements of an `i32` block that the exchange with a peer moves, in order `k = 0, 1`.
const W_EVEN: [usize; 2] = [0, 1];
const W_SEND_ODD: [usize; 2] = [0, 2];
const W_RECV_ODD: [usize; 2] = [0, 3];
/// `i32` slots of the send and receive block of one peer: the blocks do not overlap.
const W_SEND_BLOCK: usize = 4;
const W_RECV_BLOCK: usize = 5;
/// Bytes before the first block of either buffer, so that the displacements are not 0.
const W_BASE_BYTES: usize = 4;
/// What every byte of the receive buffer holds before the call; no value is negative.
const W_SENTINEL: i32 = -1;
/// What the unsent slots of the send buffer hold.
const W_JUNK: i32 = -7;

impl WTypes {
    fn new() -> Self {
        let int = <i32 as Equivalence>::equivalent_datatype();
        WTypes {
            send_odd: mpi::datatype::UserDatatype::vector(2, 1, 2, &int),
            recv_odd: mpi::datatype::UserDatatype::vector(2, 1, 3, &int),
        }
    }

    /// Whether `peer` takes the vector types. `MPI_PROC_NULL` (negative) takes the plain ones.
    fn odd(peer: c_int) -> bool {
        peer >= 0 && peer % 2 == 1
    }

    /// The datatype handle and count for sending to `peer`.
    fn send(&self, peer: c_int) -> (usize, c_int) {
        if Self::odd(peer) {
            (self.send_odd.as_raw(), 1)
        } else {
            (ffi::RSMPI_INT32_T(), 2)
        }
    }

    /// The datatype handle and count for receiving from `peer`.
    fn recv(&self, peer: c_int) -> (usize, c_int) {
        if Self::odd(peer) {
            (self.recv_odd.as_raw(), 1)
        } else {
            (ffi::RSMPI_INT32_T(), 2)
        }
    }
}

/// The value rank `source` sends to rank `dest` as its `k`-th element. `size` is at most 99.
fn w_value(source: c_int, dest: c_int, k: usize) -> i32 {
    (source * 100 + dest) * 100 + k as i32
}

/// The arrays of one `MPI_Alltoallw`-style call of rank `me`, one slot per entry of `dests` (send)
/// and of `sources` (receive). A `MPI_PROC_NULL` entry is a slot with a nonzero count and a block
/// of its own: nothing may be sent from it or received into it.
struct WCall {
    sendbuf: Vec<i32>,
    recvbuf: Vec<i32>,
    sendcounts: Vec<c_int>,
    sdispls: Vec<ffi::MPI_Aint>,
    sendtypes: Vec<usize>,
    recvcounts: Vec<c_int>,
    rdispls: Vec<ffi::MPI_Aint>,
    recvtypes: Vec<usize>,
    /// `sdispls` and `rdispls` as the `int` arrays of `MPI_Alltoallw` and `MPI_Ialltoallw`. They
    /// are fields because a nonblocking call may read them until it completes.
    sdispls_i: Vec<c_int>,
    rdispls_i: Vec<c_int>,
    /// The receive buffer the call must leave: the sentinel, with the received elements in place.
    expected: Vec<i32>,
}

impl WCall {
    fn new(types: &WTypes, me: c_int, dests: &[c_int], sources: &[c_int]) -> Self {
        let mut sendbuf = vec![W_JUNK; W_BASE_BYTES / 4 + W_SEND_BLOCK * dests.len()];
        let mut sendcounts = Vec::new();
        let mut sdispls = Vec::new();
        let mut sendtypes = Vec::new();
        for (j, &d) in dests.iter().enumerate() {
            let first = W_BASE_BYTES / 4 + W_SEND_BLOCK * j;
            let at = if WTypes::odd(d) { W_SEND_ODD } else { W_EVEN };
            for (k, &e) in at.iter().enumerate() {
                sendbuf[first + e] = w_value(me, d, k);
            }
            let (handle, count) = types.send(d);
            sendcounts.push(count);
            sdispls.push((W_BASE_BYTES + 4 * W_SEND_BLOCK * j) as ffi::MPI_Aint);
            sendtypes.push(handle);
        }
        let mut recvcounts = Vec::new();
        let mut rdispls = Vec::new();
        let mut recvtypes = Vec::new();
        let mut expected = vec![W_SENTINEL; W_BASE_BYTES / 4 + W_RECV_BLOCK * sources.len()];
        for (j, &s) in sources.iter().enumerate() {
            let first = W_BASE_BYTES / 4 + W_RECV_BLOCK * j;
            if s >= 0 {
                let at = if WTypes::odd(s) { W_RECV_ODD } else { W_EVEN };
                for (k, &e) in at.iter().enumerate() {
                    expected[first + e] = w_value(s, me, k);
                }
            }
            let (handle, count) = types.recv(s);
            recvcounts.push(count);
            rdispls.push((W_BASE_BYTES + 4 * W_RECV_BLOCK * j) as ffi::MPI_Aint);
            recvtypes.push(handle);
        }
        let recvbuf = vec![W_SENTINEL; expected.len()];
        let sdispls_i = Self::int_displs(&sdispls);
        let rdispls_i = Self::int_displs(&rdispls);
        WCall {
            sendbuf,
            recvbuf,
            sendcounts,
            sdispls,
            sendtypes,
            recvcounts,
            rdispls,
            recvtypes,
            sdispls_i,
            rdispls_i,
            expected,
        }
    }

    /// The displacements as the `int` arrays of `MPI_Alltoallw`.
    fn int_displs(displs: &[ffi::MPI_Aint]) -> Vec<c_int> {
        displs.iter().map(|&d| d as c_int).collect()
    }

    /// `MPI_Alltoallw` on `comm`, with the send arguments as they are.
    fn alltoallw(&mut self, comm: ffi::MPI_Comm) {
        check(
            unsafe {
                ffi::MPI_Alltoallw(
                    self.sendbuf.as_ptr().cast(),
                    self.sendcounts.as_ptr(),
                    self.sdispls_i.as_ptr(),
                    self.sendtypes.as_ptr(),
                    self.recvbuf.as_mut_ptr().cast(),
                    self.recvcounts.as_ptr(),
                    self.rdispls_i.as_ptr(),
                    self.recvtypes.as_ptr(),
                    comm,
                )
            },
            "MPI_Alltoallw",
        );
    }

    /// `MPI_Neighbor_alltoallw` on `comm`.
    fn neighbor_alltoallw(&mut self, comm: ffi::MPI_Comm) {
        check(
            unsafe {
                ffi::MPI_Neighbor_alltoallw(
                    self.sendbuf.as_ptr().cast(),
                    self.sendcounts.as_ptr(),
                    self.sdispls.as_ptr(),
                    self.sendtypes.as_ptr(),
                    self.recvbuf.as_mut_ptr().cast(),
                    self.recvcounts.as_ptr(),
                    self.rdispls.as_ptr(),
                    self.recvtypes.as_ptr(),
                    comm,
                )
            },
            "MPI_Neighbor_alltoallw",
        );
    }

    /// `MPI_Ialltoallw` on `comm`, with the send arguments as they are. Returns the request, which
    /// is not `MPI_REQUEST_NULL`. The arrays and buffers of `self` must stay alive and unchanged
    /// until the request completes.
    fn ialltoallw(&mut self, comm: ffi::MPI_Comm) -> ffi::MPI_Request {
        let mut request = ffi::RSMPI_REQUEST_NULL();
        check(
            unsafe {
                ffi::MPI_Ialltoallw(
                    self.sendbuf.as_ptr().cast(),
                    self.sendcounts.as_ptr(),
                    self.sdispls_i.as_ptr(),
                    self.sendtypes.as_ptr(),
                    self.recvbuf.as_mut_ptr().cast(),
                    self.recvcounts.as_ptr(),
                    self.rdispls_i.as_ptr(),
                    self.recvtypes.as_ptr(),
                    comm,
                    &mut request,
                )
            },
            "MPI_Ialltoallw",
        );
        assert_ne!(
            request,
            ffi::RSMPI_REQUEST_NULL(),
            "MPI_Ialltoallw wrote a request"
        );
        request
    }

    /// `MPI_Ineighbor_alltoallw` on `comm`, as [`WCall::ialltoallw`].
    fn ineighbor_alltoallw(&mut self, comm: ffi::MPI_Comm) -> ffi::MPI_Request {
        let mut request = ffi::RSMPI_REQUEST_NULL();
        check(
            unsafe {
                ffi::MPI_Ineighbor_alltoallw(
                    self.sendbuf.as_ptr().cast(),
                    self.sendcounts.as_ptr(),
                    self.sdispls.as_ptr(),
                    self.sendtypes.as_ptr(),
                    self.recvbuf.as_mut_ptr().cast(),
                    self.recvcounts.as_ptr(),
                    self.rdispls.as_ptr(),
                    self.recvtypes.as_ptr(),
                    comm,
                    &mut request,
                )
            },
            "MPI_Ineighbor_alltoallw",
        );
        assert_ne!(
            request,
            ffi::RSMPI_REQUEST_NULL(),
            "MPI_Ineighbor_alltoallw wrote a request"
        );
        request
    }

    /// Every byte of the receive buffer: the received elements, and the sentinel everywhere else
    /// (the bytes before the first block, the gaps of a vector, the unused tail of each block and
    /// every block of a `MPI_PROC_NULL` slot).
    fn check_received(&self, what: &str) {
        assert_eq!(self.recvbuf, self.expected, "{what}");
    }
}

/// The call of rank `rank` for `MPI_IN_PLACE` over `peers` (6.8, p. 224): the receive buffer
/// starts with what rank `rank` sends to each peer, laid out as the receive side lays out what
/// arrives, and the result is the same as without `MPI_IN_PLACE`.
fn w_in_place_call(types: &WTypes, rank: c_int, peers: &[c_int]) -> WCall {
    let mut call = WCall::new(types, rank, peers, peers);
    for (j, &d) in peers.iter().enumerate() {
        let first = W_BASE_BYTES / 4 + W_RECV_BLOCK * j;
        let at = if WTypes::odd(d) { W_RECV_ODD } else { W_EVEN };
        for (k, &e) in at.iter().enumerate() {
            call.recvbuf[first + e] = w_value(rank, d, k);
        }
    }
    call
}

/// What a call under `MPI_IN_PLACE` passes for the ignored send arguments: `sendtypes` holds a
/// value that is no handle in any family, and the counts and displacements are -1, so a call
/// that read them would fail or panic. Returns `(sendtypes, counts_and_displacements)`.
fn w_ignored(n: usize) -> (Vec<usize>, Vec<c_int>) {
    (vec![usize::MAX; n], vec![-1 as c_int; n])
}

/// A topology communicator of `w_collectives` with the neighbour lists of the calling rank, in
/// the order in which `MPI_Neighbor_alltoallw` takes its slots (MPI-4.1 section 8.6: a Cartesian
/// communicator has the neighbours of dimension 0 first, in the negative then the positive
/// direction, a graph communicator its edge list, a distributed graph the arrays it was created
/// with). `MPI_PROC_NULL` marks a missing neighbour.
struct WTopology {
    name: &'static str,
    comm: OwnedComm,
    /// The ranks the calling rank receives from.
    sources: Vec<c_int>,
    /// The ranks the calling rank sends to.
    dests: Vec<c_int>,
}

/// A one-dimensional, non-periodic `MPI_Cart_create`: the two neighbours of rank `r` are `r - 1`
/// and `r + 1`, and `MPI_PROC_NULL` beyond either end.
fn w_cart(comm: &SimpleCommunicator) -> WTopology {
    let (size, rank) = (comm.size(), comm.rank());
    let proc_null = ffi::RSMPI_PROC_NULL();
    let mut cart = ffi::RSMPI_COMM_NULL();
    check(
        unsafe { ffi::MPI_Cart_create(comm.as_raw(), 1, &size, &0, 0, &mut cart) },
        "MPI_Cart_create",
    );
    let cart = OwnedComm::new(cart, "MPI_Cart_create");
    let mut own: c_int = -1;
    check(
        unsafe { ffi::MPI_Comm_rank(cart.raw(), &mut own) },
        "MPI_Comm_rank",
    );
    assert_eq!(own, rank, "reorder = 0 keeps the rank");
    let neighbors = vec![
        if rank > 0 { rank - 1 } else { proc_null },
        if rank + 1 < size { rank + 1 } else { proc_null },
    ];
    WTopology {
        name: "Cartesian",
        comm: cart,
        sources: neighbors.clone(),
        dests: neighbors,
    }
}

/// A path graph from `MPI_Graph_create`: node `r` is joined to `r - 1` and `r + 1` where they
/// exist, listed in that order.
fn w_graph(comm: &SimpleCommunicator) -> WTopology {
    let (size, rank) = (comm.size(), comm.rank());
    let (mut index, mut edges) = (Vec::new(), Vec::new());
    for node in 0..size {
        if node > 0 {
            edges.push(node - 1);
        }
        if node + 1 < size {
            edges.push(node + 1);
        }
        index.push(edges.len() as c_int);
    }
    let mut graph = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            ffi::MPI_Graph_create(
                comm.as_raw(),
                size,
                index.as_ptr(),
                edges.as_ptr(),
                0,
                &mut graph,
            )
        },
        "MPI_Graph_create",
    );
    let graph = OwnedComm::new(graph, "MPI_Graph_create");
    let neighbors: Vec<c_int> = [rank - 1, rank + 1]
        .into_iter()
        .filter(|r| (0..size).contains(r))
        .collect();
    WTopology {
        name: "graph",
        comm: graph,
        sources: neighbors.clone(),
        dests: neighbors,
    }
}

/// A star from `MPI_Dist_graph_create_adjacent` with `MPI_UNWEIGHTED`: rank 0 sends to every
/// other rank and receives from none, and every other rank receives from rank 0 and sends to
/// none. In- and out-degree differ on every rank.
fn w_star(comm: &SimpleCommunicator) -> WTopology {
    let (size, rank) = (comm.size(), comm.rank());
    let (sources, dests): (Vec<c_int>, Vec<c_int>) = if rank == 0 {
        (Vec::new(), (1..size).collect())
    } else {
        (vec![0], Vec::new())
    };
    let mut star = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            ffi::MPI_Dist_graph_create_adjacent(
                comm.as_raw(),
                sources.len() as c_int,
                sources.as_ptr(),
                ffi::RSMPI_UNWEIGHTED(),
                dests.len() as c_int,
                dests.as_ptr(),
                ffi::RSMPI_UNWEIGHTED(),
                ffi::RSMPI_INFO_NULL(),
                0,
                &mut star,
            )
        },
        "MPI_Dist_graph_create_adjacent",
    );
    WTopology {
        name: "distributed graph star",
        comm: OwnedComm::new(star, "MPI_Dist_graph_create_adjacent"),
        sources,
        dests,
    }
}

/// `MPI_Alltoallw` and `MPI_Neighbor_alltoallw` (blocking), with a datatype of its own per peer
/// ([`WTypes`]): on the scenario's communicator, under `MPI_IN_PLACE`, on an
/// inter-communicator of `{0}` and `{1..size-1}`, and on a Cartesian, a graph and a distributed
/// graph communicator. Every receive buffer is compared as a whole against the sentinel with the
/// received elements put in, so a byte written outside the received blocks fails the comparison.
/// MPI-4.1 section 6.8 defines the first two forms, section 8.6 the neighbour form.
fn w_collectives(comm: &SimpleCommunicator) {
    use mpi::topology::Color;

    // The tag of the leaders' message of the inter-communicator through the peer communicator:
    // no other step of any scenario sends with it.
    const LEADER_TAG: c_int = 7_061;
    let size = comm.size();
    let rank = comm.rank();
    if size < 2 {
        // Rank 0 alone has no peer to give a different datatype to, and no unequal groups.
        if rank == 0 {
            println!("rank 0: w_collectives: NOT EXERCISED: needs at least 2 ranks");
        }
        return;
    }
    assert!(size <= 99, "the values encode ranks below 100");
    let types = WTypes::new();
    let everyone: Vec<c_int> = (0..size).collect();

    // MPI_Alltoallw: every rank sends to every rank, including itself.
    let mut call = WCall::new(&types, rank, &everyone, &everyone);
    call.alltoallw(comm.as_raw());
    call.check_received("MPI_Alltoallw");

    // MPI_IN_PLACE (6.8, p. 224): "sendcounts, sdispls and sendtypes are ignored. The data to be
    // sent is taken from the recvbuf and replaced by the received data." `sendtypes` holds a
    // value that is no handle in any family and the counts and displacements -1, so a call that read them
    // would fail or panic. The receive buffer starts with what rank `rank` sends to each peer,
    // laid out as the receive side lays out what arrives.
    let mut call = w_in_place_call(&types, rank, &everyone);
    let (ignored_types, ignored) = w_ignored(everyone.len());
    check(
        unsafe {
            ffi::MPI_Alltoallw(
                ffi::RSMPI_IN_PLACE(),
                ignored.as_ptr(),
                ignored.as_ptr(),
                ignored_types.as_ptr(),
                call.recvbuf.as_mut_ptr().cast(),
                call.recvcounts.as_ptr(),
                call.rdispls_i.as_ptr(),
                call.recvtypes.as_ptr(),
                comm.as_raw(),
            )
        },
        "MPI_Alltoallw in place",
    );
    call.check_received("MPI_Alltoallw in place");

    // An inter-communicator of {0} and {1..size-1}: the peers of rank 0 are the other ranks, and
    // the peer of every other rank is rank 0. The arrays have the size of the remote group
    // (6.8), which differs from the local one from 3 ranks on, so of the CI runs only the one
    // with 4 ranks tells them apart: a length query that used the local size would narrow too
    // few handles on rank 0 and read past the caller's arrays on the others.
    let side = Color::with_value(if rank == 0 { 0 } else { 1 });
    let local = comm
        .split_by_color(side)
        .expect("MPI_Comm_split with a defined colour");
    let remote_leader = if rank == 0 { 1 } else { 0 };
    let mut inter = ffi::RSMPI_COMM_NULL();
    check(
        unsafe {
            ffi::MPI_Intercomm_create(
                local.as_raw(),
                0,
                comm.as_raw(),
                remote_leader,
                LEADER_TAG,
                &mut inter,
            )
        },
        "MPI_Intercomm_create",
    );
    let inter = OwnedComm::new(inter, "MPI_Intercomm_create");
    let (mut local_size, mut remote_size): (c_int, c_int) = (-1, -1);
    check(
        unsafe { ffi::MPI_Comm_size(inter.raw(), &mut local_size) },
        "MPI_Comm_size",
    );
    check(
        unsafe { ffi::MPI_Comm_remote_size(inter.raw(), &mut remote_size) },
        "MPI_Comm_remote_size",
    );
    let (want_local, want_remote) = if rank == 0 {
        (1, size - 1)
    } else {
        (size - 1, 1)
    };
    assert_eq!(
        (local_size, remote_size),
        (want_local, want_remote),
        "sizes of the two groups"
    );
    let peers: Vec<c_int> = if rank == 0 {
        (1..size).collect()
    } else {
        vec![0]
    };
    let mut call = WCall::new(&types, rank, &peers, &peers);
    call.alltoallw(inter.raw());
    call.check_received("MPI_Alltoallw on an inter-communicator");
    drop(inter);
    drop(local);

    // MPI_Neighbor_alltoallw on the three topologies. A `MPI_PROC_NULL` slot (Cartesian only)
    // keeps the sentinel in its receive block: section 8.6 (p. 410) says that "the buffer is
    // still part of the sequence of neighbors but it is neither communicated nor updated".
    for topology in [w_cart(comm), w_graph(comm), w_star(comm)] {
        let mut call = WCall::new(&types, rank, &topology.dests, &topology.sources);
        call.neighbor_alltoallw(topology.comm.raw());
        call.check_received(&format!("MPI_Neighbor_alltoallw on a {}", topology.name));
    }

    w_nonblocking(comm, &types);
}

/// What `held_datatype_arrays()` must be, per family: on the MPICH ABI `base + posted`, where
/// `posted` is the number of `w` requests this scenario has posted and not yet completed, and on
/// the Open MPI and standard ABIs always 0 (their arms pass the caller's arrays through and hold
/// nothing). The family comes from the loader, never from the count.
struct WHeld {
    mpich: bool,
    base: usize,
}

impl WHeld {
    fn new() -> Self {
        let library = ffi::loader::library().expect("the MPI library of the scenario is loaded");
        WHeld {
            mpich: library.family == ffi::detect::Family::Mpich,
            base: ffi::held_datatype_arrays(),
        }
    }

    fn expect(&self, posted: usize, what: &str) {
        let want = if self.mpich { self.base + posted } else { 0 };
        assert_eq!(
            ffi::held_datatype_arrays(),
            want,
            "held datatype arrays {what} (base {}, mpich {})",
            self.base,
            self.mpich
        );
    }
}

/// The completion call of step D of [`w_nonblocking`].
#[derive(Clone, Copy, PartialEq)]
enum WForm {
    Test,
    Waitall,
    Waitany,
    Waitsome,
    Testall,
    Testany,
    Testsome,
}

/// Completes `reqs` (a `w` request and an `MPI_Ibarrier`, or the `w` request alone for
/// [`WForm::Test`]) with one call form only, until both are done. `MPI_Wait` is step A.
fn w_complete(form: WForm, reqs: &mut [ffi::MPI_Request; 2]) {
    let undefined = ffi::RSMPI_UNDEFINED();
    let mut done = 0;
    match form {
        WForm::Test => loop {
            let mut flag: c_int = -1;
            check(
                unsafe { ffi::MPI_Test(&mut reqs[0], &mut flag, ffi::RSMPI_STATUS_IGNORE()) },
                "MPI_Test",
            );
            if flag != 0 {
                break;
            }
        },
        WForm::Waitall => check(
            unsafe { ffi::MPI_Waitall(2, reqs.as_mut_ptr(), ffi::RSMPI_STATUSES_IGNORE()) },
            "MPI_Waitall",
        ),
        WForm::Testall => loop {
            let mut flag: c_int = -1;
            check(
                unsafe {
                    ffi::MPI_Testall(
                        2,
                        reqs.as_mut_ptr(),
                        &mut flag,
                        ffi::RSMPI_STATUSES_IGNORE(),
                    )
                },
                "MPI_Testall",
            );
            if flag != 0 {
                break;
            }
        },
        // `MPI_Waitany` completes exactly one request per call while one is active.
        WForm::Waitany => {
            for _ in 0..2 {
                let mut index: c_int = -1;
                check(
                    unsafe {
                        ffi::MPI_Waitany(
                            2,
                            reqs.as_mut_ptr(),
                            &mut index,
                            ffi::RSMPI_STATUS_IGNORE(),
                        )
                    },
                    "MPI_Waitany",
                );
                assert!((0..2).contains(&index), "Waitany index {index}");
            }
        }
        WForm::Testany => {
            while done < 2 {
                let (mut index, mut flag): (c_int, c_int) = (-1, -1);
                check(
                    unsafe {
                        ffi::MPI_Testany(
                            2,
                            reqs.as_mut_ptr(),
                            &mut index,
                            &mut flag,
                            ffi::RSMPI_STATUS_IGNORE(),
                        )
                    },
                    "MPI_Testany",
                );
                if flag != 0 {
                    assert!((0..2).contains(&index), "Testany index {index}");
                    done += 1;
                }
            }
        }
        WForm::Waitsome | WForm::Testsome => {
            while done < 2 {
                let mut statuses = [preset_status(); 2];
                let mut outcount: c_int = -1;
                let mut indices: [c_int; 2] = [-1; 2];
                let rc = unsafe {
                    if form == WForm::Testsome {
                        ffi::MPI_Testsome(
                            2,
                            reqs.as_mut_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        )
                    } else {
                        ffi::MPI_Waitsome(
                            2,
                            reqs.as_mut_ptr(),
                            &mut outcount,
                            indices.as_mut_ptr(),
                            statuses.as_mut_ptr(),
                        )
                    }
                };
                check(rc, "MPI_Waitsome/MPI_Testsome");
                assert_ne!(outcount, undefined, "an active request remains");
                assert!((0..=2).contains(&outcount), "outcount {outcount}");
                done += outcount;
            }
        }
    }
}

/// `MPI_Ialltoallw` and `MPI_Ineighbor_alltoallw` (MPI-4.1 section 6.12), steps A-H, all on a
/// duplicate of the scenario's communicator. On the MPICH ABI the backend keeps the narrowed
/// datatype arrays of such a request until a completion call reports it complete; every step
/// checks `held_datatype_arrays()` against [`WHeld`]. Every request is completed and every
/// communicator freed before the function returns.
///
/// A: `Ialltoallw` and `MPI_Wait`, then the caller's arrays overwritten after completion (the
/// backend must never read them again: this is not evidence about the lifetime of its own
/// copies). B: `MPI_IN_PLACE`. C: `Ineighbor_alltoallw` on the three topologies. D: each other
/// completion form alone. E: `MPI_Test` that does not complete. F: `MPI_ERR_IN_STATUS`. G:
/// `MPI_UNDEFINED`. H: `MPI_Request_free` on a pending request (MPICH only).
fn w_nonblocking(comm: &SimpleCommunicator, types: &WTypes) {
    let (size, rank) = (comm.size(), comm.rank());
    let (prev, next) = ((rank + size - 1) % size, (rank + 1) % size);
    let everyone: Vec<c_int> = (0..size).collect();
    let held = WHeld::new();
    let dup = comm.duplicate();
    let dup_raw = dup.as_raw();

    // Step A: `Ialltoallw` completed with `MPI_Wait`.
    {
        let mut call = WCall::new(types, rank, &everyone, &everyone);
        let mut request = call.ialltoallw(dup_raw);
        held.expect(1, "after the post of Ialltoallw");
        complete_request("Ialltoallw", &mut request);
        held.expect(0, "after MPI_Wait of Ialltoallw");
        call.check_received("MPI_Ialltoallw");
        // The caller's arrays after completion: types null, counts and displacements -1. The
        // backend never reads them again, so the received data stays as it is.
        call.sendtypes.fill(ffi::RSMPI_DATATYPE_NULL());
        call.recvtypes.fill(ffi::RSMPI_DATATYPE_NULL());
        call.sendcounts.fill(-1);
        call.recvcounts.fill(-1);
        call.sdispls_i.fill(-1);
        call.rdispls_i.fill(-1);
        call.check_received("MPI_Ialltoallw after the caller's arrays were overwritten");
    }

    // Step B: `Ialltoallw` under `MPI_IN_PLACE`.
    {
        let mut call = w_in_place_call(types, rank, &everyone);
        let (ignored_types, ignored) = w_ignored(everyone.len());
        let mut request = ffi::RSMPI_REQUEST_NULL();
        check(
            unsafe {
                ffi::MPI_Ialltoallw(
                    ffi::RSMPI_IN_PLACE(),
                    ignored.as_ptr(),
                    ignored.as_ptr(),
                    ignored_types.as_ptr(),
                    call.recvbuf.as_mut_ptr().cast(),
                    call.recvcounts.as_ptr(),
                    call.rdispls_i.as_ptr(),
                    call.recvtypes.as_ptr(),
                    dup_raw,
                    &mut request,
                )
            },
            "MPI_Ialltoallw in place",
        );
        held.expect(1, "after the post of Ialltoallw in place");
        complete_request("Ialltoallw in place", &mut request);
        held.expect(0, "after MPI_Wait of Ialltoallw in place");
        call.check_received("MPI_Ialltoallw in place");
    }

    // Step C: `Ineighbor_alltoallw` on the three topologies.
    for topology in [w_cart(&dup), w_graph(&dup), w_star(&dup)] {
        let mut call = WCall::new(types, rank, &topology.dests, &topology.sources);
        let mut request = call.ineighbor_alltoallw(topology.comm.raw());
        held.expect(1, &format!("after the post on a {}", topology.name));
        complete_request("Ineighbor_alltoallw", &mut request);
        held.expect(0, &format!("after MPI_Wait on a {}", topology.name));
        call.check_received(&format!("MPI_Ineighbor_alltoallw on a {}", topology.name));
    }

    // Step D: every other completion form on its own. The array forms get the `w` request and an
    // `MPI_Ibarrier`, so that the array mixes request kinds (section 6.12). Every rank runs the
    // same forms in the same order.
    for (name, form) in [
        ("MPI_Test", WForm::Test),
        ("MPI_Waitall", WForm::Waitall),
        ("MPI_Waitany", WForm::Waitany),
        ("MPI_Waitsome", WForm::Waitsome),
        ("MPI_Testall", WForm::Testall),
        ("MPI_Testany", WForm::Testany),
        ("MPI_Testsome", WForm::Testsome),
    ] {
        let mut call = WCall::new(types, rank, &everyone, &everyone);
        let mut reqs = [call.ialltoallw(dup_raw), ffi::RSMPI_REQUEST_NULL()];
        if form != WForm::Test {
            check(
                unsafe { ffi::MPI_Ibarrier(dup_raw, &mut reqs[1]) },
                "MPI_Ibarrier",
            );
        }
        held.expect(1, &format!("after the post, completed by {name}"));
        w_complete(form, &mut reqs);
        assert_eq!(
            reqs,
            [ffi::RSMPI_REQUEST_NULL(); 2],
            "{name}: both requests are MPI_REQUEST_NULL"
        );
        held.expect(0, &format!("after {name}"));
        call.check_received(name);
    }

    // Step E: `MPI_Test` that does not complete, on the distributed-graph star. The leaves post
    // first. Their only in-neighbour is rank 0, which posts only after every leaf has sent "go"
    // on a separate duplicate, so no value can have arrived at the first `MPI_Test`: it reports
    // `flag == 0` by data dependence, and must leave the handle and the held arrays alone.
    {
        let go = comm.duplicate();
        let star = w_star(&dup);
        let mut call = WCall::new(types, rank, &star.dests, &star.sources);
        if rank == 0 {
            for leaf in 1..size {
                let (value, _) = go.process_at_rank(leaf).receive::<i32>();
                assert_eq!(value, leaf, "go message of rank {leaf}");
            }
            let mut request = call.ineighbor_alltoallw(star.comm.raw());
            held.expect(1, "after the post of rank 0 (star)");
            complete_request("Ineighbor_alltoallw on rank 0", &mut request);
            held.expect(0, "after MPI_Wait of rank 0 (star)");
        } else {
            let mut request = call.ineighbor_alltoallw(star.comm.raw());
            let posted = request;
            held.expect(1, "after the post of a leaf (star)");
            let mut flag: c_int = -1;
            check(
                unsafe { ffi::MPI_Test(&mut request, &mut flag, ffi::RSMPI_STATUS_IGNORE()) },
                "MPI_Test",
            );
            assert_eq!(flag, 0, "nothing can have arrived before rank 0 posts");
            assert_eq!(request, posted, "an incomplete MPI_Test keeps the handle");
            held.expect(1, "after an incomplete MPI_Test");
            go.process_at_rank(0).send(&rank);
            loop {
                check(
                    unsafe { ffi::MPI_Test(&mut request, &mut flag, ffi::RSMPI_STATUS_IGNORE()) },
                    "MPI_Test",
                );
                if flag != 0 {
                    break;
                }
            }
            assert_eq!(request, ffi::RSMPI_REQUEST_NULL(), "completed MPI_Test");
            held.expect(0, "after the completing MPI_Test (star)");
        }
        call.check_received("MPI_Ineighbor_alltoallw on the star after a pending MPI_Test");
    }

    // Step F: `MPI_ERR_IN_STATUS`. A `w` request and a receive that truncates go through
    // `MPI_Testall` under `MPI_ERRORS_RETURN` (the guard and the duplicate of the `status_arrays`
    // step 6). Which elements the library nulls is its choice (the standard says only that an
    // element that is still pending has the status `MPI_ERR_PENDING`), so the assertion is the
    // invariant: the `w` entry is held exactly while its handle is not `MPI_REQUEST_NULL`.
    with_errors_return_dup(comm, |f_comm| {
        const F_TAG: c_int = 7_062;
        let mut call = WCall::new(types, rank, &everyone, &everyone);
        let mut small = vec![0i32; 1];
        let mut reqs = [
            call.ialltoallw(f_comm),
            raw_irecv(f_comm, &mut small, prev, F_TAG),
        ];
        let mut sends = Sends::new(f_comm);
        sends.push(vec![1, 2, 3], next, F_TAG);
        let mut statuses = [preset_status(); 2];
        let rc = loop {
            let mut flag: c_int = -1;
            let rc =
                unsafe { ffi::MPI_Testall(2, reqs.as_mut_ptr(), &mut flag, statuses.as_mut_ptr()) };
            if flag != 0 || rc != ffi::RSMPI_SUCCESS() {
                break rc;
            }
        };
        assert_eq!(
            error_class(rc),
            ffi::RSMPI_ERR_IN_STATUS(),
            "Testall class of rc"
        );
        let active = reqs[0] != ffi::RSMPI_REQUEST_NULL();
        held.expect(
            usize::from(active),
            "after MPI_ERR_IN_STATUS (held exactly while the w handle is active)",
        );
        println!(
            "rank {rank}: w_collectives: ERR_IN_STATUS w element {}",
            if active { "still active" } else { "released" }
        );
        if active {
            complete_request(
                "the w element left active by MPI_ERR_IN_STATUS",
                &mut reqs[0],
            );
            held.expect(0, "after completing the w element");
        }
        if reqs[1] != ffi::RSMPI_REQUEST_NULL() {
            // A library may keep the truncating receive allocated after `MPI_ERR_IN_STATUS`
            // (its error is already in the status): `MPI_Wait` frees it and returns that error,
            // which is ignored here.
            let _ = unsafe { ffi::MPI_Wait(&mut reqs[1], ffi::RSMPI_STATUS_IGNORE()) };
        }
        call.check_received("MPI_Ialltoallw next to a truncating receive");
        sends.wait();
    });

    // Step G: `MPI_UNDEFINED` from all-inactive arrays, with one `w` request outstanding: no
    // handle changes, so nothing is released.
    {
        let mut call = WCall::new(types, rank, &everyone, &everyone);
        let mut request = call.ialltoallw(dup_raw);
        held.expect(1, "after the post (MPI_UNDEFINED)");
        let undefined = ffi::RSMPI_UNDEFINED();
        let mut inactive = [ffi::RSMPI_REQUEST_NULL(); 2];
        let mut index: c_int = -1;
        check(
            unsafe {
                ffi::MPI_Waitany(
                    2,
                    inactive.as_mut_ptr(),
                    &mut index,
                    ffi::RSMPI_STATUS_IGNORE(),
                )
            },
            "MPI_Waitany on null requests",
        );
        assert_eq!(index, undefined, "Waitany index on all-null requests");
        let mut statuses = [preset_status(); 2];
        let mut indices: [c_int; 2] = [-1; 2];
        let mut outcount: c_int = -1;
        check(
            unsafe {
                ffi::MPI_Testsome(
                    2,
                    inactive.as_mut_ptr(),
                    &mut outcount,
                    indices.as_mut_ptr(),
                    statuses.as_mut_ptr(),
                )
            },
            "MPI_Testsome on null requests",
        );
        assert_eq!(
            outcount, undefined,
            "Testsome outcount on all-null requests"
        );
        held.expect(1, "after MPI_UNDEFINED calls");
        complete_request("Ialltoallw (MPI_UNDEFINED step)", &mut request);
        held.expect(0, "after MPI_Wait (MPI_UNDEFINED step)");
        call.check_received("MPI_Ialltoallw (MPI_UNDEFINED step)");
    }

    // Step H, MPICH only: `MPI_Request_free` on a pending `w` request is refused before the
    // library is called (it is erroneous, MPI-4.1 section 6.12), the request is unchanged and
    // still held, and `MPI_Wait` completes it. The other families hold nothing and the backend
    // does not intercept the call there, so the step is left out.
    if held.mpich {
        let mut call = WCall::new(types, rank, &everyone, &everyone);
        let mut request = call.ialltoallw(dup_raw);
        let posted = request;
        held.expect(1, "after the post (Request_free)");
        let outcome = catch_unwind(AssertUnwindSafe(|| unsafe {
            ffi::MPI_Request_free(&mut request)
        }));
        let payload = match outcome {
            Err(payload) => payload,
            Ok(rc) => panic!("MPI_Request_free was not refused (rc {rc})"),
        };
        let refusal = payload
            .downcast_ref::<ffi::UnsupportedMpiCall>()
            .expect("the refusal is an UnsupportedMpiCall");
        assert_eq!(refusal.name, "Request_free");
        assert_eq!(refusal.reason, ffi::UnsupportedReason::PendingCollective);
        assert!(
            refusal.to_string().contains("MPI-4.1 section 6.12"),
            "refusal text: {refusal}"
        );
        // Counted only now that the payload has matched exactly.
        EXPECTED_REFUSALS.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            request, posted,
            "a refused MPI_Request_free keeps the handle"
        );
        held.expect(1, "after the refused MPI_Request_free");
        complete_request("Ialltoallw after the refusal", &mut request);
        held.expect(0, "after MPI_Wait following the refusal");
        call.check_received("MPI_Ialltoallw after a refused MPI_Request_free");
    }

    held.expect(0, "at the end of w_collectives");
}

/// The four `MPIX_Query_*` extensions: no arguments, `int` result. They are library extensions,
/// not MPI standard functions, so a library need not export them (`MPICH` and `Open MPI` differ).
const MPIX_QUERIES: [(&str, unsafe fn() -> c_int); 4] = [
    ("MPIX_Query_cuda_support", ffi::MPIX_Query_cuda_support),
    ("MPIX_Query_hip_support", ffi::MPIX_Query_hip_support),
    ("MPIX_Query_rocm_support", ffi::MPIX_Query_rocm_support),
    ("MPIX_Query_ze_support", ffi::MPIX_Query_ze_support),
];

/// The set of the four names the library exports, as `ci/run-native-scenarios.sh` computed it
/// from `nm -D --defined-only` on the loaded library (`RSMPI_NATIVE_EXPECT_MPIX`, a
/// space-separated list that may be empty), independently of the loader's `dlsym`. With
/// `RSMPI_NATIVE_EXPECT_FAMILY` set a missing variable fails; without it (a local run) the set
/// comes from `availability`, which is the loader's own answer and shows nothing independent.
fn expected_mpix_exports() -> Vec<String> {
    let family_set = std::env::var_os("RSMPI_NATIVE_EXPECT_FAMILY").is_some_and(|f| !f.is_empty());
    match std::env::var("RSMPI_NATIVE_EXPECT_MPIX") {
        Ok(list) => {
            let names: Vec<String> = list.split_whitespace().map(String::from).collect();
            for name in &names {
                assert!(
                    MPIX_QUERIES.iter().any(|(n, _)| n == name),
                    "RSMPI_NATIVE_EXPECT_MPIX names {name}, which is not one of the four MPIX_Query_* names"
                );
            }
            names
        }
        Err(std::env::VarError::NotPresent) if family_set => panic!(
            "RSMPI_NATIVE_EXPECT_MPIX is not set although RSMPI_NATIVE_EXPECT_FAMILY is: \
             the expected export set must come from the CI script"
        ),
        Err(std::env::VarError::NotPresent) => MPIX_QUERIES
            .iter()
            .filter(|(n, _)| {
                ffi::capability::availability(n).ok()
                    == Some(ffi::capability::Availability::Available)
            })
            .map(|(n, _)| n.to_string())
            .collect(),
        Err(std::env::VarError::NotUnicode(raw)) => {
            panic!("RSMPI_NATIVE_EXPECT_MPIX is not valid UTF-8: {raw:?}")
        }
    }
}

/// Each `MPIX_Query_*` call on the loaded library: a name the library exports returns 0 or 1
/// (the documented contract of each library, see the PR text) and is not counted as a stub hit;
/// a name it does not export raises `UnsupportedMpiCall` with `NotExported`, counted exactly once.
/// `capability::availability` and `mpi::environment::is_supported` agree with the exported set.
/// No value is asserted beyond 0 or 1: whether a build has GPU support is not the test's claim.
fn mpix_query(_comm: &SimpleCommunicator) {
    use ffi::capability::{availability, Availability};
    let exported = expected_mpix_exports();
    for (name, call) in MPIX_QUERIES {
        let is_exported = exported.iter().any(|n| n == name);
        let expected = if is_exported {
            Availability::Available
        } else {
            Availability::Unsupported(ffi::UnsupportedReason::NotExported)
        };
        assert_eq!(
            availability(name).ok(),
            Some(expected),
            "availability({name})"
        );
        assert_eq!(
            mpi::environment::is_supported(name),
            is_exported,
            "is_supported({name})"
        );
        let before = ffi::stub_hits();
        let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { call() }));
        if is_exported {
            let value = outcome.unwrap_or_else(|payload| {
                panic!(
                    "{name} is exported by the library but the call raised: {}",
                    panic_message(&payload)
                )
            });
            assert!(
                value == 0 || value == 1,
                "{name} returned {value}, not 0 or 1"
            );
            assert_eq!(
                ffi::stub_hits(),
                before,
                "{name}: a real call is no stub hit"
            );
            println!("mpix_query: {name} exported value={value}");
        } else {
            let payload = match outcome {
                Ok(value) => panic!("{name} returned {value} although the library lacks it"),
                Err(payload) => payload,
            };
            let miss = payload
                .downcast_ref::<ffi::UnsupportedMpiCall>()
                .unwrap_or_else(|| panic!("{name}: the payload is not UnsupportedMpiCall"));
            assert_eq!(miss.name, name, "{name}: payload name");
            assert_eq!(
                miss.reason,
                ffi::UnsupportedReason::NotExported,
                "{name}: reason"
            );
            assert_eq!(ffi::stub_hits(), before + 1, "{name}: counted exactly once");
            // Counted only now that the payload has matched exactly.
            EXPECTED_REFUSALS.fetch_add(1, Ordering::SeqCst);
            println!("mpix_query: {name} NotExported");
        }
        // The answer of the query does not change by the call.
        assert_eq!(
            availability(name).ok(),
            Some(expected),
            "availability({name}) after"
        );
    }
}

/// `Complex32` through the `mpi` crate's `Equivalence`: its datatype is the C float complex
/// handle, and a broadcast from a non-zero root carries distinct real and imaginary parts
/// (no reduction operation is involved). Before the alias `RSMPI_FLOAT_COMPLEX_fn` was carried,
/// `Complex32::equivalent_datatype()` raised `UnsupportedMpiCall`.
#[cfg(feature = "complex")]
fn complex32_round_trip(comm: &SimpleCommunicator) {
    use num_complex::Complex32;
    assert_eq!(
        Complex32::equivalent_datatype().as_raw(),
        ffi::RSMPI_C_FLOAT_COMPLEX(),
        "Complex32 datatype handle"
    );
    let root = comm.size() - 1;
    let expected: Vec<Complex32> = (0..7)
        .map(|i| Complex32::new(1.5 * i as f32 - 3.0, 100.0 - 0.25 * i as f32))
        .collect();
    let mut values = if comm.rank() == root {
        expected.clone()
    } else {
        vec![Complex32::new(0.0, 0.0); expected.len()]
    };
    comm.process_at_rank(root).broadcast_into(&mut values[..]);
    assert_eq!(values, expected, "broadcast Complex32");
}
