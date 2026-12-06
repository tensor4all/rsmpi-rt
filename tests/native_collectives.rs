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
    ffi::CStr,
    io::Write,
    mem::{size_of, ManuallyDrop},
    os::raw::{c_char, c_int, c_long, c_short, c_uint, c_void},
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    ptr,
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use mpi::{
    collective::SystemOperation,
    datatype::{Partition, PartitionMut},
    ffi,
    raw::AsRaw,
    topology::SimpleCommunicator,
    traits::*,
    Count,
};

type Scenario = fn(&SimpleCommunicator);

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
    ("all_to_all_varcount", all_to_all_varcount),
    ("generated_thunks", generated_thunks),
    ("errors_return", errors_return),
    ("out_handles", out_handles),
    ("predefined_datatypes", predefined_datatypes),
    (
        "all_reduce_arithmetic_and_bit_ops",
        all_reduce_arithmetic_and_bit_ops,
    ),
    ("all_reduce_logical_ops", all_reduce_logical_ops),
    ("all_reduce_maxloc_minloc", all_reduce_maxloc_minloc),
    ("in_place", in_place),
    ("dist_graph_weights", dist_graph_weights),
    ("error_class_values", error_class_values),
    ("errors_raised", errors_raised),
    ("attribute_keys", attribute_keys),
    ("type_match_size", type_match_size),
    ("combiner_named", combiner_named),
    ("all_reduce_long_double", all_reduce_long_double),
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

    let selected = match selected_scenarios() {
        Ok(selected) => selected,
        Err(msg) => exit_pre_init(Some(&mut watchdog), msg),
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
    unsafe {
        check(ffi::MPI_Comm_free(&mut raw), "MPI_Comm_free");
        check(ffi::MPI_Finalize(), "MPI_Finalize");
    }
    if stub_hits != 0 {
        watchdog.disarm();
        eprintln!("rank {rank}: stub hits {stub_hits}");
        std::process::exit(1);
    }
    println!("rank {rank}: all scenarios passed, zero stub hits");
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
/// `MPI_Info_free`. On success the caller's handle is written; on a failed call it must be left
/// untouched (#14), which the second half checks under `MPI_ERRORS_RETURN`.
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

    // Write-back only on success. An error that belongs to no communicator is reported through
    // the handler of MPI_COMM_WORLD or MPI_COMM_SELF, depending on the library. The scenario
    // sets MPI_ERRORS_RETURN on both and restores what it found before it leaves.
    let world = ffi::RSMPI_COMM_WORLD();
    let selfc = ffi::RSMPI_COMM_SELF();
    let saved: Vec<(ffi::MPI_Comm, ffi::MPI_Errhandler)> = [world, selfc]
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

    for (c, handler) in saved {
        let mut handler = handler;
        check(
            unsafe { ffi::MPI_Comm_set_errhandler(c, handler) },
            "MPI_Comm_set_errhandler",
        );
        check(
            unsafe { ffi::MPI_Errhandler_free(&mut handler) },
            "MPI_Errhandler_free",
        );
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

/// A named op handle and the fold that gives its expected result.
type NamedOp<T> = (&'static str, ffi::MPI_Op, fn(T, T) -> T);

/// `ops`: name, op handle, fold over the values of all ranks. The inputs are asserted to give
/// pairwise different results, so swapping two op handles cannot pass.
fn check_ops<T: Copy + PartialEq + std::fmt::Debug>(
    comm: &SimpleCommunicator,
    what: &str,
    datatype: ffi::MPI_Datatype,
    value: impl Fn(i32) -> T,
    ops: &[NamedOp<T>],
) {
    let all: Vec<T> = (0..comm.size()).map(&value).collect();
    let expected: Vec<T> = ops
        .iter()
        .map(|(_, _, f)| all[1..].iter().fold(all[0], |a, &b| f(a, b)))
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

/// `PROD`, `BAND`, `BOR` and `BXOR`. The product differs from the sum (and from `MAX`), and
/// the three bit operations differ on the chosen bit patterns at 2 and 4 ranks.
fn all_reduce_arithmetic_and_bit_ops(comm: &SimpleCommunicator) {
    check_ops(
        comm,
        "prod i32",
        ffi::RSMPI_INT(),
        |r| r + 2,
        &[
            ("prod", ffi::RSMPI_PROD(), |a, b| a * b),
            ("sum", ffi::RSMPI_SUM(), |a, b| a + b),
            ("max", ffi::RSMPI_MAX(), |a: i32, b| a.max(b)),
        ],
    );
    check_ops(
        comm,
        "prod f64",
        ffi::RSMPI_DOUBLE(),
        |r| 1.5 + r as f64,
        &[
            ("prod", ffi::RSMPI_PROD(), |a, b| a * b),
            ("sum", ffi::RSMPI_SUM(), |a, b| a + b),
        ],
    );
    // Unsigned, with the top bit set on every rank so that a signed datatype or a logical
    // operation would give another answer. Rank r clears bit r + 8 and sets bit r (r < 4):
    // AND clears bits 8..12 and the low bits, OR keeps the high pattern and the low nibble,
    // XOR is the parity of the contributions.
    check_ops(
        comm,
        "bit ops u32",
        ffi::RSMPI_UNSIGNED(),
        |r| (0xf000_0f00u32 & !(1 << (r + 8))) | (1 << r) | 0x8000_0000,
        &[
            ("band", ffi::RSMPI_BAND(), |a, b| a & b),
            ("bor", ffi::RSMPI_BOR(), |a, b| a | b),
            ("bxor", ffi::RSMPI_BXOR(), |a, b| a ^ b),
        ],
    );
    // The same on a one-byte datatype (every rank also has bit 7 set).
    check_ops(
        comm,
        "bit ops u8",
        ffi::RSMPI_UNSIGNED_CHAR(),
        |r| 0x80u8 | (1 << r) | 0x30,
        &[
            ("band", ffi::RSMPI_BAND(), |a, b| a & b),
            ("bor", ffi::RSMPI_BOR(), |a, b| a | b),
            ("bxor", ffi::RSMPI_BXOR(), |a, b| a ^ b),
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

    // The layout the bytes below assume, as the library reports it: the data size and the
    // extent (the slot of one element, with the padding).
    let extent = |datatype: ffi::MPI_Datatype| {
        let (mut lb, mut extent): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
        check(
            unsafe { ffi::MPI_Type_get_extent(datatype, &mut lb, &mut extent) },
            "MPI_Type_get_extent",
        );
        assert_eq!(lb, 0, "lower bound");
        extent as usize
    };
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
    let total = BASE
        .checked_mul(ranks)
        .and_then(|t| t.checked_add(rank_sum));
    if !total.is_some_and(|t| t < 1 << 64) {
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
    // The values below are chosen so that none of them gives the x87 bytes at any rank count
    // up to the bound; this asserts it, so that the SUM would fail under a swapped accessor of
    // such a layout, not only under a swapped name.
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
    let all: Vec<LongDouble> = (0..ranks).map(|r| encode(BASE + r)).collect();
    let expected = encode(BASE * ranks + rank_sum);
    for other in other_layouts(&all) {
        assert_ne!(
            other,
            expected.significant(),
            "long double sum: the inputs do not tell x87 from another 16-byte layout"
        );
    }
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
        encode(BASE * ranks + rank_sum),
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
