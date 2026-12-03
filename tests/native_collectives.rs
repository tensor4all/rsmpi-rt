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
//! run, so the list doubles as the record of what is still missing.

use std::{
    mem::ManuallyDrop,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    ptr,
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
];

fn main() {
    let expected_family = std::env::var("RSMPI_NATIVE_EXPECT_FAMILY")
        .ok()
        .filter(|f| !f.is_empty());
    // Skip only when no MPI library can be found at all and no family is expected; every
    // other loader error is a real failure.
    let library = match ffi::loader::standalone() {
        Ok(library) => library,
        Err(error) if error.is_not_found() && expected_family.is_none() => {
            println!("no MPI library found ({error}); skipping the native collective scenarios");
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

    let selected = selected_scenarios();

    // The host's part: initialize MPI and hand over a duplicate of MPI_COMM_WORLD.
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
    assert!(mpi::is_initialized());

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
    let mut failed = Vec::new();
    for (name, scenario) in SCENARIOS {
        if !selected.iter().any(|s| s == name) {
            continue;
        }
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
        if outcome != "ok" {
            failed.push(*name);
        }
        println!("rank {rank}: {name}: {outcome}");
    }
    let _ = std::panic::take_hook();
    comm.barrier();

    let stub_hits = ffi::stub_hits();
    unsafe {
        check(ffi::MPI_Comm_free(&mut raw), "MPI_Comm_free");
        check(ffi::MPI_Finalize(), "MPI_Finalize");
    }
    if !failed.is_empty() || stub_hits != 0 {
        eprintln!("rank {rank}: failed {failed:?}, stub hits {stub_hits}");
        std::process::exit(1);
    }
    println!("rank {rank}: all scenarios passed, zero stub hits");
}

fn selected_scenarios() -> Vec<String> {
    let mut names: Vec<String> = std::env::args().skip(1).collect();
    if names.is_empty() {
        if let Ok(list) = std::env::var("RSMPI_NATIVE_SCENARIOS") {
            names = list
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
        }
    }
    if names.is_empty() {
        return SCENARIOS.iter().map(|(n, _)| n.to_string()).collect();
    }
    for name in &names {
        assert!(
            SCENARIOS.iter().any(|(n, _)| n == name),
            "unknown scenario {name}"
        );
    }
    names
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

/// Each rank sends to the next one; the receiver polls `MPI_Iprobe` on `any_process()` and
/// then receives the message, so nothing is left in flight even when the probe is a stub.
fn immediate_probe(comm: &SimpleCommunicator) {
    const TAG: i32 = 77;
    let size = comm.size();
    let rank = comm.rank();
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

    comm.process_at_rank(next).send_with_tag(&payload[..], TAG);

    let probed = catch_unwind(AssertUnwindSafe(|| loop {
        if let Some(status) = comm.any_process().immediate_probe_with_tag(TAG) {
            break status;
        }
    }));
    // Drain through the carried matched receive in either case.
    let (msg, status) = comm.any_process().receive_vec_with_tag::<u8>(TAG);
    assert_eq!(status.source_rank(), previous, "receive source");
    assert_eq!(msg, vec![previous as u8, 0xa5], "receive payload");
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
