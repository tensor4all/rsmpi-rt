//! The datatype arrays that an MPICH-ABI `MPI_Ialltoallw` / `MPI_Ineighbor_alltoallw` keeps until
//! the request completes.
//!
//! **Why the arrays live until completion.** The MPICH ABI takes `MPI_Datatype` as a 32-bit
//! `int`, so the backend narrows the caller's `usize` handles into `c_int` arrays. MPI-4.1
//! section 6.12 (p. 251) lets the library read the arguments of a nonblocking collective until it
//! completes, so those arrays must not be freed when the post returns. The maintainer's decision
//! on #10 (issuecomment-7671272668) is to keep them in a table keyed by request and to release them
//! when a completion call reports the request complete. Only the MPICH arm allocates: the Open MPI
//! and standard-ABI arms pass the caller's array through and never touch the table.
//!
//! **The release rule.** An element of a completion call is released when its handle was not
//! `MPI_REQUEST_NULL` before the call and is `MPI_REQUEST_NULL` after it, whatever the return code
//! is: a completed non-persistent request is freed by the library and its handle set to
//! `MPI_REQUEST_NULL` (MPI-4.1 section 3.7.3), which also covers `MPI_ERR_IN_STATUS` (the elements
//! that completed are nulled, the pending ones keep their handle) and the all-inactive
//! `MPI_UNDEFINED` results (no handle changes). The hooks sit in `MPI_Wait`, `MPI_Test` and in
//! `RequestSlots::end`, which the six array forms and `MPI_Startall` share. They run before the
//! caller's handles are overwritten, because the "before" value is the key.
//!
//! **Why the oldest entry.** The table is a multimap in insertion order and a release removes the
//! oldest entry of its key. A request handle value can come back: MPICH hands out one builtin,
//! already-complete request for every collective whose schedule is empty (`tsp_gentran.c` L547-L552
//! at `v4.3.2`, L589 at `v4.2.0`), so two outstanding requests can share a value, and a completion
//! in one thread frees a value that another thread's post can receive before the completing
//! thunk has removed its entry. In both cases the oldest entry of the key belongs to an operation
//! that has completed, so no array the library can still read is freed. The post holds before it
//! writes the handle to the caller: nobody can complete a request whose handle they have not seen,
//! so an entry exists before its request can be completed.
//!
//! **`MPI_Request_get_status` releases nothing.** MPI-4.1 section 3.7.6 (p. 91): "unlike test or
//! wait, it does not deallocate or inactivate the request; a subsequent call to test, wait or free
//! should be executed with that request". The handle stays allocated and the later `MPI_Wait` or
//! `MPI_Test` releases the entry.
//!
//! **`MPI_Request_free` is refused on a held request, `MPI_Cancel` is not.** Section 6.12 makes
//! both erroneous for a nonblocking collective request. After `MPI_Request_free` the operation may
//! still run and read the arrays, so the backend neither frees them there nor leaks them silently:
//! it panics with `UnsupportedReason::PendingCollective` before the library sees the call. Cancel
//! neither frees nor deactivates the request (MPI-4.1 section 3.8.4, p. 102: "It is still necessary
//! to call MPI_REQUEST_FREE, MPI_WAIT or MPI_TEST ... with the cancelled request as argument after
//! the call to MPI_CANCEL"), so the arrays are released at the completion the caller still owes.
//! MPICH answers a Cancel on a collective request with `MPI_ERR_INTERN` `"**cancelunknown"`
//! (`request_impl.c`, `MPIR_Cancel_impl`, default case, at `v4.3.2` and `v4.2.0`) and leaves the
//! request as it was. This is reasoned from the source, not run.
//!
//! **Finalize.** No hook: an entry left at `MPI_Finalize` means the program finalised with an
//! operation it never completed (MPI-4.1 section 11.2.2, p. 489: the process "must locally
//! complete all MPI operations that it initiated"). The entries stay in the static and are
//! reclaimed at process exit; nothing is freed while the library could read it.
//!
//! **Completion outside the backend.** A request completed by a call this backend never sees (a
//! host's own `MPI_Wait` on libmpi) leaks its entry. That is a leak with no use after free:
//! `held_datatype_arrays` stays above 0, and a later request that reuses the value can be refused
//! by `MPI_Request_free`.
//!
//! The lock is never held across a library call; it guards only pushes, scans and removals. The
//! two-thread path (one thread posts, another completes) is reasoned here and shown only by the
//! unit tests of the table itself.

use std::{
    os::raw::c_int,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex, PoisonError,
    },
};

/// The narrowed datatype arrays of one MPICH-ABI `MPI_Ialltoallw`/`MPI_Ineighbor_alltoallw`, on
/// the heap so that the addresses handed to the library stay valid when the value moves into the
/// table. `None` stands for a null caller array (the library gets null, as for `HandlesIn`).
/// Under `MPI_IN_PLACE` there is no send array: the receive array serves both.
pub(crate) struct HeldTypes {
    send: Option<Box<[c_int]>>,
    recv: Option<Box<[c_int]>>,
    in_place: bool,
}

/// Narrows `len` handles of `caller` into a heap array; `None` for a null caller.
unsafe fn narrow_one(caller: *const usize, len: usize) -> Option<Box<[c_int]>> {
    if caller.is_null() {
        return None;
    }
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        v.push(crate::functions::to_int(*caller.add(i)));
    }
    Some(v.into_boxed_slice())
}

impl HeldTypes {
    /// Narrows `recv_len` handles from `recvtypes` and, unless `in_place`, `send_len` handles from
    /// `sendtypes` (`to_int`, which panics above 32 bits, before any library call).
    pub(crate) unsafe fn narrow(
        sendtypes: *const usize,
        send_len: usize,
        recvtypes: *const usize,
        recv_len: usize,
        in_place: bool,
    ) -> Self {
        let recv = narrow_one(recvtypes, recv_len);
        let send = if in_place {
            None
        } else {
            narrow_one(sendtypes, send_len)
        };
        HeldTypes {
            send,
            recv,
            in_place,
        }
    }

    /// The send array for the library: the receive array's address under `MPI_IN_PLACE`.
    pub(crate) fn send_ptr(&self) -> *const c_int {
        if self.in_place {
            self.recv_ptr()
        } else {
            Self::ptr(&self.send)
        }
    }

    /// The receive array for the library; null when the caller's array was null.
    pub(crate) fn recv_ptr(&self) -> *const c_int {
        Self::ptr(&self.recv)
    }

    fn ptr(array: &Option<Box<[c_int]>>) -> *const c_int {
        match array {
            Some(b) => b.as_ptr(),
            None => std::ptr::null(),
        }
    }
}

/// Request handle (MPICH `int`) → arrays, in insertion order, plus the entry count.
pub(crate) struct Table {
    entries: Mutex<Vec<(c_int, HeldTypes)>>,
    len: AtomicUsize,
}

impl Table {
    pub(crate) const fn new() -> Self {
        Table {
            entries: Mutex::new(Vec::new()),
            len: AtomicUsize::new(0),
        }
    }

    /// Appends an entry. Called after a successful post and **before** the handle is written to
    /// the caller.
    pub(crate) fn hold(&self, request: c_int, types: HeldTypes) {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.push((request, types));
        self.len.fetch_add(1, Ordering::Release);
    }

    /// Removes the **oldest** entry with this key; `false` when there is none. The arrays are
    /// dropped after the lock is released.
    pub(crate) fn release(&self, request: c_int) -> bool {
        let removed = {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            match entries.iter().position(|(k, _)| *k == request) {
                Some(i) => {
                    let entry = entries.remove(i);
                    self.len.fetch_sub(1, Ordering::Release);
                    Some(entry)
                }
                None => None,
            }
        };
        removed.is_some()
    }

    /// Whether any entry has this key.
    pub(crate) fn holds(&self, request: c_int) -> bool {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.iter().any(|(k, _)| *k == request)
    }

    /// The fast path: `len.load(Ordering::Acquire) == 0`.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }

    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::Acquire)
    }
}

pub(crate) static HELD: Table = Table::new();

/// The array-form hook: for `i < n`, release `before[i]` when it was not `null` and
/// `after[i] == null`. `before` is the caller's array, still unchanged when this runs.
pub(crate) unsafe fn release_completed(
    before: *const usize,
    after: *const c_int,
    n: usize,
    null: c_int,
) {
    for i in 0..n {
        let b = *before.add(i);
        // A handle above 32 bits cannot be an MPICH request; `RequestSlots::begin` already
        // rejected it with a panic before the library was called.
        if b > u32::MAX as usize {
            continue;
        }
        let key = b as u32 as c_int;
        if key != null && *after.add(i) == null {
            HELD.release(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn types(recv: &[usize]) -> HeldTypes {
        unsafe { HeldTypes::narrow(std::ptr::null(), 0, recv.as_ptr(), recv.len(), false) }
    }

    fn recv_of(table: &Table, index: usize) -> Vec<c_int> {
        let entries = table.entries.lock().unwrap();
        let t = &entries[index].1;
        t.recv.as_ref().map(|b| b.to_vec()).unwrap_or_default()
    }

    #[test]
    fn distinct_keys() {
        let t = Table::new();
        assert!(t.is_empty());
        t.hold(1, types(&[10]));
        t.hold(2, types(&[20]));
        assert_eq!(t.len(), 2);
        assert!(!t.is_empty());
        assert!(t.holds(1) && t.holds(2) && !t.holds(3));
        assert!(t.release(2));
        assert!(!t.holds(2) && t.holds(1));
        assert_eq!(t.len(), 1);
        assert!(t.release(1));
        assert!(t.is_empty());
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn fifo_on_a_shared_key_identified_by_content() {
        let t = Table::new();
        t.hold(7, types(&[111]));
        t.hold(9, types(&[999]));
        t.hold(7, types(&[222]));
        assert_eq!(t.len(), 3);
        assert!(t.release(7));
        // The first entry of key 7 (content 111) is gone, the second (222) and key 9 remain, in
        // insertion order.
        assert_eq!(t.len(), 2);
        assert_eq!(recv_of(&t, 0), vec![999]);
        assert_eq!(recv_of(&t, 1), vec![222]);
        assert!(t.holds(7));
        assert!(t.release(7));
        assert!(!t.holds(7));
        assert_eq!(recv_of(&t, 0), vec![999]);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn an_absent_key_releases_nothing() {
        let t = Table::new();
        t.hold(1, types(&[5]));
        assert!(!t.release(2));
        assert_eq!(t.len(), 1);
        assert!(t.release(1));
        assert!(!t.release(1));
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn four_threads_hold_and_release() {
        let t = Arc::new(Table::new());
        let workers: Vec<_> = (0..4)
            .map(|id| {
                let t = Arc::clone(&t);
                std::thread::spawn(move || {
                    for i in 0..1000usize {
                        // Overlapping keys: every thread uses keys 0..3.
                        let key = (i % 3) as c_int;
                        t.hold(key, types(&[id * 1000 + i]));
                        assert!(!t.is_empty());
                        // Each thread releases one entry per hold, of some thread.
                        assert!(t.release(key));
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        assert_eq!(t.len(), 0);
        assert!(t.is_empty());
    }

    #[test]
    fn in_place_shares_the_receive_array() {
        let recv = [3usize, 4, 5];
        let junk = [usize::MAX; 3];
        let h = unsafe { HeldTypes::narrow(junk.as_ptr(), 3, recv.as_ptr(), 3, true) };
        assert!(!h.recv_ptr().is_null());
        assert_eq!(h.send_ptr(), h.recv_ptr());
        let h = unsafe { HeldTypes::narrow(recv.as_ptr(), 3, recv.as_ptr(), 3, false) };
        assert_ne!(h.send_ptr(), h.recv_ptr());
    }

    #[test]
    fn a_null_caller_array_gives_a_null_pointer() {
        let h = unsafe { HeldTypes::narrow(std::ptr::null(), 2, std::ptr::null(), 2, false) };
        assert!(h.send_ptr().is_null());
        assert!(h.recv_ptr().is_null());
    }

    #[test]
    fn the_address_survives_the_move_into_a_table() {
        let recv = [1usize, 2, 3, 4];
        let send = [5usize, 6, 7, 8];
        let h = unsafe { HeldTypes::narrow(send.as_ptr(), 4, recv.as_ptr(), 4, false) };
        let (s, r) = (h.send_ptr(), h.recv_ptr());
        let t = Table::new();
        t.hold(1, h);
        let entries = t.entries.lock().unwrap();
        assert_eq!(entries[0].1.send_ptr(), s);
        assert_eq!(entries[0].1.recv_ptr(), r);
        assert_eq!(entries[0].1.recv.as_deref(), Some(&[1, 2, 3, 4][..]));
    }
}
