#![deny(warnings)]

//! `RequestCollection::wait_some()` and `test_some()` must pair each completion with its own status.
//!
//! MPI-4.1 section 3.7.5 (`MPI_WAITSOME`): "Returns in the first outcount locations of the array
//! array_of_statuses the status for these completed operations", in the order of
//! `array_of_indices`, not at the position of the request. So when the request at index 1 completes
//! alone, its status is at `statuses[0]`.
//!
//! Rank 1 posts a receive for tag A (collection index 0) and one for tag B (index 1). Rank 0 sends B
//! only, so exactly one request, index 1, can complete; rank 1 checks its index, tag, source and
//! data. Rank 1 then signals rank 0, rank 0 sends A, and the next call must return index 0 with
//! tag A. The two messages differ in tag and in data, so a status taken from another slot does not
//! match. Ranks other than 0 and 1 do nothing.
//!
//! Needs `MPI_Waitsome` and `MPI_Testsome`, which the native backend does not carry: the example
//! builds there and is meant to be run on the default backend.

use mpi::{
    request::{multiple_scope, RequestCollection},
    traits::*,
    Tag,
};

/// Tag of the "A" message of a round; the "B" message uses `tag_a + 1`.
const WAIT_SOME_TAG_A: Tag = 11;
const TEST_SOME_TAG_A: Tag = 21;
/// Tag of the signal from rank 1 to rank 0 that the first message arrived.
const SIGNAL_TAG: Tag = 99;

type Completed<'a> = Vec<(usize, mpi::point_to_point::Status, &'a [i32; 3])>;

/// Which of the two entry points of the collection a round exercises.
#[derive(Clone, Copy)]
enum Poll {
    WaitSome,
    TestSome,
}

fn payload(tag: Tag) -> [i32; 3] {
    [tag * 10, tag * 10 + 1, tag * 10 + 2]
}

/// Poll until at least one request completed.
fn poll_some<'a>(coll: &mut RequestCollection<'a, [i32; 3]>, poll: Poll, done: &mut Completed<'a>) {
    match poll {
        Poll::WaitSome => coll.wait_some(done),
        Poll::TestSome => {
            while done.is_empty() {
                coll.test_some(done);
            }
        }
    }
}

/// Check that `done` holds exactly the completion of the message with tag `tag` from rank 0 at
/// collection index `index`.
fn check_completion(done: &Completed<'_>, index: usize, tag: Tag) {
    assert_eq!(done.len(), 1, "exactly one request can have completed");
    let (idx, status, data) = &done[0];
    assert_eq!(*idx, index, "index of the completed request");
    assert_eq!(status.tag(), tag, "tag in the status of request {}", index);
    assert_eq!(status.source_rank(), 0, "source in the status");
    assert_eq!(**data, payload(tag), "data of request {}", index);
}

fn round(world: &impl Communicator, tag_a: Tag, poll: Poll) {
    let tag_b = tag_a + 1;
    if world.rank() == 0 {
        let rank1 = world.process_at_rank(1);
        rank1.send_with_tag(&payload(tag_b), tag_b);
        let _ = world.process_at_rank(1).receive_with_tag::<i32>(SIGNAL_TAG);
        rank1.send_with_tag(&payload(tag_a), tag_a);
    } else if world.rank() == 1 {
        let mut buf_a = [0i32; 3];
        let mut buf_b = [0i32; 3];
        multiple_scope(2, |scope, coll| {
            let from0 = world.process_at_rank(0);
            let index_a = coll.add(from0.immediate_receive_into_with_tag(scope, &mut buf_a, tag_a));
            let index_b = coll.add(from0.immediate_receive_into_with_tag(scope, &mut buf_b, tag_b));
            assert_eq!((index_a, index_b), (0, 1));

            let mut done = Vec::new();
            poll_some(coll, poll, &mut done);
            check_completion(&done, index_b, tag_b);

            world.process_at_rank(0).send_with_tag(&0i32, SIGNAL_TAG);
            done.clear();
            poll_some(coll, poll, &mut done);
            check_completion(&done, index_a, tag_a);

            // All requests have completed: MPI returns MPI_UNDEFINED.
            coll.wait_some(&mut done);
            assert!(
                done.is_empty(),
                "wait_some after completion must leave result empty"
            );
            coll.test_some(&mut done);
            assert!(
                done.is_empty(),
                "test_some after completion must leave result empty"
            );
            assert!(
                coll.wait_any().is_none(),
                "wait_any after completion must return None"
            );
            assert!(
                coll.test_any().is_none(),
                "test_any after completion must return None"
            );
        });
    }
}

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    if world.size() < 2 {
        return;
    }
    round(&world, WAIT_SOME_TAG_A, Poll::WaitSome);
    round(&world, TEST_SOME_TAG_A, Poll::TestSome);
    multiple_scope::<_, _, [i32; 3]>(0, |_scope, coll| {
        let mut done = Vec::new();
        coll.wait_some(&mut done);
        assert!(done.is_empty(), "wait_some on empty collection");
        coll.test_some(&mut done);
        assert!(done.is_empty(), "test_some on empty collection");
        assert!(coll.wait_any().is_none(), "wait_any on empty collection");
        assert!(coll.test_any().is_none(), "test_any on empty collection");
    });
    if world.rank() == 1 {
        println!("wait_some and test_some returned the status of the completed request");
    }
}
