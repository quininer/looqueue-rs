//! Model checking of the queue algorithm with [`loom`].
//!
//! The models below explore the interleavings of the protocol's atomic operations. They are only
//! compiled when model checking, which also replaces the atomics with `loom`'s (see the `facade`
//! module) and reduces both the node size (`NodeSize::Mini`) and the number of slots a consumer
//! waits for before abandoning one (`CONSUME_WAIT_STEPS`), as each of those multiplies into the
//! number of states the model checker has to visit:
//!
//! ```text
//! RUSTFLAGS="--cfg loom" cargo test --release --lib
//! ```

use std::vec::Vec;

use loom::{model::Builder, thread};

use super::{mpmc, mpsc, NODE_SIZE};

/// The number of preemptions between two operations a model distinguishes interleavings for.
///
/// Without a bound the number of interleavings grows too fast to explore, since every single atomic
/// operation of the queue is a point at which the model scheduler may switch threads.
const PREEMPTION_BOUND: usize = 2;

/// The number of consecutive operations a thread performs in a model before it yields to the others.
///
/// The algorithm guarantees progress for the system as a whole, not for an individual operation,
/// which may have to be retried an unbounded number of times. A model would thus have executions of
/// unbounded length, so each loop is bounded here. No assertion depends on that bound: whatever a
/// thread did not obtain within its attempts is collected once the other threads have finished.
const ATTEMPTS: usize = 8;

/// Runs `f` as a model, exploring the interleavings of its atomic operations.
fn model<F>(f: F)
where
    F: Fn() + Send + Sync + 'static,
{
    let mut builder = Builder::new();
    builder.preemption_bound = Some(PREEMPTION_BOUND);
    builder.check(f);
}

/// Asserts that `elems` contains exactly the two elements of each of two producers, the elements of
/// each producer in the order they were inserted in.
///
/// The two producers are unordered with respect to each other, so nothing more can be asserted.
fn assert_contains_two_ordered_pairs(elems: &[i32]) {
    assert_eq!(elems.len(), 4);
    assert_eq!(elems.iter().filter(|&&x| x < 3).copied().collect::<Vec<_>>(), [1, 2]);
    assert_eq!(elems.iter().filter(|&&x| x > 2).copied().collect::<Vec<_>>(), [3, 4]);
}

/// Two producers inserting into the same node, followed by a single consumer draining the queue.
///
/// Exercises the reservation of slots through the tagged tail pointer and the concurrent, but
/// disjoint, writes to and reads from those slots.
#[test]
fn mpmc_concurrent_producers() {
    model(|| {
        let (tx1, rx) = mpmc::queue::<i32>();
        let tx2 = tx1.clone();

        let h1 = thread::spawn(move || {
            tx1.push_back(1);
            tx1.push_back(2);
        });
        let h2 = thread::spawn(move || {
            tx2.push_back(3);
            tx2.push_back(4);
        });

        h1.join().unwrap();
        h2.join().unwrap();

        // the queue must not have lost, duplicated or reordered anything
        let mut elems = Vec::new();
        while let Some(elem) = rx.pop_front() {
            elems.push(elem);
        }

        assert_contains_two_ordered_pairs(&elems);
    });
}

/// A single consumer contending with a producer, which necessarily makes the queue advance to a
/// second node and reclaim the first one.
///
/// Exercises the fast path, the abandonment of slots which were not written to yet, the advancement
/// of the head pointer, the counting of concluded operations and node reclamation.
#[test]
fn mpmc_consumer_overtakes_producer() {
    const COUNT: usize = NODE_SIZE + 2;

    model(|| {
        let (tx, rx) = mpmc::queue::<usize>();

        let producer = thread::spawn(move || {
            for i in 0..COUNT {
                tx.push_back(i);
            }
        });

        // a single consumer must observe all elements in the exact order they were inserted in, no
        // matter how many of its own operations have to be abandoned along the way
        let mut elems = Vec::with_capacity(COUNT);
        for _ in 0..ATTEMPTS {
            elems.extend(rx.pop_front());
        }

        producer.join().unwrap();

        while let Some(elem) = rx.pop_front() {
            elems.push(elem);
        }

        assert_eq!(elems, (0..COUNT).collect::<Vec<_>>());
    });
}

/// Two consumers contending for the same elements, only one of which can obtain a given element.
///
/// Exercises the empty check, the concurrent reservation of the head index, the exclusion of
/// consumers by the slot state and the counting of concluded dequeue operations, on which the
/// reclamation of a node depends.
#[test]
fn mpmc_concurrent_consumers() {
    model(|| {
        let (tx, rx) = mpmc::queue::<i32>();
        tx.push_back(1);
        tx.push_back(2);

        let handles = [(), ()].map(|_| {
            let rx = rx.clone();
            thread::spawn(move || {
                let mut obtained = Vec::new();
                for _ in 0..ATTEMPTS {
                    obtained.extend(rx.pop_front());
                }
                obtained
            })
        });

        // no element may be obtained twice, and none may be lost
        let mut elems = Vec::new();
        for handle in handles {
            elems.extend(handle.join().unwrap());
        }
        while let Some(elem) = rx.pop_front() {
            elems.push(elem);
        }

        elems.sort_unstable();
        assert_eq!(elems, [1, 2]);
    });
}

/// The single-consumer variant with two concurrent producers.
///
/// Exercises the same protocol on the tail side, but with a head pointer which is not shared, hence
/// requiring neither the counting of dequeue operations nor the resumption of halted checks.
#[test]
fn mpsc_concurrent_producers() {
    model(|| {
        let (tx1, rx) = mpsc::queue::<i32>();
        let tx2 = tx1.clone();

        let h1 = thread::spawn(move || {
            tx1.push_back(1);
            tx1.push_back(2);
        });
        let h2 = thread::spawn(move || {
            tx2.push_back(3);
            tx2.push_back(4);
        });

        h1.join().unwrap();
        h2.join().unwrap();

        let mut elems = Vec::new();
        while let Some(elem) = rx.pop_front() {
            elems.push(elem);
        }

        assert_contains_two_ordered_pairs(&elems);
    });
}
