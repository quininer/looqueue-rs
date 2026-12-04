//! Counts the allocations of a workload which keeps filling and draining nodes, which the throughput
//! benchmarks do not measure: `benches/mpmc.rs` pushes into a queue that is full, so its nodes are
//! neither created nor reclaimed.
//!
//! Every element occupies a slot of a node until it is popped, so `ELEMENTS` elements pass through
//! `ELEMENTS / NODE_SIZE` nodes, each of which is reclaimed once the last operation on it concluded.
//! Without keeping a node's memory for the next one, that is an allocation and a deallocation per
//! node - by a thread other than the one which allocated it, in the concurrent case.
//!
//! The fastest of `ROUNDS` rounds is reported, since the others were disturbed by whatever else the
//! machine was doing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, counting the blocks it hands out.
struct Counting;

impl Counting {
    /// Returns the number of blocks allocated so far.
    fn allocations() -> usize {
        ALLOCATIONS.load(Ordering::Relaxed)
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        DEALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const ELEMENTS: usize = 4_000_000;
const ROUNDS: usize = 5;

fn main() {
    // an argument selects one of the workloads, for measuring it on its own
    let selected = std::env::args().nth(1);

    for (name, workload) in
        [("single", single_thread as fn(usize)), ("cross", cross_thread as fn(usize))]
    {
        if selected.as_deref().is_some_and(|filter| filter != name) {
            continue;
        }

        let (time, allocations) = best_of(workload);

        println!(
            "{name}: {:>6.1} ns/element, {allocations} allocations (best of {ROUNDS} of {ELEMENTS} elements)",
            time.as_nanos() as f64 / ELEMENTS as f64,
        );
    }
}

/// Runs `workload` `ROUNDS` times, returning the shortest run and the allocations it needed.
fn best_of(workload: fn(usize)) -> (Duration, usize) {
    let mut best = None;

    for _ in 0..ROUNDS {
        let run = measure(workload);
        best = Some(match best {
            Some((time, _)) if time <= run.0 => best.unwrap(),
            _ => run,
        });
    }

    best.unwrap()
}

/// Runs `workload`, returning the time taken and the number of blocks the allocator had to hand out.
fn measure(workload: fn(usize)) -> (Duration, usize) {
    // nothing but the queue's own memory is allocated while the elements are moving
    let before = Counting::allocations();
    let start = Instant::now();

    workload(ELEMENTS);

    let elapsed = start.elapsed();

    (elapsed, Counting::allocations() - before)
}

/// Pushes and pops an element in lockstep, which reclaims a node as soon as it is filled.
fn single_thread(elements: usize) {
    let (tx, rx) = loo::mpsc::queue::<usize>();

    for i in 0..elements {
        tx.push_back(i);
        let _ = rx.pop_front();
    }
}

/// Pushes and pops from separate threads, so that a node is released by the consuming thread and
/// needed again by the producing one.
fn cross_thread(elements: usize) {
    let (tx, rx) = loo::mpsc::queue::<usize>();

    std::thread::scope(|scope| {
        scope.spawn(move || {
            for i in 0..elements {
                tx.push_back(i);
            }
        });

        let mut popped = 0;
        while popped < elements {
            match rx.pop_front() {
                Some(_) => popped += 1,
                None => std::hint::spin_loop(),
            }
        }
    });
}
