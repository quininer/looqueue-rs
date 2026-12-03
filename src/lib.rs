#![no_std]
// An index travels with a node pointer through the queue, so either a pointer is wide enough to
// carry both, or the target must provide an atomic over a double-width integer to store the two
// side by side (see the `tagged` module). Where neither is given, nothing is exported.
#![cfg_attr(
    any(target_pointer_width = "64", all(target_pointer_width = "32", target_has_atomic = "64")),
    doc = include_str!("../CRATE_DOCS.md")
)]
#![cfg_attr(
    not(any(
        target_pointer_width = "64",
        all(target_pointer_width = "32", target_has_atomic = "64")
    )),
    doc = "**WARNING**: The algorithm implemented in this crate stores an index alongside a node \
           pointer, which requires atomics over node pointers and, where those are narrower than \
           64 bits, atomics over 64-bit integers as well. On all other architectures this crate \
           exports nothing at all."
)]
#![allow(unused_unsafe)]

extern crate alloc;
#[cfg(test)]
extern crate std;

#[cfg(any(
    target_pointer_width = "64",
    all(target_pointer_width = "32", target_has_atomic = "64")
))]
mod facade;

#[cfg(any(
    target_pointer_width = "64",
    all(target_pointer_width = "32", target_has_atomic = "64")
))]
pub use facade::{
    mpmc, mpsc, owned::OwnedQueue, refcount::DropResult, MAX_CONSUMERS, MAX_PRODUCERS,
};
