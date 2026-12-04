//! Marked pointers, which store an index value together with a node pointer.
//!
//! An index (the index of a slot within a node, or a count of operations) accompanies a node pointer
//! through the queue's head and tail pointers, and where it is kept depends on the width of a
//! pointer:
//!
//! * On a target whose atomics are as wide as a pointer, the atomic word *is* the pointer, and a
//!   node pointer has bits to spare: nodes are aligned to `2^INDEX_BITS` (see
//!   [`NODE_ALIGN`](crate::facade::NODE_ALIGN)), which leaves exactly that many low bits free for
//!   the index. Only the address of a pointer is ever altered, so its provenance is retained
//!   throughout, including while a value rests in an [`AtomicTagPtr`].
//! * Where a pointer is too narrow to also carry an index, the two are stored side by side within a
//!   double-width atomic and nodes need no particular alignment. An integer cannot hold a pointer's
//!   provenance, which is why it is exposed when a value is stored and restored when it is loaded,
//!   the very thing [`expose_provenance`](pointer::expose_provenance) and
//!   [`with_exposed_provenance`](pointer::with_exposed_provenance) exist for.
//!
//! Both representations are bounded by the number of index bits: an index exceeding them would
//! either corrupt the node pointer or silently wrap. That this can never happen is what the maxima of
//! [`MAX_PRODUCERS`](crate::MAX_PRODUCERS) and [`MAX_CONSUMERS`](crate::MAX_CONSUMERS) exist for.
//!
//! The double-width representation costs two things a pointer-wide one does not: on a narrow target
//! there is no single instruction for the read-modify-write, and an address cannot keep its
//! provenance across an integer, which is why checking such a build with Miri cannot use
//! `-Zmiri-strict-provenance` (the exposed-provenance model, which Miri applies by default, is what
//! this representation is written against).

// the narrow representation stores a node address next to an index, so it needs neither a pointer
// type nor a provenance to keep
#[cfg(not(target_pointer_width = "64"))]
use core::{marker::PhantomData, ptr};

#[cfg(target_pointer_width = "64")]
use super::AtomicPtr;
#[cfg(not(target_pointer_width = "64"))]
use super::AtomicU64;
use super::{Ordering, INDEX_BITS};

/// A bitmask covering the bits reserved for an index value.
const INDEX_MASK: usize = ((0x1_u64 << INDEX_BITS) - 1) as usize;
/// A bitmask covering the bits used by the node address itself.
#[cfg(target_pointer_width = "64")]
const ADDRESS_MASK: usize = !INDEX_MASK;

/// A raw pointer to `T`, together with an index value.
///
/// # Invariants
///
/// The index must not exceed the [reserved bits](INDEX_MASK); `compose` and `add_tag` assert that in
/// debug builds, since an index which did exceed them corrupts the node pointer on the first and
/// wraps around on the second of the two representations described in the module documentation.
pub struct TagPtr<T> {
    ptr: *mut T,
    index: usize,
}

/********** impl Clone ****************************************************************************/

impl<T> Clone for TagPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/********** impl Copy *****************************************************************************/

impl<T> Copy for TagPtr<T> {}

/********** impl inherent *************************************************************************/

impl<T> TagPtr<T> {
    /// Composes the given `ptr` and `index` into a marked pointer.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `index` occupies bits outside of the reserved ones.
    #[inline]
    #[track_caller]
    pub fn compose(ptr: *mut T, index: usize) -> Self {
        // compared within a wider type: on a target where an index has a half of a double-width word
        // for itself, the reserved bits span all of `usize`
        debug_assert!(
            (index as u64) <= INDEX_MASK as u64,
            "the index exceeds the reserved index bits"
        );

        Self { ptr, index }
    }

    /// Returns the same pointer with `value` added to its index.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if the resulting index exceeds the reserved bits.
    #[inline]
    #[track_caller]
    pub fn add_tag(self, value: usize) -> Self {
        debug_assert!(
            ((self.index + value) as u64) <= INDEX_MASK as u64,
            "the index would overflow"
        );

        Self { index: self.index + value, ..self }
    }

    /// Returns the pointer and the index value as a tuple.
    #[inline]
    pub fn decompose(self) -> (*mut T, usize) {
        (self.ptr, self.index)
    }

    /// Returns only the pointer.
    #[inline]
    pub fn decompose_ptr(self) -> *mut T {
        self.ptr
    }

    /// Returns only the index value.
    #[inline]
    pub fn decompose_tag(self) -> usize {
        self.index
    }
}

/// A [`TagPtr`] which can be shared and updated by multiple threads.
#[repr(align(128))]
pub struct AtomicTagPtr<T> {
    #[cfg(target_pointer_width = "64")]
    raw: AtomicPtr<T>,
    #[cfg(not(target_pointer_width = "64"))]
    raw: AtomicU64,
    // where a node address is all the atomic word can store, the referred-to type is not stored but
    // merely tracked: it determines which pointer the address is an address *of*
    #[cfg(not(target_pointer_width = "64"))]
    node: PhantomData<*mut T>,
}

// SAFETY: the same requirements as for an `AtomicPtr` apply, since only a node pointer and an index
// are stored
unsafe impl<T: Send> Send for AtomicTagPtr<T> {}
unsafe impl<T: Send> Sync for AtomicTagPtr<T> {}

/********** impl inherent *************************************************************************/

impl<T> AtomicTagPtr<T> {
    /// Returns a new atomic marked pointer.
    #[inline]
    pub fn new(ptr: TagPtr<T>) -> Self {
        Self::init(ptr)
    }

    /// Loads the value of the atomic marked pointer.
    #[inline]
    pub fn load(&self, order: Ordering) -> TagPtr<T> {
        self.read(order)
    }

    /// Stores `new` if the current value equals `current`, otherwise returns the current value.
    #[inline]
    pub fn compare_exchange(
        &self,
        current: TagPtr<T>,
        new: TagPtr<T>,
        (success, failure): (Ordering, Ordering),
    ) -> Result<TagPtr<T>, TagPtr<T>> {
        self.exchange(current, new, (success, failure)).map(|()| current)
    }

    /// Adds `value` to the current value (i.e. increments its index), returning the previous value.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `value` could overflow out of the reserved index bits.
    #[inline]
    #[track_caller]
    pub fn fetch_add(&self, value: usize, order: Ordering) -> TagPtr<T> {
        debug_assert!(
            (value as u64) <= INDEX_MASK as u64,
            "the value would overflow out of the index bits"
        );

        self.bump(value, order)
    }
}

// An index shares the atomic word with the node pointer: it occupies the low `INDEX_BITS` of it,
// which nodes are aligned to leave free, and which the debug assertions below therefore check.
#[cfg(target_pointer_width = "64")]
impl<T> AtomicTagPtr<T> {
    fn init(ptr: TagPtr<T>) -> Self {
        Self { raw: AtomicPtr::new(Self::fold(ptr)) }
    }

    fn read(&self, order: Ordering) -> TagPtr<T> {
        Self::unfold(self.raw.load(order))
    }

    fn exchange(
        &self,
        current: TagPtr<T>,
        new: TagPtr<T>,
        (success, failure): (Ordering, Ordering),
    ) -> Result<(), TagPtr<T>> {
        self.raw
            .compare_exchange(Self::fold(current), Self::fold(new), success, failure)
            .map(|_| ())
            .map_err(Self::unfold)
    }

    /// Adds `value` to the address of the stored pointer, leaving its provenance untouched.
    #[cfg(not(loom))]
    fn bump(&self, value: usize, order: Ordering) -> TagPtr<T> {
        Self::unfold(self.raw.fetch_byte_add(value, order))
    }

    /// Adds `value` to the address of the stored pointer, leaving its provenance untouched.
    ///
    /// `loom` provides no `fetch_byte_add`, so the very same unconditional read-modify-write on the
    /// address is expressed as an atomic update. Since `loom` implements an update as a loop of
    /// compare-and-swap operations, model checking explores a superset of the interleavings that a
    /// single hardware `fetch_add` could give rise to.
    #[cfg(loom)]
    fn bump(&self, value: usize, order: Ordering) -> TagPtr<T> {
        Self::unfold(self.raw.update(order, order, |ptr| ptr.wrapping_byte_add(value)))
    }

    /// Moves the index into the free bits of the node pointer.
    #[inline]
    #[track_caller]
    fn fold(ptr: TagPtr<T>) -> *mut T {
        debug_assert_eq!(
            ptr.ptr.addr() & INDEX_MASK,
            0,
            "the pointer has bits set in the index region"
        );

        ptr.ptr.map_addr(|addr| addr | ptr.index)
    }

    /// Splits an address into the node pointer and the index within its free bits.
    #[inline]
    fn unfold(address: *mut T) -> TagPtr<T> {
        TagPtr {
            ptr: address.map_addr(|addr| addr & ADDRESS_MASK),
            index: address.addr() & INDEX_MASK,
        }
    }
}

// An index cannot share the atomic word with a node pointer any more, so the two are stored next to
// each other within a double-width atomic: the address in the low, the index in the high half. The
// address bits are exact, hence no alignment is required of a node, and an index which overflowed
// would wrap around rather than corrupt the pointer.
#[cfg(not(target_pointer_width = "64"))]
impl<T> AtomicTagPtr<T> {
    /// The number of bits within the atomic word which hold the node address; an index occupies
    /// everything above them.
    const ADDRESS_BITS: u32 = usize::BITS;

    fn init(ptr: TagPtr<T>) -> Self {
        Self { raw: AtomicU64::new(Self::fold(ptr)), node: PhantomData }
    }

    fn read(&self, order: Ordering) -> TagPtr<T> {
        Self::unfold(self.raw.load(order))
    }

    fn exchange(
        &self,
        current: TagPtr<T>,
        new: TagPtr<T>,
        (success, failure): (Ordering, Ordering),
    ) -> Result<(), TagPtr<T>> {
        self.raw
            .compare_exchange(Self::fold(current), Self::fold(new), success, failure)
            .map(|_| ())
            .map_err(Self::unfold)
    }

    fn bump(&self, value: usize, order: Ordering) -> TagPtr<T> {
        let increment = (value as u64) << Self::ADDRESS_BITS;
        Self::unfold(self.raw.fetch_add(increment, order))
    }

    /// Moves the index into the upper half of the atomic word, exposing the pointer's provenance.
    #[inline]
    fn fold(ptr: TagPtr<T>) -> u64 {
        (ptr.index as u64) << Self::ADDRESS_BITS | ptr.ptr.expose_provenance() as u64
    }

    /// Restores a node pointer from its address, which is where its provenance was exposed.
    #[inline]
    fn unfold(word: u64) -> TagPtr<T> {
        let address = (word & (u64::MAX >> (u64::BITS - Self::ADDRESS_BITS))) as usize;

        TagPtr {
            ptr: unsafe { ptr::with_exposed_provenance_mut(address) },
            index: (word >> Self::ADDRESS_BITS) as usize,
        }
    }
}

// a stress test with real threads requires real atomics (`not(loom)`), unlike the models
#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::facade::{Node, ReuseNode};

    /// Beyond the largest value representable in the index bits an index no longer denotes a slot of
    /// the node it accompanies, which is why the maxima of [`MAX_PRODUCERS`](crate::MAX_PRODUCERS)
    /// and [`MAX_CONSUMERS`](crate::MAX_CONSUMERS) exist (see `NodeProperties`).
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn an_overflown_index_corrupts_the_node_pointer() {
        let reuse = ReuseNode::new();
        let node = Node::<()>::aligned_alloc(&reuse);

        let atomic = AtomicTagPtr::new(TagPtr::compose(node, INDEX_MASK - 1));

        // both increments up to the largest representable index leave the pointer intact
        assert_eq!(atomic.fetch_add(1, Ordering::Relaxed).decompose_ptr(), node);
        assert_eq!(atomic.fetch_add(1, Ordering::Relaxed).decompose_ptr(), node);

        // the third one observes an index which had overflowed into the pointer bits: the index has
        // wrapped around and the node pointer has silently become a different one
        let overflowed = atomic.fetch_add(1, Ordering::Relaxed);
        assert_eq!(overflowed.decompose_tag(), 0);
        assert_ne!(overflowed.decompose_ptr(), node);

        // SAFETY: the node was allocated by `aligned_alloc` above and is not referenced anymore
        unsafe { Node::dealloc(node, &reuse) };
    }

    /// Where an index has a half of the atomic word for itself, overflowing it cannot corrupt the
    /// pointer: the address bits are untouched.
    #[cfg(not(target_pointer_width = "64"))]
    #[test]
    fn an_overflown_index_wraps_around() {
        let reuse = ReuseNode::new();
        let node = Node::<()>::aligned_alloc(&reuse);

        let atomic = AtomicTagPtr::new(TagPtr::compose(node, INDEX_MASK));

        // the increment which overflows the index observes the largest representable index, ..
        let overflowing = atomic.fetch_add(1, Ordering::Relaxed);
        assert_eq!(overflowing.decompose_tag(), INDEX_MASK);
        assert_eq!(overflowing.decompose_ptr(), node);

        // .. and the wrapped index does not carry into the address
        let wrapped = atomic.load(Ordering::Relaxed);
        assert_eq!(wrapped.decompose_tag(), 0);
        assert_eq!(wrapped.decompose_ptr(), node);

        // SAFETY: the node was allocated by `aligned_alloc` above and is not referenced anymore
        unsafe { Node::dealloc(node, &reuse) };
    }
}
