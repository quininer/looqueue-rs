//! Marked pointers, which use the otherwise unused lower bits of a node pointer to store an
//! additional tag value (the index of a slot within the node or a counter of operations).

// the atomics come from the crate's own re-exports, which are `loom`'s when model checking
use super::{AtomicPtr, Ordering, TAG_BITS};

/// A bitmask covering the bits reserved for the tag value.
const TAG_MASK: usize = (1 << TAG_BITS) - 1;
/// A bitmask covering the bits used by the pointer value itself.
const PTR_MASK: usize = !TAG_MASK;

/// A raw pointer to `T`, which stores an additional tag value within its [`TAG_BITS`] unused lower
/// bits.
///
/// Only the address of a pointer is ever altered, its provenance is retained throughout, including
/// while a value is stored in an [`AtomicTagPtr`].
///
/// # Invariants
///
/// A `TagPtr` may only contain pointers which are aligned to `2^TAG_BITS` (see
/// [`NODE_ALIGN`](crate::facade::NODE_ALIGN)) and tag values not exceeding that many bits, since
/// any other combination corrupts the pointer. A `TagPtr` must hence never be dereferenced before
/// it was [decomposed](TagPtr::decompose).
pub struct TagPtr<T> {
    inner: *mut T,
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
    /// Composes the given `ptr` and `tag` into a marked pointer.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `ptr` or `tag` occupy bits outside of their respective region.
    #[inline]
    #[track_caller]
    pub fn compose(ptr: *mut T, tag: usize) -> Self {
        debug_assert_eq!(ptr.addr() & TAG_MASK, 0, "the pointer has bits set in the tag region");
        debug_assert_eq!(tag & PTR_MASK, 0, "the tag exceeds the reserved tag bits");

        Self { inner: ptr.map_addr(|addr| addr | tag) }
    }

    /// Returns the same pointer with `value` added to its tag.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if the resulting tag value exceeds the reserved tag bits.
    #[inline]
    #[track_caller]
    pub fn add_tag(self, value: usize) -> Self {
        debug_assert!(self.decompose_tag() + value <= TAG_MASK, "the tag would overflow");

        Self { inner: self.inner.map_addr(|addr| addr + value) }
    }

    /// Returns the pointer and the tag value as a tuple.
    #[inline]
    pub fn decompose(self) -> (*mut T, usize) {
        (self.decompose_ptr(), self.decompose_tag())
    }

    /// Returns only the pointer, stripped of its tag.
    #[inline]
    pub fn decompose_ptr(self) -> *mut T {
        self.inner.map_addr(|addr| addr & PTR_MASK)
    }

    /// Returns only the tag value.
    #[inline]
    pub fn decompose_tag(self) -> usize {
        self.inner.addr() & TAG_MASK
    }
}

/// A [`TagPtr`] which can be shared and updated by multiple threads.
///
/// The tag is part of the address of the pointer stored in this atomic, so that the atomic merely
/// moves that (tagged) pointer around without ever dereferencing it.
#[repr(align(128))]
pub struct AtomicTagPtr<T> {
    raw: AtomicPtr<T>,
}

// SAFETY: the same requirements as for an `AtomicPtr` apply, since only a `*mut T` is stored
unsafe impl<T: Send> Send for AtomicTagPtr<T> {}
unsafe impl<T: Send> Sync for AtomicTagPtr<T> {}

/********** impl inherent *************************************************************************/

impl<T> AtomicTagPtr<T> {
    /// Returns a new atomic marked pointer.
    #[inline]
    pub fn new(ptr: TagPtr<T>) -> Self {
        Self { raw: AtomicPtr::new(ptr.inner) }
    }

    /// Loads the value of the atomic marked pointer.
    #[inline]
    pub fn load(&self, order: Ordering) -> TagPtr<T> {
        TagPtr { inner: self.raw.load(order) }
    }

    /// Stores `new` if the current value equals `current`, otherwise returns the current value.
    #[inline]
    pub fn compare_exchange(
        &self,
        current: TagPtr<T>,
        new: TagPtr<T>,
        (success, failure): (Ordering, Ordering),
    ) -> Result<TagPtr<T>, TagPtr<T>> {
        self.raw
            .compare_exchange(current.inner, new.inner, success, failure)
            .map(|_| current)
            .map_err(|actual| TagPtr { inner: actual })
    }

    /// Adds `value` to the current value (i.e. increments its tag), returning the previous value.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `value` could overflow into the pointer's bits.
    #[inline]
    #[track_caller]
    pub fn fetch_add(&self, value: usize, order: Ordering) -> TagPtr<T> {
        debug_assert!(value <= TAG_MASK, "the value would overflow into the pointer bits");

        TagPtr { inner: self.bump(value, order) }
    }

    /// Adds `value` to the address of the stored pointer, leaving its provenance untouched.
    #[cfg(not(loom))]
    fn bump(&self, value: usize, order: Ordering) -> *mut T {
        // SAFETY: only the tag bits, i.e. the address, are affected by the addition
        self.raw.fetch_byte_add(value, order)
    }

    /// Adds `value` to the address of the stored pointer, leaving its provenance untouched.
    ///
    /// `loom` provides no `fetch_byte_add`, so the very same unconditional read-modify-write on the
    /// address is expressed as an atomic update. Since `loom` implements an update as a loop of
    /// compare-and-swap operations, model checking explores a superset of the interleavings which a
    /// single hardware increment could give rise to.
    #[cfg(loom)]
    fn bump(&self, value: usize, order: Ordering) -> *mut T {
        self.raw.update(order, order, |ptr| ptr.wrapping_byte_add(value))
    }
}
