#![no_std]
// An index travels with a node pointer through the queue, so either a pointer is wide enough to
// carry both, or the target must provide an atomic over a double-width integer to store the two
// side by side (see the `tagged` module). Targets without either representation are rejected at
// compile time.
#![cfg_attr(
    any(target_pointer_width = "64", all(target_pointer_width = "32", target_has_atomic = "64")),
    doc = include_str!("../CRATE_DOCS.md")
)]
#![allow(unused_unsafe)]

extern crate alloc;
#[cfg(test)]
extern crate std;

/// Defines a constructor function, `const` unless model checking: unlike the atomics of `core`,
/// those of `loom` cannot be constructed within a `const` context, so the constructors of nodes,
/// slots and control blocks can only be `const` in an actual build. Their bodies are written once
/// and emitted for either configuration.
macro_rules! ctor {
    ($(#[$attr:meta])* $vis:vis fn $name:ident $($tail:tt)*) => {
        $(#[$attr])*
        #[cfg(not(loom))]
        $vis const fn $name $($tail)*

        $(#[$attr])*
        #[cfg(loom)]
        $vis fn $name $($tail)*
    };
}

pub mod mpmc;
pub mod mpsc;

mod owned;
mod refcount;

#[cfg(all(test, loom))]
mod model;
mod slot;
mod tagged;

use alloc::alloc::Layout;
use core::{fmt, mem::ManuallyDrop, ptr};

// Every atomic is taken from `loom` when model checking (i.e. when compiling with `--cfg loom`), so
// that the model checker observes each and every access, and from `core` otherwise.
#[cfg(not(loom))]
pub(crate) use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU8, Ordering};
#[cfg(loom)]
pub(crate) use loom::sync::atomic::{AtomicPtr, AtomicU32, AtomicU8, Ordering};

// where a pointer is too narrow to also carry an index, a double-width atomic stores the two
#[cfg(all(not(loom), not(target_pointer_width = "64"), target_has_atomic = "64"))]
pub(crate) use core::sync::atomic::AtomicU64;
#[cfg(all(loom, not(target_pointer_width = "64"), target_has_atomic = "64"))]
pub(crate) use loom::sync::atomic::AtomicU64;

use slot::Slot;
use tagged::{AtomicTagPtr, TagPtr};

macro_rules! rel_rlx {
    () => {
        (Ordering::Release, Ordering::Relaxed)
    };
}

// TODO: currently, this is a static setting; ideally queues should be const-generic
// over a compile time `NodeSize` parameter
//
// Model checking explores the state space of the algorithm rather than of one particular
// configuration, so the smallest node size is used, which also bounds the number of concurrent
// producers and consumers that a model has to consider.
#[cfg(not(loom))]
const DEFAULT_SIZE: NodeSize = NodeSize::Tiny;
#[cfg(loom)]
const DEFAULT_SIZE: NodeSize = NodeSize::Mini;

/// The maximum number of producer handles that may exist at the same time for a single
/// [`mpsc`](crate::mpsc) or [`mpmpc`](crate::mpmc) queue.
pub const MAX_PRODUCERS: usize = DEFAULT_SIZE.properties().max_producers();
/// The maximum number of consumer handles that may exist at the same time for a single
/// [`mpmpc`](crate::mpmc) queue.
pub const MAX_CONSUMERS: usize = DEFAULT_SIZE.properties().max_consumers();

/// The number of bits available to represent an index.
const INDEX_BITS: usize = DEFAULT_SIZE.properties().index_bits();
/// The number of elements (slots) in each node.
const NODE_SIZE: usize = DEFAULT_SIZE.size();
/// The memory alignment required for each node, so that a node pointer leaves the index bits free.
#[cfg(target_pointer_width = "64")]
const NODE_ALIGN: usize = DEFAULT_SIZE.properties().alignment();
/// Where an index has a half of a double-width atomic word for itself, a node pointer keeps every
/// one of its bits and no alignment beyond the natural one is required.
#[cfg(not(target_pointer_width = "64"))]
const NODE_ALIGN: usize = 1;

#[allow(unused)]
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeSize {
    /// An artificially small node, only used to keep the state space of model checking tractable.
    #[cfg(loom)]
    Mini = 4,
    Tiny = 32,
    Small = 64,
    Medium = 128,
    Large = 1024,
}

impl NodeSize {
    const fn properties(self) -> NodeProperties {
        let (tag_bits, size) = (12, self as usize);
        match self {
            #[cfg(loom)]
            Self::Mini => NodeProperties { tag_bits: 4, size },
            Self::Tiny => NodeProperties { tag_bits: 9, size },
            Self::Small => NodeProperties { tag_bits, size },
            Self::Medium => NodeProperties { tag_bits, size },
            Self::Large => NodeProperties { tag_bits, size },
        }
    }

    const fn size(self) -> usize {
        self.properties().size
    }
}

struct NodeProperties {
    /// The number of bits a node pointer would leave free for an index, were the two sharing one
    /// atomic word (see the `tagged` module).
    tag_bits: usize,
    size: usize,
}

impl NodeProperties {
    /// The alignment a node must have, so that its pointer leaves the index bits free.
    #[cfg(target_pointer_width = "64")]
    const fn alignment(&self) -> usize {
        0x1 << self.tag_bits
    }

    // The following two limits are those of Lemma 5.2.1 and Lemma 5.2.2 in [1]: since an index is
    // only ever incremented by an operation, at most `P + N` (respectively `2 * C + N`) distinct
    // values can be observed for the enqueue (dequeue) index, where `P`/`C` is the number of
    // concurrent producers/consumers and `N` the number of slots. An overflow of the index is thus
    // impossible for
    //
    //     P <= 2^B - N - 1    and    C <= (2^B - N - 1) / 2
    //
    // where `B` is the number of index bits. The maxima below are exactly those bounds, and they are
    // verified for every node size by the assertion at the end of this module.
    const fn max_producers(&self) -> usize {
        // the bounds are computed within a wider type, since the index bits may span all of `usize`
        ((0x1_u64 << self.index_bits()) - self.size as u64 - 1) as usize
    }

    const fn max_consumers(&self) -> usize {
        ((0x1_u64 << self.index_bits()) - self.size as u64 - 1) as usize / 2
    }

    /// The number of bits which are available to an index: those a node pointer leaves free where an
    /// index shares the atomic word with it, and those of the half of a double-width word it has for
    /// itself otherwise (see the `tagged` module).
    const fn index_bits(&self) -> usize {
        if cfg!(target_pointer_width = "64") {
            self.tag_bits
        } else {
            usize::BITS as usize
        }
    }
}

// Verify that no index value observable by an operation can overflow out of the index bits, i.e.
// that the maxima of `max_producers` and `max_consumers` really do imply the safety property proven
// in section 5.2 of [1]. This is a property of the constants alone, hence it is checked at compile
// time rather than by a test, which could only ever exhibit one particular scheduling. The check
// covers every node size; the first one to violate it is reported by the compiler as failing to
// evaluate this block.
const _: () = {
    let sizes = [
        #[cfg(loom)]
        NodeSize::Mini,
        NodeSize::Tiny,
        NodeSize::Small,
        NodeSize::Medium,
        NodeSize::Large,
    ];

    let mut i = 0;
    while i < sizes.len() {
        let props = sizes[i].properties();

        assert!(
            props.max_producers() as u64 + (props.size as u64) < 0x1_u64 << props.index_bits(),
            "the enqueue index could overflow out of the index bits"
        );
        assert!(
            2 * props.max_consumers() as u64 + (props.size as u64) < 0x1_u64 << props.index_bits(),
            "the dequeue index could overflow out of the index bits"
        );

        i += 1;
    }
};

/// An array-node which forms the building block for the linked-list based queues.
// TODO: Node<T, const S: NodeSize = NodeSize::Small>
struct Node<T> {
    /// The array of elements (slots) and their respective state.
    slots: [Slot<T>; NODE_SIZE],
    /// The control block keeping track of the operations referencing this node.
    control: ControlBlock,
    /// The pointer to the next node in the linked-list.
    next: AtomicPtr<Node<T>>,
}

impl<T: fmt::Debug> Node<T> {
    pub(crate) fn as_dbg_view(&self) -> impl fmt::Debug + '_ {
        struct NodeView<'a, T>(&'a Node<T>);

        impl<T: fmt::Debug> fmt::Debug for NodeView<'_, T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "[")?;
                let mut is_first = true;
                for slot in &self.0.slots {
                    // SAFETY: the mutable reference ensures no concurrent access
                    if let Some(elem) = unsafe { slot.inspect_unsync() } {
                        if is_first {
                            write!(f, "{:?}", elem)?;
                            is_first = false;
                        } else {
                            write!(f, ", {:?}", elem)?;
                        }
                    }
                }

                write!(f, "]")
            }
        }

        NodeView(self)
    }
}

impl<T> Node<T> {
    /// The number of bits to right-shift in order to extract the observed final operations count.
    const SHIFT: u32 = 16;
    /// The bitmask to extract the current count (lower bits) of concluded operations.
    const MASK: u32 = 0xFFFF;

    // FIXME: use inline-const once stable
    // a `const` item is inlined at each use, so no two slots ever share the atomics this creates,
    // which is all the repetition in `new_slots` requires
    #[allow(clippy::declare_interior_mutable_const)]
    #[cfg(not(loom))]
    const SLOT: Slot<T> = Slot::new();

    // Returns an array of new, uninitialized slots.
    ctor! {
        fn new_slots() -> [Slot<T>; NODE_SIZE] {
            // `loom`'s atomics cannot be constructed within a `const` context, which leaves no
            // constant value to replicate an array of them from
            #[cfg(not(loom))]
            {
                [Self::SLOT; NODE_SIZE]
            }

            #[cfg(loom)]
            {
                core::array::from_fn(|_| Slot::new())
            }
        }
    }

    ctor! {
        /// Creates a new node of uninitialized slots.
        fn new() -> Self {
            Self {
                slots: Self::new_slots(),
                control: ControlBlock::new(),
                next: AtomicPtr::new(ptr::null_mut()),
            }
        }
    }

    ctor! {
        /// Creates a node with `elem` in the first slot and all remaining slots uninitialized.
        fn with_first(elem: T) -> Self {
            let mut slots = Self::new_slots();
            slots[0] = Slot::with(elem);

            Self {
                slots,
                control: ControlBlock::new(),
                next: AtomicPtr::new(ptr::null_mut()),
            }
        }
    }

    /// Creates a node with `elem` *tentatively* in the first slot and all remaining slots
    /// uninitialized.
    ///
    /// # Safety
    ///
    /// The caller must subsequently either decide to either finalize the write and discard
    /// (w/o dropping) `elem` or to discard the returned node.
    unsafe fn with_tentative_first(elem: &ManuallyDrop<T>) -> Self {
        let mut slots = Self::new_slots();
        slots[0] = unsafe { Slot::with_tentative(elem) };

        Self { slots, control: ControlBlock::new(), next: AtomicPtr::new(ptr::null_mut()) }
    }

    /// Allocates memory for storing a [`Node`] aligned to [`NODE_ALIGN`] and initializes it with
    /// [`new`](Node::new).
    fn aligned_alloc(reuse: &ReuseNode<T>) -> *mut Self {
        let ptr = Self::aligned_alloc_uninit(reuse);
        unsafe {
            ptr.write(Self::new());
            ptr
        }
    }

    /// Allocates memory for storing a [`Node`] aligned to [`NODE_ALIGN`] and initializes it with
    /// [`with_first`](Node::with_first).
    fn aligned_alloc_with(elem: T, reuse: &ReuseNode<T>) -> *mut Self {
        let ptr = Self::aligned_alloc_uninit(reuse);
        unsafe {
            ptr.write(Self::with_first(elem));
            ptr
        }
    }

    /// Allocates memory for storing a [`Node`] aligned to [`NODE_ALIGN`] and initializes it with
    /// [`with_tentative_first`](Node::with_tentative_first).
    ///
    /// # Safety
    ///
    /// See [`with_tentative_first`](Node::with_tentative_first).
    unsafe fn aligned_alloc_with_tentative(
        elem: &ManuallyDrop<T>,
        reuse: &ReuseNode<T>,
    ) -> *mut Self {
        let ptr = Self::aligned_alloc_uninit(reuse);
        unsafe {
            ptr.write(Self::with_tentative_first(elem));
            ptr
        }
    }

    /// Returns memory for storing a [`Node`] aligned to [`NODE_ALIGN`], leaving it uninitialized:
    /// either the block a queue kept for reuse, or newly allocated memory.
    fn aligned_alloc_uninit(reuse: &ReuseNode<T>) -> *mut Self {
        if let Some(node) = reuse.take() {
            return node;
        }

        let layout = Layout::new::<Self>().align_to(NODE_ALIGN).unwrap();
        let ptr: *mut Self = unsafe { alloc::alloc::alloc(layout) }.cast();
        if ptr.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }

        ptr
    }

    /// Stores `next` as the successor of this node, without performing an atomic access, the caller
    /// having unique access to the node.
    fn set_next_unsync(&mut self, next: *mut Self) {
        #[cfg(not(loom))]
        {
            *self.next.get_mut() = next;
        }

        // `loom` tracks the contents of its atomics, which is why access is only granted mutably
        // through a closure
        #[cfg(loom)]
        self.next.with_mut(|ptr| *ptr = next);
    }

    /// Returns the successor of this node, without performing an atomic access, the caller having
    /// unique access to the node.
    fn next_unsync(&mut self) -> *mut Self {
        #[cfg(not(loom))]
        {
            *self.next.get_mut()
        }

        #[cfg(loom)]
        {
            self.next.with_mut(|ptr| *ptr)
        }
    }

    /// Iterates all slots in `node` starting from `start_idx` and checks, if each slot has been
    /// [consumed](CONSUMED) yet.
    ///
    /// If any slot is found to have **not** yet been consumed, i.e., there is either a pending
    /// produce or consume operation, the function atomically sets the [`CONTINUE`] bit in the
    /// slot's state mask and returns without checking the remaining slots.
    ///
    /// If the const generic `RECLAIM` parameter is set to `true` and the function succeeds in
    /// checking up to the last slot, the function atomically sets the appropriate bit in the node's
    /// control block and de-allocates the block, if it determines all reclamation conditions to be
    /// met.
    ///
    /// The const generic `RECLAIM` parameter should only be set to `false`, if it is certain, that
    /// the final check can not possibly succeed.
    ///
    /// # Safety
    ///
    /// - must only be called by a single initiator thread or by threads, that detect the
    ///   [`CONTINUE`] bit in their currently processed slot's state mask (with follow on index)
    /// - must never be called concurrently with other threads or repeatedly
    /// - `node` must be non-null and live
    // FIXME: RECLAIM should default to `true` (requires const generic default parameters)
    unsafe fn check_slots_and_try_reclaim<const RECLAIM: bool>(
        node: *mut Self,
        start_idx: usize,
        reuse: &ReuseNode<T>,
    ) {
        // iterate all slots from `start_idx` on and check if they have been consumed
        // SAFETY: the shared reference to the node's slots is valid, since `node` is live
        let slots = unsafe { &(*node).slots };
        for slot in slots[start_idx..].iter() {
            if !slot.is_consumed() && !slot.set_continue_bit() {
                return;
            }
        }

        // SAFETY: after all slots have been checked exactly once and were determined to be consumed
        // it is sound to set the appropriate bit and potentially reclaim the node
        unsafe {
            Self::set_flag_and_try_reclaim::<{ ControlBlock::DRAINED_SLOTS }, RECLAIM>(node, reuse)
        };
    }

    /// Increases the current count (low 16 bit) of concluded (slow-path/advance tail) push
    /// operations and sets the final count (high 16 bit), if `final_count` is not `None`.
    ///
    /// If the operation determines, that the respective push operation is the final operation
    /// to access the node it is subsequently de-allocated.
    ///
    /// # Safety
    ///
    /// The given `node` pointer must be..
    ///
    /// 1. allocated by the same allocator used to de-allocate it (currently the global allocator)
    /// 2. live & non-null
    /// 3. correctly aligned to [`NODE_ALIGN`](crate::NODE_ALIGN)
    unsafe fn count_push_and_try_reclaim(
        node: *mut Self,
        final_count: Option<u32>,
        reuse: &ReuseNode<T>,
    ) {
        let mask = match final_count {
            // set the final count AND increment the current count
            Some(final_count) => (final_count << Self::SHIFT) + 1,
            // only increment the current count
            None => 1,
        };

        // SAFETY: node deref is required to be safe by fn safety invariants
        let prev_mask = unsafe { (*node).control.push_count.fetch_add(mask, Ordering::Relaxed) };
        let curr_count = (prev_mask & Self::MASK) + 1;

        // use either provided final count or the final count extracted from the loaded mask
        if curr_count == final_count.unwrap_or(prev_mask >> Self::SHIFT) {
            // SAFETY: curr_count is never zero, it can only be equal to the final count once that
            // has been set, i.e. when all counted operations are finished
            unsafe {
                Self::set_flag_and_try_reclaim::<{ ControlBlock::TAIL_ADVANCED }, true>(node, reuse)
            };
        }
    }

    /// Increases the current count (low 16 bit) of concluded (slow-path/advance head) pop
    /// operations and sets the final count (high 16 bit), if `final_count` is not `None`.
    ///
    /// If the operation determines, that the respective pop operation is the final operation
    /// to access the node it is subsequently de-allocated.
    ///
    /// # Safety
    ///
    /// The given `node` pointer must be..
    ///
    /// 1. allocated by the same allocator used to de-allocate it (currently the global allocator)
    /// 2. live & non-null
    /// 3. correctly aligned to [`NODE_ALIGN`]
    unsafe fn count_pop_and_try_reclaim(
        node: *mut Self,
        final_count: Option<u32>,
        reuse: &ReuseNode<T>,
    ) {
        let mask = match final_count {
            // set the final count AND increment the current count
            Some(final_count) => (final_count << Self::SHIFT) + 1,
            // only increment the current count
            None => 1,
        };

        // SAFETY: node deref is required to be safe by fn safety invariants
        let prev_mask = unsafe { (*node).control.pop_count.fetch_add(mask, Ordering::Relaxed) };
        let curr_count = (prev_mask & Self::MASK) + 1;

        // use either provided final count or the final count extracted from the loaded mask
        if curr_count == final_count.unwrap_or(prev_mask >> Self::SHIFT) {
            unsafe {
                Self::set_flag_and_try_reclaim::<{ ControlBlock::HEAD_ADVANCED }, true>(node, reuse)
            };
        }
    }

    /// Sets the const generic `BIT` flag in the `node`'s control block.
    ///
    /// When `RECLAIM` is `true` it then de-allocates the node, if it has become reclaimable after
    /// setting the flag.
    // FIXME: RECLAIM should default to `true` (requires stable const generic default parameters)
    unsafe fn set_flag_and_try_reclaim<const BIT: u8, const RECLAIM: bool>(
        node: *mut Self,
        reuse: &ReuseNode<T>,
    ) {
        let flags = (*node).control.reclaim_flags.fetch_add(BIT, Ordering::AcqRel);
        if RECLAIM && ControlBlock::is_reclaimable::<BIT>(flags) {
            // SAFETY: when all three bits are set there can be no further operations that may
            // access the node
            unsafe { Self::dealloc(node, reuse) };
        }
    }

    /// Hands `node`'s memory to `reuse`, which keeps a single block for the next node, and only
    /// de-allocates it if another block is being kept already.
    ///
    /// # Safety
    ///
    /// The same safety requirements as for [`dealloc`](alloc::dealloc) apply. In addition, `node`
    /// must point to a node that is aligned to [`NODE_ALIGN`], and no thread may access it any
    /// further - the very condition which makes it valid to hand the block to [`ReuseNode`].
    unsafe fn dealloc(node: *mut Self, reuse: &ReuseNode<T>) {
        if !reuse.offer(node) {
            unsafe { Self::free(node) };
        }
    }

    /// Returns `node`'s memory to the allocator.
    ///
    /// # Safety
    ///
    /// See [`dealloc`](Node::dealloc).
    unsafe fn free(node: *mut Self) {
        let layout = Layout::new::<Self>().align_to(NODE_ALIGN).unwrap();
        alloc::alloc::dealloc(node.cast(), layout);
    }
}

/// A single block of node memory which a queue keeps instead of returning to the allocator.
///
/// The block is handed out again as soon as it is released, which can not let an old (pointer,
/// index) value meet a new node by coincidence: a value naming a node exists only in an operation
/// which has not marked itself concluded yet (see [`Node::count_push_and_try_reclaim`]), and until
/// every operation on a node has, that node is not reclaimable and its block is not here.
///
/// Keeping a block avoids the least direct path an allocator has to offer: node memory is aligned to
/// [`NODE_ALIGN`] so that a node pointer leaves the index bits free, and a node is released by
/// whichever thread observed the last operation on it, which is rarely the thread needing a node
/// next.
///
/// The cache sits out of the cache line of the queue's own atomics: taking or offering a block is
/// something an operation does on its way to allocating a node, where it has no business disturbing
/// the pointers it is about to work on.
#[repr(align(64))]
pub(crate) struct ReuseNode<T>(AtomicPtr<Node<T>>);

impl<T> ReuseNode<T> {
    /// Returns a cache which holds no block.
    pub(crate) fn new() -> Self {
        Self(AtomicPtr::new(ptr::null_mut()))
    }

    /// Returns a cache holding `block`, which must be a block previously handed out by
    /// [`ReuseNode::take`].
    #[allow(private_interfaces)] // `Node` is an implementation detail of the crate
    pub(crate) fn with(block: Option<*mut Node<T>>) -> Self {
        Self(AtomicPtr::new(block.unwrap_or(ptr::null_mut())))
    }

    /// Takes the block this holds, if there is one, leaving the cache empty.
    fn take(&self) -> Option<*mut Node<T>> {
        // an empty cache must not cost an atomic read-modify-write on every allocation; the load is
        // merely a hint, the swap below is what decides who gets the block
        if self.0.load(Ordering::Relaxed).is_null() {
            return None;
        }

        // `Acquire` pairs with the `Release` of `offer`, so that the accesses of the operations
        // which last used the block happen before this operation initializes a node in it
        let block = self.0.swap(ptr::null_mut(), Ordering::Acquire);
        (!block.is_null()).then_some(block)
    }

    /// Offers `block` for reuse, which is accepted only while the cache is empty. Any block will do,
    /// so the cache need not hold more than one; the one already held is the one to keep.
    fn offer(&self, block: *mut Node<T>) -> bool {
        self.0
            .compare_exchange(ptr::null_mut(), block, Ordering::Release, Ordering::Relaxed)
            .is_ok()
    }
}

impl<T> Drop for ReuseNode<T> {
    fn drop(&mut self) {
        let block = self.0.swap(ptr::null_mut(), Ordering::Acquire);
        if !block.is_null() {
            // SAFETY: a block reaches the cache only through `Node::dealloc`, which requires that
            // no thread accesses the node any more, and dropping the cache is the last use of the
            // block either way
            unsafe { Node::free(block) };
        }
    }
}

/// The control block of a node keeping track of finished push & pop operations.
struct ControlBlock {
    /// The bitmask storing the observed final count of push operations (high 16 bit) as well as the
    /// current count (low 16 bit).
    push_count: AtomicU32,
    /// The bitmask storing the observed final count of pop operations (high 16 bit) as well as the
    /// current count (low 16 bit).
    pop_count: AtomicU32,
    //// The bitmask storing the flags indicating the progress of reclamation steps and conditions.
    reclaim_flags: AtomicU8,
}

impl ControlBlock {
    /// The bit indicating that all slots have been checked exactly once and were determined to have
    /// been consumed.
    const DRAINED_SLOTS: u8 = 0b001;
    /// The bit indicating that all operations attempting to advance the queue's tail node from a
    /// specific node have concluded.
    const TAIL_ADVANCED: u8 = 0b010;
    /// The bit indicating that all operations attempting to advance the queue's head node from a
    /// specific node have concluded.
    const HEAD_ADVANCED: u8 = 0b100;

    ctor! {
        /// Creates a new control block.
        fn new() -> Self {
            Self {
                push_count: AtomicU32::new(0),
                pop_count: AtomicU32::new(0),
                reclaim_flags: AtomicU8::new(0),
            }
        }
    }

    /// Returns the bit mask returned by a `fetch_add` of `bit` (i.e. the previous value),
    /// indicating that a node can be reclaimed.
    const fn reclaimable_mask(bit: u8) -> u8 {
        match bit {
            Self::DRAINED_SLOTS => Self::TAIL_ADVANCED | Self::HEAD_ADVANCED,
            Self::TAIL_ADVANCED => Self::DRAINED_SLOTS | Self::HEAD_ADVANCED,
            Self::HEAD_ADVANCED => Self::DRAINED_SLOTS | Self::TAIL_ADVANCED,
            _ => u8::MAX, // FIXME: const panic
        }
    }

    /// Returns `true` if a node can be reclaimed after a `fetch_add` of `BIT` on the node's reclaim
    /// flags has previously returned `flags`.
    const fn is_reclaimable<const BIT: u8>(flags: u8) -> bool {
        flags == Self::reclaimable_mask(BIT)
    }

    /// Sets the TAIL_ADVANCED bit in this control block, overwriting any previous bits.
    unsafe fn mark_tail_advanced(&mut self) {
        self.reclaim_flags.store(Self::TAIL_ADVANCED, Ordering::Relaxed)
    }
}

/// A cursor to a [`Slot`] in a linked-list (queue) node.
struct Cursor<T> {
    ptr: *mut Node<T>,
    idx: usize,
}

impl<T> From<(*mut Node<T>, usize)> for Cursor<T> {
    fn from((ptr, idx): (*mut Node<T>, usize)) -> Self {
        Cursor { ptr, idx }
    }
}

impl<T> Clone for Cursor<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Cursor<T> {}

impl<T> Cursor<T> {
    /// Iterates over the pointers to each slot as if all nodes were laid out continously in memory
    /// and returns `null` after passing the final slot.
    ///
    /// # Safety
    ///
    /// The cursor and `end` must form a valid span, i.e., a continuous linked list of node with
    /// only live and un-aliased pointers.
    unsafe fn next_unchecked(&mut self, end: &Self, prev: &mut Option<*mut Node<T>>) -> *mut T {
        if self.ptr.is_null() || (self.ptr == end.ptr && self.idx >= end.idx) {
            return ptr::null_mut();
        }

        // SAFETY: as long as self and end are valid cursors, `self.ptr` can be de-referenced
        let elem = unsafe { (*self.ptr).slots[self.idx].as_mut_ptr() };

        if self.idx < NODE_SIZE - 1 {
            // advance to the next slot within the same node
            self.idx += 1;
            elem
        } else {
            // advance to the successor node, if there is any
            let curr = self.ptr;
            let next = (*curr).next.load(Ordering::Relaxed);
            // next may be null, in which case all further calls will return null
            *self = Cursor { ptr: next, idx: 0 };
            *prev = Some(curr);

            elem
        }
    }
}

#[inline(always)]
fn cas_atomic_tag_ptr_loop<T>(
    ptr: &AtomicTagPtr<Node<T>>,
    mut current: TagPtr<Node<T>>,
    new: TagPtr<Node<T>>,
    old: *mut Node<T>,
) -> Option<u32> {
    // loop & try to CAS the ptr until the CAS succeeds
    while let Err(actual) = ptr.compare_exchange(current, new, rel_rlx!()) {
        // the CAS failed due to a competing CAS or FAA from another thread, but the loaded value
        // shows, that the pointer itself has been changed (instead of only the tag), so another
        // thread must have been successfull in exchanging the pointer
        if actual.decompose_ptr() != old {
            return None;
        }

        // update the expected value and repeat
        current = actual;
    }

    // since tag values can not exceed the tag bit limit, this cast will never truncate any bits
    Some((current.decompose_tag() - NODE_SIZE) as u32)
}

unsafe fn try_advance_tail<T>(
    ptr: &AtomicTagPtr<Node<T>>,
    ptr_cached: &AtomicPtr<Node<T>>,
    elem: &ManuallyDrop<T>,
    tail: *mut Node<T>,
    reuse: &ReuseNode<T>,
) -> Result<(), NotInserted> {
    // read an up-to-date snapshot of the tail pointer
    let current = ptr.load(Ordering::Relaxed);
    // check, if the tail as already been updated by another thread
    if tail != current.decompose_ptr() {
        Node::count_push_and_try_reclaim(tail, None, reuse);
        return Err(NotInserted);
    }

    // read the current tail node's next pointer
    let next = (*tail).next.load(Ordering::Relaxed);
    if next.is_null() {
        // the next pointer is still `null`, attempt to append a newly allocated node
        let node = Node::aligned_alloc_with_tentative(elem, reuse);
        // try to exchange (CAS) the tail node's next pointer
        let (res, new_tail) =
            match (*tail).next.compare_exchange(next, node, Ordering::Release, Ordering::Relaxed) {
                // the node allocated by this thread was successfully appended
                Ok(_) => (Ok(()), node),
                // another thread has instead appended a different node
                Err(read) => (Err(NotInserted), read),
            };

        // update the queue's tail pointer
        let final_count = cas_atomic_tag_ptr_loop(ptr, current, TagPtr::compose(new_tail, 1), tail);

        // .. then, help update the queue's cached tail pointer
        let _ = ptr_cached.compare_exchange(tail, new_tail, Ordering::Release, Ordering::Relaxed);

        // mark the operation as concluded, since it does not access the node any more
        Node::count_push_and_try_reclaim(tail, final_count, reuse);

        // if the node was not appended, de-allocate it again
        if res.is_err() {
            Node::dealloc(node, reuse);
        }

        res
    } else {
        // another thread has already appended a next node, help updating the queue's tail and
        // cached tail pointer, the cached may lag behind since it is updated later, but this
        // can be detected
        let final_count = cas_atomic_tag_ptr_loop(ptr, current, TagPtr::compose(next, 1), tail);

        // ..after the tail has been updated, help updating the cached tail
        let _ = ptr_cached.compare_exchange(tail, next, Ordering::Release, Ordering::Relaxed);

        // mark the operation as concluded, since it does not access the node any more
        Node::count_push_and_try_reclaim(tail, final_count, reuse);

        Err(NotInserted)
    }
}

/// A type indicating that a append-tail operation has failed to insert the desired element.
struct NotInserted;
/// A type indicating that a advance-head operation has failed due to there not being a next node.
struct NoNextNode;

// the documentation quotes the limits of the default configuration on a 64-bit target, which neither
// model checking (a different node size) nor a narrower target (different index bits) reproduces
#[cfg(all(test, not(loom), target_pointer_width = "64"))]
mod tests {
    use super::{MAX_CONSUMERS, MAX_PRODUCERS};

    /// The crate documentation quotes both limits, which are derived from the configured node size,
    /// so it must not fall out of sync with them.
    #[test]
    fn docs_state_the_correct_limits() {
        // the documented sentence reads: "there can be **P** producer and **C** consumer handles"
        let docs = include_str!("../CRATE_DOCS.md");
        let documented = docs
            .split("there can be **")
            .nth(1)
            .expect("the crate documentation must state both limits")
            .split('.')
            .next()
            .unwrap();
        let mut numbers = documented
            .split(|c: char| !c.is_ascii_digit())
            .filter(|digits| !digits.is_empty())
            .filter_map(|digits| digits.parse::<usize>().ok());

        assert_eq!(
            numbers.next(),
            Some(MAX_PRODUCERS),
            "the documented number of producers differs from MAX_PRODUCERS"
        );
        assert_eq!(
            numbers.next(),
            Some(MAX_CONSUMERS),
            "the documented number of consumers differs from MAX_CONSUMERS"
        );
    }
}

#[cfg(not(any(
    target_pointer_width = "64",
    all(target_pointer_width = "32", target_has_atomic = "64")
)))]
compile_error!(
    "unsupported target: loo requires 64-bit pointers or 32-bit pointers with 64-bit atomics"
);

pub use owned::OwnedQueue;
pub use refcount::DropResult;
