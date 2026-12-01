use std::{collections::HashMap, ptr::NonNull};

use crate::{
    cache::{CachePolicy, EntryID, cached_batch::CachedBatchType},
    sync::Mutex,
};

use super::doubly_linked_list::{DoublyLinkedList, DoublyLinkedNode, drop_boxed_node};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueKind {
    Arrow,
    Liquid,
    Disk,
}

#[derive(Debug)]
struct QueueNode {
    entry_id: EntryID,
    queue: QueueKind,
}

type NodePtr = NonNull<DoublyLinkedNode<QueueNode>>;

#[derive(Default, Debug)]
struct LiquidQueueInternalState {
    map: HashMap<EntryID, NodePtr>,
    arrow: DoublyLinkedList<QueueNode>,
    liquid: DoublyLinkedList<QueueNode>,
    disk: DoublyLinkedList<QueueNode>,
}

impl LiquidQueueInternalState {
    unsafe fn list_mut(&mut self, queue: QueueKind) -> &mut DoublyLinkedList<QueueNode> {
        match queue {
            QueueKind::Arrow => &mut self.arrow,
            QueueKind::Liquid => &mut self.liquid,
            QueueKind::Disk => &mut self.disk,
        }
    }

    unsafe fn push_back(&mut self, queue: QueueKind, mut node_ptr: NodePtr) {
        unsafe {
            node_ptr.as_mut().data.queue = queue;
            self.list_mut(queue).push_back(node_ptr);
        }
    }

    unsafe fn detach(&mut self, node_ptr: NodePtr) {
        unsafe {
            let queue = node_ptr.as_ref().data.queue;
            self.list_mut(queue).unlink(node_ptr);
        }
    }

    fn upsert_into_queue(&mut self, entry_id: EntryID, target: QueueKind) {
        if let Some(node_ptr) = self.map.get(&entry_id).copied() {
            unsafe {
                self.detach(node_ptr);
                self.push_back(target, node_ptr);
            }
            return;
        }

        let node = DoublyLinkedNode::new(QueueNode {
            entry_id,
            queue: target,
        });
        let node_ptr = NonNull::from(Box::leak(node));

        self.map.insert(entry_id, node_ptr);
        unsafe {
            self.push_back(target, node_ptr);
        }
    }

    fn pop_front(&mut self, queue: QueueKind) -> Option<EntryID> {
        let list = match queue {
            QueueKind::Arrow => &mut self.arrow,
            QueueKind::Liquid => &mut self.liquid,
            QueueKind::Disk => &mut self.disk,
        };

        let head_ptr = list.head()?;
        let entry_id = unsafe { head_ptr.as_ref().data.entry_id };
        let node_ptr = self
            .map
            .remove(&entry_id)
            .expect("list head must exist in map");
        unsafe {
            list.unlink(node_ptr);
            drop_boxed_node(node_ptr);
        }
        Some(entry_id)
    }

    fn remove(&mut self, entry_id: &EntryID) -> Option<EntryID> {
        let node_ptr = self.map.remove(entry_id)?;
        let removed = unsafe { node_ptr.as_ref().data.entry_id };
        unsafe {
            self.detach(node_ptr);
            drop_boxed_node(node_ptr);
        }
        Some(removed)
    }
}

impl Drop for LiquidQueueInternalState {
    fn drop(&mut self) {
        let nodes: Vec<_> = self.map.drain().map(|(_, ptr)| ptr).collect();
        for node_ptr in nodes {
            unsafe {
                match node_ptr.as_ref().data.queue {
                    QueueKind::Arrow => self.arrow.unlink(node_ptr),
                    QueueKind::Liquid => self.liquid.unlink(node_ptr),
                    QueueKind::Disk => self.disk.unlink(node_ptr),
                }
                drop_boxed_node(node_ptr);
            }
        }

        unsafe {
            self.arrow.drop_all();
            self.liquid.drop_all();
            self.disk.drop_all();
        }
    }
}

/// Cache policy that keeps independent FIFO queues per batch type.
#[derive(Debug, Default)]
pub struct LiquidPolicy {
    inner: Mutex<LiquidQueueInternalState>,
}

impl LiquidPolicy {
    /// Create a new [`LiquidPolicy`].
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(LiquidQueueInternalState::default()),
        }
    }
}

// SAFETY: Access to raw pointers is protected by the internal `Mutex`.
unsafe impl Send for LiquidPolicy {}
unsafe impl Sync for LiquidPolicy {}

impl CachePolicy for LiquidPolicy {
    fn notify_insert(&self, entry_id: &EntryID, batch_type: CachedBatchType) {
        let mut inner = self.inner.lock().unwrap();
        let target = match batch_type {
            CachedBatchType::MemoryArrow => QueueKind::Arrow,
            CachedBatchType::MemoryLiquid => QueueKind::Liquid,
            CachedBatchType::DiskLiquid | CachedBatchType::DiskArrow => QueueKind::Disk,
        };

        inner.upsert_into_queue(*entry_id, target);
    }

    fn find_memory_victim(&self, cnt: usize) -> Vec<EntryID> {
        if cnt == 0 {
            return vec![];
        }

        let mut inner = self.inner.lock().unwrap();
        let mut victims = Vec::with_capacity(cnt);

        while victims.len() < cnt {
            if let Some(entry) = inner.pop_front(QueueKind::Arrow) {
                victims.push(entry);
                continue;
            }

            if let Some(entry) = inner.pop_front(QueueKind::Liquid) {
                victims.push(entry);
                continue;
            }

            break;
        }

        victims
    }

    /// Files the victim at the back of the Liquid queue: it ages with the
    /// entries already transcoded, behind them, and Arrow entries not yet
    /// tried are offered before it.
    ///
    /// With no Liquid entry to file it behind, the victim is the oldest
    /// compact entry there is, so it is evicted now. Filing it anyway would
    /// have one insert into a cache whose entries all fail to compress try
    /// every one of them before evicting anything.
    fn keep_as_is(&self, entry_id: &EntryID) -> bool {
        let mut inner = self.inner.lock().unwrap();
        if inner.liquid.head().is_none() {
            return false;
        }
        inner.upsert_into_queue(*entry_id, QueueKind::Liquid);
        true
    }

    /// The Liquid queue only: transcoded entries and kept ones, in the order
    /// they were filed. Never an Arrow entry, which no eviction has tried.
    fn find_compact_victim(&self, cnt: usize) -> Vec<EntryID> {
        let mut inner = self.inner.lock().unwrap();
        let mut victims = Vec::with_capacity(cnt.min(64));
        while victims.len() < cnt {
            let Some(entry) = inner.pop_front(QueueKind::Liquid) else {
                break;
            };
            victims.push(entry);
        }
        victims
    }

    fn find_disk_victim(&self, cnt: usize) -> Vec<EntryID> {
        if cnt == 0 {
            return vec![];
        }

        let mut inner = self.inner.lock().unwrap();
        let mut victims = Vec::with_capacity(cnt);

        while victims.len() < cnt {
            let Some(entry) = inner.pop_front(QueueKind::Disk) else {
                break;
            };
            victims.push(entry);
        }

        victims
    }

    fn notify_access(&self, _entry_id: &EntryID, _batch_type: CachedBatchType) {}

    fn notify_remove(&self, entry_id: &EntryID) {
        let mut inner = self.inner.lock().unwrap();
        inner.remove(entry_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::utils::EntryID;

    fn entry(id: usize) -> EntryID {
        id.into()
    }

    #[test]
    fn test_fifo_within_each_queue() {
        let policy = LiquidPolicy::new();

        let arrow_a = entry(1);
        let arrow_b = entry(2);
        let liquid_a = entry(3);
        let liquid_b = entry(4);

        policy.notify_insert(&arrow_a, CachedBatchType::MemoryArrow);
        policy.notify_insert(&arrow_b, CachedBatchType::MemoryArrow);
        policy.notify_insert(&liquid_a, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&liquid_b, CachedBatchType::MemoryLiquid);

        assert_eq!(policy.find_memory_victim(1), vec![arrow_a]);
        assert_eq!(policy.find_memory_victim(2), vec![arrow_b, liquid_a]);
        assert_eq!(policy.find_memory_victim(1), vec![liquid_b]);
    }

    #[test]
    fn test_queue_priority_order() {
        let policy = LiquidPolicy::new();

        let arrow_entry = entry(1);
        let liquid_entry = entry(2);

        policy.notify_insert(&liquid_entry, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&arrow_entry, CachedBatchType::MemoryArrow);

        // Request more victims than available to ensure we only get what exists.
        let victims = policy.find_memory_victim(5);
        assert_eq!(victims, vec![arrow_entry, liquid_entry]);
    }

    #[test]
    fn test_zero_victim_request_returns_empty() {
        let policy = LiquidPolicy::new();

        policy.notify_insert(&entry(1), CachedBatchType::MemoryArrow);
        assert!(policy.find_memory_victim(0).is_empty());
    }

    #[test]
    fn test_disk_entries_not_evicted() {
        let policy = LiquidPolicy::new();

        let disk_entry = entry(1);
        let arrow_entry = entry(2);
        let liquid_entry = entry(3);

        policy.notify_insert(&disk_entry, CachedBatchType::DiskArrow);
        policy.notify_insert(&arrow_entry, CachedBatchType::MemoryArrow);
        policy.notify_insert(&liquid_entry, CachedBatchType::MemoryLiquid);

        let victims = policy.find_memory_victim(5);
        assert_eq!(victims, vec![arrow_entry, liquid_entry]);

        // Only the disk entry remains and should still not be evicted.
        assert!(policy.find_memory_victim(1).is_empty());
    }

    #[test]
    fn test_disk_victims_and_remove() {
        let policy = LiquidPolicy::new();
        let disk_old = entry(1);
        let disk_new = entry(2);

        policy.notify_insert(&disk_old, CachedBatchType::DiskArrow);
        policy.notify_insert(&disk_new, CachedBatchType::DiskLiquid);

        assert_eq!(policy.find_disk_victim(1), vec![disk_old]);
        policy.notify_remove(&disk_new);
        assert!(policy.find_disk_victim(1).is_empty());
    }

    #[test]
    fn test_reinsert_moves_entry_to_back_of_queue() {
        let policy = LiquidPolicy::new();

        let first = entry(1);
        let second = entry(2);

        policy.notify_insert(&first, CachedBatchType::MemoryArrow);
        policy.notify_insert(&second, CachedBatchType::MemoryArrow);

        // Reinserting should refresh the entry as the newest arrow batch.
        policy.notify_insert(&first, CachedBatchType::MemoryArrow);

        assert_eq!(policy.find_memory_victim(1), vec![second]);
        assert_eq!(policy.find_memory_victim(1), vec![first]);
    }

    #[test]
    fn keep_as_is_declines_with_no_liquid_entry_to_file_behind() {
        let policy = LiquidPolicy::new();
        let arrow = entry(1);
        let victim = entry(2);
        policy.notify_insert(&arrow, CachedBatchType::MemoryArrow);
        policy.notify_insert(&victim, CachedBatchType::MemoryArrow);
        assert_eq!(policy.find_memory_victim(1), vec![arrow]);

        assert!(!policy.keep_as_is(&arrow));
        // Declined, so not filed: only the other entry is offered.
        assert_eq!(policy.find_memory_victim(8), vec![victim]);
    }

    #[test]
    fn keep_as_is_files_behind_the_liquid_entries() {
        let policy = LiquidPolicy::new();
        let liquid_a = entry(1);
        let liquid_b = entry(2);
        let kept = entry(3);
        let arrow = entry(4);
        policy.notify_insert(&liquid_a, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&kept, CachedBatchType::MemoryArrow);
        policy.notify_insert(&liquid_b, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&arrow, CachedBatchType::MemoryArrow);
        assert_eq!(policy.find_memory_victim(1), vec![kept]);

        assert!(policy.keep_as_is(&kept));
        // Arrow entries not yet tried come first, then the Liquid ones in
        // order, then the kept one.
        assert_eq!(
            policy.find_memory_victim(8),
            vec![arrow, liquid_a, liquid_b, kept]
        );
    }

    #[test]
    fn keep_as_is_files_a_key_once() {
        let policy = LiquidPolicy::new();
        let liquid = entry(1);
        let kept = entry(2);
        policy.notify_insert(&liquid, CachedBatchType::MemoryLiquid);
        // Still filed as Arrow: keeping it moves it rather than add a second.
        policy.notify_insert(&kept, CachedBatchType::MemoryArrow);

        assert!(policy.keep_as_is(&kept));
        assert!(policy.keep_as_is(&kept));
        assert_eq!(policy.find_memory_victim(8), vec![liquid, kept]);
        assert!(policy.find_memory_victim(8).is_empty());

        // A later notice of the key moves it on from where it was kept.
        policy.notify_insert(&liquid, CachedBatchType::MemoryLiquid);
        assert!(policy.keep_as_is(&kept));
        policy.notify_insert(&kept, CachedBatchType::MemoryArrow);
        assert_eq!(policy.find_memory_victim(8), vec![kept, liquid]);
        policy.notify_insert(&liquid, CachedBatchType::MemoryLiquid);
        assert!(policy.keep_as_is(&kept));
        policy.notify_remove(&kept);
        assert_eq!(policy.find_memory_victim(8), vec![liquid]);
    }

    #[test]
    fn find_compact_victim_offers_only_the_liquid_queue_in_order() {
        let policy = LiquidPolicy::new();
        let arrow = entry(1);
        let liquid_a = entry(2);
        let kept = entry(3);
        let liquid_b = entry(4);
        let disk = entry(5);
        policy.notify_insert(&arrow, CachedBatchType::MemoryArrow);
        policy.notify_insert(&liquid_a, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&kept, CachedBatchType::MemoryArrow);
        policy.notify_insert(&disk, CachedBatchType::DiskLiquid);
        assert_eq!(policy.find_memory_victim(1), vec![arrow]);
        assert_eq!(policy.find_memory_victim(1), vec![kept]);
        assert!(policy.keep_as_is(&kept));
        policy.notify_insert(&liquid_b, CachedBatchType::MemoryLiquid);
        policy.notify_insert(&arrow, CachedBatchType::MemoryArrow);

        assert!(policy.find_compact_victim(0).is_empty());
        assert_eq!(policy.find_compact_victim(1), vec![liquid_a]);
        assert_eq!(policy.find_compact_victim(8), vec![kept, liquid_b]);
        assert!(policy.find_compact_victim(8).is_empty());
        // The Arrow and disk entries are still filed where they were.
        assert_eq!(policy.find_memory_victim(8), vec![arrow]);
        assert_eq!(policy.find_disk_victim(8), vec![disk]);
    }

    #[test]
    fn test_reinsert_handles_cross_queue_move() {
        let policy = LiquidPolicy::new();

        let entry_id = entry(42);

        policy.notify_insert(&entry_id, CachedBatchType::MemoryArrow);
        policy.notify_insert(&entry_id, CachedBatchType::MemoryLiquid);

        let victims = policy.find_memory_victim(2);
        assert_eq!(victims, vec![entry_id]);
    }
}
