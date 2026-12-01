//! Cache policies for liquid cache.

use crate::cache::cached_batch::CachedBatchType;
use crate::cache::utils::EntryID;

mod doubly_linked_list;
mod three_queue;

pub use three_queue::LiquidPolicy;

/// The cache policy that guides the replacement of LiquidCache
pub trait CachePolicy: std::fmt::Debug + Send + Sync {
    /// Give cnt amount of entries to evict when cache is full.
    fn find_memory_victim(&self, cnt: usize) -> Vec<EntryID>;

    /// Give cnt amount of disk entries to remove when disk is full.
    fn find_disk_victim(&self, _cnt: usize) -> Vec<EntryID> {
        vec![]
    }

    /// Notify the cache policy that an entry was inserted.
    ///
    /// The cache can tell the policy of the same key again, in any order
    /// with other notices of it, so this must file the key once (an upsert).
    fn notify_insert(&self, _entry_id: &EntryID, _batch_type: CachedBatchType) {}

    /// A memory victim has no smaller form, so evicting it can only drop it.
    ///
    /// The policy either files the key to be offered again from
    /// [`Self::find_memory_victim`], later than the entries already in their
    /// compact form, and returns true; or returns false, and the cache drops
    /// the victim now. A victim kept here is dropped, not tried again, the
    /// next time it is offered. A policy that returns true and never offers
    /// the key again leaves it cached and unevictable.
    ///
    /// It must return false while it holds no compact entry. Kept then, the
    /// victim would have nothing to age behind: an insert into a cache whose
    /// entries all fail to compress would spend its whole allowance of trials
    /// on each insert, and then drop entries newer than the kept ones.
    ///
    /// Called only by a cache with no disk tier, and possibly more than once
    /// for a key, so it must file the key once (an upsert). As with
    /// [`Self::notify_insert`], the cache can tell the policy of the key again
    /// afterwards, in any order with other notices of it.
    fn keep_as_is(&self, _entry_id: &EntryID) -> bool {
        false
    }

    /// Give cnt amount of memory entries already in their compact form, to
    /// evict when an insert may try no more victims' smaller forms.
    ///
    /// These are the entries filed as compact, by [`Self::notify_insert`]
    /// with a Liquid type or by [`Self::keep_as_is`], oldest first. Each one
    /// handed out is taken off the policy's queues, as by
    /// [`Self::find_memory_victim`]. A policy that keeps victims as they are
    /// should offer them here; with nothing offered, the cache drops memory
    /// victims untried instead.
    ///
    /// Called only by a cache with no disk tier.
    fn find_compact_victim(&self, _cnt: usize) -> Vec<EntryID> {
        vec![]
    }

    /// Notify the cache policy that an entry was accessed.
    fn notify_access(&self, _entry_id: &EntryID, _batch_type: CachedBatchType) {}

    /// Notify the cache policy that an entry was removed.
    ///
    /// The cache can call this while holding a lock on the entry's disk
    /// object, so an implementation must not wait on a cache operation here.
    fn notify_remove(&self, _entry_id: &EntryID) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::utils::EntryID;
    use crate::sync::{Arc, Mutex, thread};

    fn entry(id: usize) -> EntryID {
        id.into()
    }

    fn concurrent_invariant_advice_once(policy: Arc<dyn CachePolicy>) {
        let num_threads = 4;

        for i in 0..100 {
            policy.notify_insert(&entry(i), CachedBatchType::MemoryArrow);
        }

        let advised_entries = Arc::new(Mutex::new(Vec::new()));

        let mut handles = Vec::new();
        for _ in 0..num_threads {
            let policy_clone = policy.clone();
            let advised_entries_clone = advised_entries.clone();

            let handle = thread::spawn(move || {
                let advice = policy_clone.find_memory_victim(1);
                if let Some(entry_id) = advice.first() {
                    let mut entries = advised_entries_clone.lock().unwrap();
                    entries.push(*entry_id);
                }
            });

            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }

        let entries = advised_entries.lock().unwrap();
        let mut unique_entries = entries.clone();
        unique_entries.sort();
        unique_entries.dedup();

        assert_eq!(
            entries.len(),
            unique_entries.len(),
            "Some entries were advised for eviction multiple times: {entries:?}"
        );
    }

    /// Threads take victims and hand them back with `keep_as_is`, as
    /// evictions of a memory-only cache do. A key can be offered again once
    /// filed again, but never more often than it was filed: each offer is
    /// counted against the filings made before it, so a second offer of one
    /// filing fails however the takes interleave. None is lost.
    fn concurrent_keep_as_is_hands_each_victim_to_one_taker(policy: Arc<dyn CachePolicy>) {
        let num_threads = 4;
        let entries = 20;

        // Some Liquid entries for the others to be kept behind.
        for i in 0..entries {
            let batch_type = if i % 5 == 0 {
                CachedBatchType::MemoryLiquid
            } else {
                CachedBatchType::MemoryArrow
            };
            policy.notify_insert(&entry(i), batch_type);
        }

        // Per key: (offers taken, filings made). A filing is counted before
        // the call that files, so an offer it makes possible always finds it.
        let ledger = Arc::new(Mutex::new(
            (0..entries)
                .map(|i| (entry(i), (0usize, 1usize)))
                .collect::<std::collections::HashMap<_, _>>(),
        ));
        let mut handles = Vec::new();
        for _ in 0..num_threads {
            let policy = policy.clone();
            let ledger = ledger.clone();
            handles.push(thread::spawn(move || {
                for round in 0..3 {
                    // Takers that have spent their allowance take compact
                    // victims only.
                    let offered = if round % 2 == 0 {
                        policy.find_memory_victim(1)
                    } else {
                        policy.find_compact_victim(1)
                    };
                    let Some(victim) = offered.first().copied() else {
                        continue;
                    };
                    {
                        let mut ledger = ledger.lock().unwrap();
                        let (offers, filings) = ledger.get_mut(&victim).unwrap();
                        *offers += 1;
                        assert!(
                            *offers <= *filings,
                            "{victim:?} was offered {offers} times for {filings} filings"
                        );
                        *filings += 1;
                    }
                    // Declined, it is filed as a compacted entry instead, so
                    // every key stays on offer for the check below.
                    if !policy.keep_as_is(&victim) {
                        policy.notify_insert(&victim, CachedBatchType::MemoryLiquid);
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let mut offered = policy.find_memory_victim(1000);
        offered.sort();
        let expected: Vec<EntryID> = (0..entries).map(entry).collect();
        assert_eq!(offered, expected, "a kept key was lost or filed twice");
    }

    fn run_concurrent_invariant_tests() {
        concurrent_invariant_advice_once(Arc::new(LiquidPolicy::new()));
        concurrent_keep_as_is_hands_each_victim_to_one_taker(Arc::new(LiquidPolicy::new()));
    }

    #[test]
    fn test_concurrent_invariant_advice_once() {
        run_concurrent_invariant_tests();
    }

    #[cfg(feature = "shuttle")]
    #[test]
    fn shuttle_concurrent_invariant_advice_once() {
        crate::utils::shuttle_test(run_concurrent_invariant_tests);
    }
}
