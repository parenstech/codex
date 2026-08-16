use std::sync::RwLock;
use std::sync::RwLockReadGuard;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use tokio::sync::AcquireError;
use tokio::sync::Semaphore;
use tokio::sync::SemaphorePermit;

struct AccountRuntimeState {
    generation: u64,
    clean_generation: u64,
    bound_account_id: Option<String>,
    effective_plugins_generation: Option<u64>,
}

pub(crate) struct AccountRuntimeCommitGuard<'a> {
    _guard: RwLockReadGuard<'a, AccountRuntimeState>,
}

/// Owns MCP invalidation and the single gate used to publish runtime updates.
pub(super) struct McpRefresh {
    pending: AtomicBool,
    account_runtime: RwLock<AccountRuntimeState>,
    gate: Semaphore,
}

impl McpRefresh {
    pub(super) fn new() -> Self {
        Self {
            pending: AtomicBool::new(false),
            account_runtime: RwLock::new(AccountRuntimeState {
                generation: 0,
                clean_generation: 0,
                bound_account_id: None,
                effective_plugins_generation: None,
            }),
            gate: Semaphore::new(/*permits*/ 1),
        }
    }

    pub(super) fn invalidate(&self) {
        self.pending.store(true, Ordering::Release);
    }

    pub(super) fn is_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    /// Invalidates state derived from the effective account plugin/runtime
    /// projection. The monotonically increasing generation lets a foreground
    /// rebind acknowledge only the changes it observed: a callback racing the
    /// rebind remains pending for the next admitted turn.
    pub(super) fn invalidate_account_runtime(&self) {
        let mut runtime = self
            .account_runtime
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        runtime.generation = runtime.generation.wrapping_add(1);
        self.invalidate();
    }

    pub(super) fn acquire_account_runtime_commit(
        &self,
        expected_account_id: &str,
        effective_plugins_generation: u64,
    ) -> Option<AccountRuntimeCommitGuard<'_>> {
        let guard = self
            .account_runtime
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (guard.clean_generation == guard.generation
            && guard.bound_account_id.as_deref() == Some(expected_account_id)
            && guard.effective_plugins_generation == Some(effective_plugins_generation))
        .then_some(AccountRuntimeCommitGuard { _guard: guard })
    }

    pub(super) fn account_runtime_generation(&self) -> u64 {
        self.account_runtime
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .generation
    }

    pub(super) fn is_account_runtime_pending(&self) -> bool {
        let runtime = self
            .account_runtime
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        runtime.clean_generation != runtime.generation
    }

    pub(super) fn account_runtime_identity_changed(&self, account_id: &str) -> bool {
        self.account_runtime
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bound_account_id
            .as_deref()
            != Some(account_id)
    }

    pub(super) fn effective_plugins_generation_changed(&self, generation: u64) -> bool {
        self.account_runtime
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .effective_plugins_generation
            != Some(generation)
    }

    pub(super) fn publish_account_runtime_through(
        &self,
        account_id: String,
        generation: u64,
        effective_plugins_generation: u64,
    ) {
        let mut runtime = self
            .account_runtime
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        runtime.bound_account_id = Some(account_id);
        runtime.clean_generation = runtime.clean_generation.max(generation);
        runtime.effective_plugins_generation = Some(effective_plugins_generation);
    }

    pub(super) fn claim(&self) -> bool {
        self.pending.swap(false, Ordering::AcqRel)
    }

    pub(super) async fn acquire(&self) -> Result<SemaphorePermit<'_>, AcquireError> {
        self.gate.acquire().await
    }

    pub(super) fn close(&self) {
        self.gate.close();
    }
}

/// Restores a claimed refresh when its task is cancelled before publication.
pub(super) struct McpRefreshInvalidationGuard<'a> {
    pub(super) refresh: &'a McpRefresh,
    pub(super) published: bool,
}

impl Drop for McpRefreshInvalidationGuard<'_> {
    fn drop(&mut self) {
        if !self.published {
            self.refresh.invalidate();
        }
    }
}
