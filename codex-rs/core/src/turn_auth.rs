//! Opt-in, per-turn authentication selection for managed Codex processes.
//!
//! This module deliberately exchanges account labels and filesystem paths, never
//! bearer or refresh tokens. The broker is enabled only when
//! `CODEX_TURN_AUTH_BROKER` is set; an ordinary Codex process does not acquire
//! the account epoch lock or invoke an external process.

use std::ffi::OsStr;
use std::ffi::OsString;
use std::path::Path;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::LazyLock;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use codex_login::AuthEpochReadLease;
use codex_protocol::account::PlanType;
use codex_protocol::protocol::CreditsSnapshot;
use codex_protocol::protocol::RateLimitReachedType;
use codex_protocol::protocol::RateLimitSnapshot;
use codex_protocol::protocol::RateLimitWindow;
use codex_protocol::protocol::SpendControlLimitSnapshot;
#[cfg(all(unix, not(target_os = "macos")))]
use codex_utils_pty::process_group::kill_process_group;
#[cfg(target_os = "macos")]
use codex_utils_pty::process_group::kill_process_group_with_member_fallback as kill_process_group;
use serde::Deserialize;
use serde::Serialize;
use tokio::io::AsyncReadExt;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Mutex;
use tokio::time::timeout;
use uuid::Uuid;

use crate::state::RateLimitObservation;

pub const TURN_AUTH_PROTOCOL_VERSION: u32 = 1;

// Preparing may include an App Server quota probe before the broker can make a
// safe selection. Keep this bounded, but leave enough time for that probe and
// the broker's serialized account-state update.
const PREPARE_BROKER_TIMEOUT: Duration = Duration::from_secs(30);
const COMPLETE_BROKER_TIMEOUT: Duration = Duration::from_secs(30);
const BROKER_RECONCILIATION_ATTEMPTS: usize = 2;
const MAX_BROKER_OUTPUT_BYTES: u64 = 64 * 1024;
const ENV_BROKER: &str = "CODEX_TURN_AUTH_BROKER";
const ENV_QUOTA_PROBE: &str = "CODEX_QUOTA_PROBE";
const ENV_QUOTA_EXPECTED_ACCOUNT_ID: &str = "CODEX_QUOTA_EXPECTED_ACCOUNT_ID";
const ENV_ACCOUNTS_HOME: &str = "CODEX_ACCOUNTS_HOME";
const ENV_MODE: &str = "CODEX_TURN_AUTH_MODE";
const ENV_PINNED_LABEL: &str = "CODEX_TURN_AUTH_PINNED_LABEL";
const ENV_INITIAL_LABEL: &str = "CODEX_TURN_AUTH_INITIAL_LABEL";
const BROKER_ENV_ALLOWLIST: &[&str] = &[
    "HOME",
    "PATH",
    "LANG",
    "LANGUAGE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "NIX_SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "USER",
    "LOGNAME",
    "SHELL",
];

static PROCESS_IDENTITY: LazyLock<ProcessIdentity> = LazyLock::new(ProcessIdentity::new);
static PROCESS_SELECTION: LazyLock<Mutex<Option<PreparedSelection>>> =
    LazyLock::new(|| Mutex::new(None));
static PROCESS_OBSERVATION_POISONED: AtomicBool = AtomicBool::new(false);
static PROCESS_OBSERVATION_RECONCILIATIONS: AtomicUsize = AtomicUsize::new(0);

/// Owns the process group created for one broker invocation. Keeping this
/// armed for the whole exchange also cleans up broker descendants when the
/// exchange future is cancelled or the broker exits without reaping them.
struct BrokerProcessGroup {
    #[cfg(unix)]
    process_group_id: Option<u32>,
}

impl BrokerProcessGroup {
    fn new(process_group_id: Option<u32>) -> Self {
        #[cfg(not(unix))]
        let _ = process_group_id;
        Self {
            #[cfg(unix)]
            process_group_id,
        }
    }

    fn kill(&self) {
        #[cfg(unix)]
        if let Some(process_group_id) = self.process_group_id {
            let _ = kill_process_group(process_group_id);
        }
    }
}

impl Drop for BrokerProcessGroup {
    fn drop(&mut self) {
        self.kill();
    }
}

/// Non-secret capability data used by the patched CLI's fail-closed attestation command.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TurnAuthCapabilities {
    pub protocol_version: u32,
    pub auth_home_switch: bool,
    pub websocket_epoch: bool,
    pub account_state_rebind: bool,
}

pub const fn turn_auth_capabilities() -> TurnAuthCapabilities {
    TurnAuthCapabilities {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        auth_home_switch: true,
        websocket_epoch: true,
        account_state_rebind: true,
    }
}

/// Returns whether an external per-turn auth broker is configured.
///
/// Startup callers that only need to fence speculative account work should use
/// [`speculative_account_startup_suppressed`] so quota probes stay isolated too.
pub fn managed_turn_auth_configured() -> bool {
    std::env::var_os(ENV_BROKER).is_some_and(|value| !value.is_empty())
}

/// Returns whether this process is a quota-only App Server probe.
///
/// The exact value is intentional: inheriting an empty value or a generic
/// truthy string must not silently change normal Codex startup behavior.
pub fn quota_probe_configured() -> bool {
    quota_probe_configured_from(std::env::var_os(ENV_QUOTA_PROBE).as_deref())
}

/// Returns the account identity that a quota-only App Server must verify before
/// resolving authentication or issuing a rate-limit request.
///
/// The value is ignored unless quota-probe mode was enabled with its exact
/// opt-in value. In quota mode, a missing or malformed value is an error so the
/// probe cannot silently measure whichever credentials happen to be cached.
pub fn quota_probe_expected_account_id() -> Result<Option<String>, QuotaProbeExpectedAccountIdError>
{
    quota_probe_expected_account_id_from(
        quota_probe_configured(),
        std::env::var_os(ENV_QUOTA_EXPECTED_ACCOUNT_ID).as_deref(),
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum QuotaProbeExpectedAccountIdError {
    #[error("quota probe expected account id is missing")]
    Missing,
    #[error("quota probe expected account id is malformed")]
    Malformed,
}

/// Returns whether startup must avoid work that can bind caches, sockets, or
/// background refreshes to an account before the foreground operation.
///
/// Quota probes use this startup fence without enabling managed turn admission.
pub fn speculative_account_startup_suppressed() -> bool {
    speculative_account_startup_suppressed_from(
        managed_turn_auth_configured(),
        quota_probe_configured(),
    )
}

fn quota_probe_configured_from(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

fn quota_probe_expected_account_id_from(
    quota_probe: bool,
    value: Option<&OsStr>,
) -> Result<Option<String>, QuotaProbeExpectedAccountIdError> {
    if !quota_probe {
        return Ok(None);
    }
    let value = value.ok_or(QuotaProbeExpectedAccountIdError::Missing)?;
    let value = value
        .to_str()
        .ok_or(QuotaProbeExpectedAccountIdError::Malformed)?;
    if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        return Err(QuotaProbeExpectedAccountIdError::Malformed);
    }
    Ok(Some(value.to_string()))
}

const fn speculative_account_startup_suppressed_from(
    managed_turn_auth: bool,
    quota_probe: bool,
) -> bool {
    managed_turn_auth || quota_probe
}

pub(crate) fn ensure_process_observations_healthy() -> Result<(), TurnAuthError> {
    if PROCESS_OBSERVATION_POISONED.load(Ordering::Acquire) {
        Err(TurnAuthError::ProcessObservationPoisoned)
    } else if PROCESS_OBSERVATION_RECONCILIATIONS.load(Ordering::Acquire) != 0 {
        Err(TurnAuthError::ProcessObservationReconciliationPending)
    } else {
        Ok(())
    }
}

pub(crate) fn poison_process_observations() {
    PROCESS_OBSERVATION_POISONED.store(true, Ordering::Release);
}

fn begin_process_observation_reconciliation() {
    PROCESS_OBSERVATION_RECONCILIATIONS.fetch_add(1, Ordering::AcqRel);
}

fn finish_process_observation_reconciliation(result: &Result<(), TurnAuthError>) {
    if result.is_err() {
        poison_process_observations();
    }
    let previous = PROCESS_OBSERVATION_RECONCILIATIONS.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(previous > 0);
}

/// Account epoch lease and broker reservation retained for a task's entire
/// lifetime. Root turns complete their selection; child tasks only observe
/// quota against that process reservation and cannot change the identity.
pub(crate) struct ManagedTurnAdmission {
    selection: PreparedSelection,
    observe_only: bool,
    thread_id: String,
    turn_id: String,
    committed: AtomicBool,
    terminal_reported: AtomicBool,
    terminal_rate_limits: OnceLock<Option<RateLimitObservation>>,
    _account_epoch: AuthEpochReadLease,
}

impl ManagedTurnAdmission {
    pub(crate) fn root(
        selection: PreparedSelection,
        thread_id: String,
        turn_id: String,
        lease: AuthEpochReadLease,
    ) -> Self {
        Self {
            selection,
            observe_only: false,
            thread_id,
            turn_id,
            committed: AtomicBool::new(false),
            terminal_reported: AtomicBool::new(false),
            terminal_rate_limits: OnceLock::new(),
            _account_epoch: lease,
        }
    }

    pub(crate) fn child(
        selection: PreparedSelection,
        thread_id: String,
        turn_id: String,
        lease: AuthEpochReadLease,
    ) -> Self {
        Self {
            selection,
            observe_only: true,
            thread_id,
            turn_id,
            committed: AtomicBool::new(false),
            terminal_reported: AtomicBool::new(false),
            terminal_rate_limits: OnceLock::new(),
            _account_epoch: lease,
        }
    }

    pub(crate) fn commit(&self) {
        self.committed.store(true, Ordering::Release);
    }

    pub(crate) fn expected_account_id(&self) -> &str {
        self.selection.expected_account_id()
    }

    /// Returns the identity durably admitted for this running task. Fork
    /// provenance must never infer ownership from a tentative admission.
    pub(crate) fn committed_account_id(&self) -> Option<&str> {
        self.committed
            .load(Ordering::Acquire)
            .then(|| self.selection.expected_account_id())
    }

    pub(crate) async fn prepare_child_observation(
        &self,
    ) -> Result<Option<PriorThreadOwner>, TurnAuthError> {
        debug_assert!(self.observe_only);
        prepare_observation_inner(&self.selection, &self.thread_id, &self.turn_id).await
    }

    pub(crate) async fn activate_child_observation(&self) -> Result<(), TurnAuthError> {
        debug_assert!(self.observe_only);
        activate_observation_inner(&self.selection, &self.thread_id, &self.turn_id).await
    }

    pub(crate) async fn cancel_before_start(&self) -> Result<(), TurnAuthError> {
        debug_assert!(!self.committed.load(Ordering::Acquire));
        let result = if self.observe_only {
            cancel_observation_inner(&self.selection, &self.thread_id, &self.turn_id).await
        } else {
            cancel_selection_inner(&self.selection, &self.thread_id, &self.turn_id)
                .await
                .and_then(|outcome| match outcome {
                    CancelSelectionOutcome::ActivatedRetained { .. } => Ok(()),
                    CancelSelectionOutcome::TentativeCancelled { .. } => {
                        Err(TurnAuthError::InvalidResponse)
                    }
                })
        };
        match result {
            Ok(()) => self.terminal_reported.store(true, Ordering::Release),
            Err(_) => {
                poison_process_observations();
                self.terminal_reported.store(true, Ordering::Release);
            }
        }
        result
    }

    pub(crate) async fn complete(&self, rate_limits: Option<&RateLimitObservation>) {
        // Persist the exact terminal payload before the first broker await. If
        // the owning future is aborted after the broker commits but before its
        // response arrives, Drop must replay the same fingerprint rather than
        // degrading a non-empty observation to `None`.
        let rate_limits = self
            .terminal_rate_limits
            .get_or_init(|| rate_limits.cloned())
            .as_ref();
        let selection = &self.selection;
        let result = if self.observe_only {
            observe_turn(selection, &self.thread_id, &self.turn_id, rate_limits).await
        } else {
            complete_turn(selection, &self.thread_id, &self.turn_id, rate_limits).await
        };
        match result {
            Ok(()) => self.terminal_reported.store(true, Ordering::Release),
            Err(err) => {
                poison_process_observations();
                self.terminal_reported.store(true, Ordering::Release);
                tracing::warn!(
                    reason = err.reason_code(),
                    "turn auth broker completion failed"
                );
            }
        }
    }
}

impl Drop for ManagedTurnAdmission {
    fn drop(&mut self) {
        if self.terminal_reported.load(Ordering::Acquire) {
            return;
        }
        let selection = self.selection.clone();
        let thread_id = self.thread_id.clone();
        let turn_id = self.turn_id.clone();
        let observe_only = self.observe_only;
        let committed = self.committed.load(Ordering::Acquire);
        let terminal_rate_limits = self.terminal_rate_limits.get().cloned().flatten();
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            poison_process_observations();
            tracing::warn!(
                reason = "runtime_unavailable",
                "turn auth broker completion failed"
            );
            return;
        };
        // The owning path disappeared without reporting a terminal result.
        // Temporarily refuse new admissions while detached exact-replay cleanup
        // reconciles the idempotent broker receipt. Only a failed reconciliation
        // permanently poisons this process.
        begin_process_observation_reconciliation();
        runtime.spawn(async move {
            let result = if committed {
                if observe_only {
                    observe_turn(
                        &selection,
                        &thread_id,
                        &turn_id,
                        terminal_rate_limits.as_ref(),
                    )
                    .await
                } else {
                    complete_turn(
                        &selection,
                        &thread_id,
                        &turn_id,
                        terminal_rate_limits.as_ref(),
                    )
                    .await
                }
            } else if observe_only {
                cancel_observation_inner(&selection, &thread_id, &turn_id).await
            } else {
                cancel_selection_inner(&selection, &thread_id, &turn_id)
                    .await
                    .and_then(|outcome| match outcome {
                        CancelSelectionOutcome::ActivatedRetained { .. } => Ok(()),
                        CancelSelectionOutcome::TentativeCancelled { .. } => {
                            Err(TurnAuthError::InvalidResponse)
                        }
                    })
            };
            if let Err(err) = &result {
                tracing::warn!(
                    reason = err.reason_code(),
                    "turn auth broker detached cleanup failed"
                );
            }
            finish_process_observation_reconciliation(&result);
        });
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PreparedSelection {
    config: TurnAuthConfig,
    selection_id: String,
    label: String,
    auth_home: PathBuf,
    expected_account_id: String,
    prior_thread_owner: Option<PriorThreadOwner>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PriorThreadOwner {
    label: String,
    account_id: String,
}

impl PriorThreadOwner {
    pub(crate) fn account_id(&self) -> &str {
        &self.account_id
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CancelSelectionOutcome {
    TentativeCancelled {
        retained_owner: Option<PriorThreadOwner>,
    },
    ActivatedRetained {
        retained_owner: PriorThreadOwner,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CancelSelectionDisposition {
    RestorePrior,
    RetainSelected,
}

impl CancelSelectionOutcome {
    pub(crate) fn reconcile_against(
        &self,
        selected: &PreparedSelection,
        prior: Option<&PreparedSelection>,
    ) -> Result<CancelSelectionDisposition, TurnAuthError> {
        match self {
            Self::TentativeCancelled { retained_owner } => {
                let retained_matches_prior = match (retained_owner.as_ref(), prior) {
                    (None, None) => true,
                    (Some(retained), Some(prior)) => {
                        retained.label == prior.label
                            && retained.account_id == prior.expected_account_id
                    }
                    _ => false,
                };
                if !retained_matches_prior {
                    return Err(TurnAuthError::InvalidResponse);
                }
                Ok(CancelSelectionDisposition::RestorePrior)
            }
            Self::ActivatedRetained { retained_owner }
                if retained_owner.label == selected.label
                    && retained_owner.account_id == selected.expected_account_id =>
            {
                Ok(CancelSelectionDisposition::RetainSelected)
            }
            Self::ActivatedRetained { .. } => Err(TurnAuthError::InvalidResponse),
        }
    }
}

impl PreparedSelection {
    pub(crate) fn auth_home(&self) -> &Path {
        &self.auth_home
    }

    pub(crate) fn expected_account_id(&self) -> &str {
        &self.expected_account_id
    }

    /// Durable owner of account-scoped state already recorded for this thread.
    /// This comes from broker observations, never from the process launch auth.
    pub(crate) fn prior_thread_account_id(&self) -> Option<&str> {
        self.prior_thread_owner
            .as_ref()
            .map(PriorThreadOwner::account_id)
    }
}

/// Owns a broker selection until turn admission commits. Explicit error paths
/// await cancellation while still holding the auth epoch write lease; Drop is
/// a best-effort backstop for task cancellation or panic between awaits.
pub(crate) struct PreparedSelectionGuard {
    selection: Option<PreparedSelection>,
    thread_id: String,
    turn_id: String,
    drop_quarantine_auth_manager: OnceLock<std::sync::Arc<codex_login::AuthManager>>,
}

/// Metadata-only cancellation guard installed before `prepare_turn` starts.
/// It closes the ambiguity where the broker commits a selection but the
/// response is lost because the admission future is cancelled.
pub(crate) struct TurnPreparationGuard {
    config: Option<TurnAuthConfig>,
    thread_id: String,
    turn_id: String,
}

impl TurnPreparationGuard {
    pub(crate) fn new(config: TurnAuthConfig, thread_id: String, turn_id: String) -> Self {
        Self {
            config: Some(config),
            thread_id,
            turn_id,
        }
    }

    pub(crate) fn config(&self) -> &TurnAuthConfig {
        self.config
            .as_ref()
            .expect("turn preparation guard is armed")
    }

    pub(crate) fn into_selection_guard(
        mut self,
        selection: PreparedSelection,
    ) -> PreparedSelectionGuard {
        self.config = None;
        PreparedSelectionGuard::new(selection, self.thread_id.clone(), self.turn_id.clone())
    }

    pub(crate) async fn cancel(mut self) -> Result<(), TurnAuthError> {
        let Some(config) = self.config.as_ref().cloned() else {
            return Ok(());
        };
        let result = cancel_turn_inner(&config, &self.thread_id, &self.turn_id).await;
        if result.is_ok() {
            self.config = None;
        }
        result
    }
}

impl Drop for TurnPreparationGuard {
    fn drop(&mut self) {
        let Some(config) = self.config.take() else {
            return;
        };
        let thread_id = self.thread_id.clone();
        let turn_id = self.turn_id.clone();
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            poison_process_observations();
            return;
        };
        begin_process_observation_reconciliation();
        runtime.spawn(async move {
            let result = cancel_turn_inner(&config, &thread_id, &turn_id).await;
            if let Err(err) = &result {
                tracing::warn!(
                    reason = err.reason_code(),
                    "turn auth broker detached preparation cleanup failed"
                );
            }
            finish_process_observation_reconciliation(&result);
        });
    }
}

impl PreparedSelectionGuard {
    pub(crate) fn new(selection: PreparedSelection, thread_id: String, turn_id: String) -> Self {
        Self {
            selection: Some(selection),
            thread_id,
            turn_id,
            drop_quarantine_auth_manager: OnceLock::new(),
        }
    }

    /// Arms fail-closed quarantine for the exceptional path where this guard
    /// is dropped while broker cancellation is in flight after local auth has
    /// already switched. Normal awaited cancellation returns its authoritative
    /// outcome to the caller for smooth rollback/retention instead.
    pub(crate) fn mark_local_auth_switched(
        &self,
        auth_manager: std::sync::Arc<codex_login::AuthManager>,
    ) {
        let _ = self.drop_quarantine_auth_manager.set(auth_manager);
    }

    pub(crate) fn selection(&self) -> &PreparedSelection {
        let Some(selection) = self.selection.as_ref() else {
            unreachable!("prepared selection guard is armed")
        };
        selection
    }

    pub(crate) fn into_selection(mut self) -> PreparedSelection {
        let Some(selection) = self.selection.take() else {
            unreachable!("prepared selection guard is armed")
        };
        selection
    }

    pub(crate) async fn cancel(mut self) -> Result<CancelSelectionOutcome, TurnAuthError> {
        let Some(selection) = self.selection.as_ref().cloned() else {
            return Err(TurnAuthError::InvalidResponse);
        };
        match cancel_selection_inner(&selection, &self.thread_id, &self.turn_id).await {
            Ok(outcome) => {
                self.selection = None;
                Ok(outcome)
            }
            Err(err) => {
                tracing::warn!(
                    reason = err.reason_code(),
                    "turn auth broker selection cancellation failed"
                );
                // Leave the exact receipt armed so cancellation of this future,
                // or a returned ambiguous failure, still triggers Drop replay.
                Err(err)
            }
        }
    }
}

impl Drop for PreparedSelectionGuard {
    fn drop(&mut self) {
        let Some(selection) = self.selection.take() else {
            return;
        };
        let thread_id = self.thread_id.clone();
        let turn_id = self.turn_id.clone();
        let quarantine_auth_manager = self.drop_quarantine_auth_manager.get().cloned();
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            poison_process_observations();
            tracing::warn!(
                reason = "runtime_unavailable",
                "turn auth broker selection cancellation failed"
            );
            return;
        };
        begin_process_observation_reconciliation();
        runtime.spawn(async move {
            let result = cancel_selection_inner(&selection, &thread_id, &turn_id)
                .await
                .map(|_| ());
            if let Some(auth_manager) = quarantine_auth_manager {
                // The cancelled owner was the only code with enough state to
                // perform a smooth authoritative rollback/retention decision.
                // Prevent any credential reload or background use until a
                // process restart can reconstruct the broker reservation.
                let account_epoch = auth_manager.acquire_auth_epoch_write().await;
                auth_manager.quarantine_managed_auth(&account_epoch);
                poison_process_observations();
            }
            if let Err(err) = &result {
                tracing::warn!(
                    reason = err.reason_code(),
                    "turn auth broker selection cancellation failed"
                );
            }
            finish_process_observation_reconciliation(&result);
        });
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TurnAuthConfig {
    broker: PathBuf,
    accounts_home: PathBuf,
    mode: TurnAuthMode,
    pinned_label: Option<String>,
    initial_label: Option<String>,
}

impl TurnAuthConfig {
    pub(crate) fn from_env() -> Result<Option<Self>, TurnAuthError> {
        Self::from_lookup(|key| std::env::var_os(key))
    }

    fn from_lookup(
        mut lookup: impl FnMut(&str) -> Option<OsString>,
    ) -> Result<Option<Self>, TurnAuthError> {
        let Some(broker) = nonempty_os(lookup(ENV_BROKER)) else {
            return Ok(None);
        };
        let broker = PathBuf::from(broker);
        if !broker.is_absolute() {
            return Err(TurnAuthError::BrokerMustBeAbsolute);
        }

        let accounts_home = nonempty_os(lookup(ENV_ACCOUNTS_HOME))
            .map(PathBuf::from)
            .ok_or(TurnAuthError::AccountsHomeMissing)?;
        if !accounts_home.is_absolute() {
            return Err(TurnAuthError::AccountsHomeMustBeAbsolute);
        }

        let mode = match nonempty_string(lookup(ENV_MODE))
            .as_deref()
            .unwrap_or("auto")
        {
            "auto" => TurnAuthMode::Auto,
            "pinned" => TurnAuthMode::Pinned,
            _ => return Err(TurnAuthError::InvalidMode),
        };
        let pinned_label = nonempty_string(lookup(ENV_PINNED_LABEL));
        if mode == TurnAuthMode::Pinned && pinned_label.is_none() {
            return Err(TurnAuthError::PinnedLabelMissing);
        }

        Ok(Some(Self {
            broker,
            accounts_home,
            mode,
            pinned_label,
            initial_label: nonempty_string(lookup(ENV_INITIAL_LABEL)),
        }))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum TurnAuthMode {
    Auto,
    Pinned,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum TurnAuthError {
    #[error("turn auth broker path must be absolute")]
    BrokerMustBeAbsolute,
    #[error("managed account home is not configured")]
    AccountsHomeMissing,
    #[error("managed account home path must be absolute")]
    AccountsHomeMustBeAbsolute,
    #[error("turn auth mode is invalid")]
    InvalidMode,
    #[error("pinned turn auth mode requires an account label")]
    PinnedLabelMissing,
    #[error("turn auth broker request could not be encoded")]
    RequestEncoding,
    #[error("turn auth broker could not be started")]
    BrokerSpawn,
    #[error("turn auth broker I/O failed")]
    BrokerIo,
    #[error("turn auth broker timed out")]
    BrokerTimeout,
    #[error("turn auth broker refused the turn")]
    BrokerRefused { reason_code: Option<String> },
    #[error("turn auth broker response was too large")]
    ResponseTooLarge,
    #[error("turn auth broker returned an invalid response")]
    InvalidResponse,
    #[error("turn auth broker selected an invalid account home")]
    InvalidAuthHome,
    #[error("turn auth observations are incomplete; restart Codex before retrying")]
    ProcessObservationPoisoned,
    #[error("turn auth observation cleanup is still in progress; retry the prompt")]
    ProcessObservationReconciliationPending,
}

impl TurnAuthError {
    pub(crate) fn reason_code(&self) -> &str {
        match self {
            Self::BrokerMustBeAbsolute => "broker_not_absolute",
            Self::AccountsHomeMissing => "accounts_home_missing",
            Self::AccountsHomeMustBeAbsolute => "accounts_home_not_absolute",
            Self::InvalidMode => "invalid_mode",
            Self::PinnedLabelMissing => "pinned_label_missing",
            Self::RequestEncoding => "request_encoding",
            Self::BrokerSpawn => "broker_spawn",
            Self::BrokerIo => "broker_io",
            Self::BrokerTimeout => "broker_timeout",
            Self::BrokerRefused { reason_code } => {
                reason_code.as_deref().unwrap_or("broker_refused")
            }
            Self::ResponseTooLarge => "response_too_large",
            Self::InvalidResponse => "invalid_response",
            Self::InvalidAuthHome => "invalid_auth_home",
            Self::ProcessObservationPoisoned => "process_observation_poisoned",
            Self::ProcessObservationReconciliationPending => {
                "process_observation_reconciliation_pending"
            }
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PrepareTurnRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    current_label: Option<&'a str>,
    expected_account_id: Option<&'a str>,
    mode: TurnAuthMode,
    pinned_label: Option<&'a str>,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BrokerRefusalEnvelope {
    protocol_version: u32,
    status: String,
    reason_code: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PrepareTurnResponse {
    protocol_version: u32,
    status: String,
    selection_id: String,
    label: String,
    auth_home: PathBuf,
    expected_account_id: String,
    prior_thread_label: serde_json::Value,
    prior_thread_account_id: serde_json::Value,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CompleteTurnRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    selection_id: &'a str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
    rate_limits: Option<BrokerRateLimitSnapshot<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rate_limits_observed_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rate_limits_observation_sequence: Option<u64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ActivateSelectionRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    selection_id: &'a str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ActivateSelectionResponse {
    protocol_version: u32,
    status: String,
    selection_id: String,
    label: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CompleteTurnResponse {
    protocol_version: u32,
    status: String,
    selection_id: String,
    label: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CancelSelectionRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    selection_id: &'a str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CancelSelectionResponse {
    protocol_version: u32,
    status: String,
    selection_id: String,
    label: String,
    selection_state: CancelSelectionState,
    retained_label: serde_json::Value,
    retained_account_id: serde_json::Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum CancelSelectionState {
    TentativeCancelled,
    ActivatedRetained,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CancelTurnRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CancelTurnResponse {
    protocol_version: u32,
    status: String,
    thread_id: String,
    turn_id: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ObserveTurnRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
    rate_limits: Option<BrokerRateLimitSnapshot<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rate_limits_observed_at_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rate_limits_observation_sequence: Option<u64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrokerRateLimitSnapshot<'a> {
    limit_id: Option<&'a str>,
    limit_name: Option<&'a str>,
    primary: Option<BrokerRateLimitWindow>,
    secondary: Option<BrokerRateLimitWindow>,
    credits: Option<BrokerCreditsSnapshot<'a>>,
    individual_limit: Option<BrokerSpendControlLimitSnapshot<'a>>,
    spend_control_reached: Option<bool>,
    plan_type: Option<&'a PlanType>,
    rate_limit_reached_type: Option<&'a RateLimitReachedType>,
}

impl<'a> From<&'a RateLimitSnapshot> for BrokerRateLimitSnapshot<'a> {
    fn from(value: &'a RateLimitSnapshot) -> Self {
        Self {
            limit_id: value.limit_id.as_deref(),
            limit_name: value.limit_name.as_deref(),
            primary: value.primary.as_ref().map(BrokerRateLimitWindow::from),
            secondary: value.secondary.as_ref().map(BrokerRateLimitWindow::from),
            credits: value.credits.as_ref().map(BrokerCreditsSnapshot::from),
            individual_limit: value
                .individual_limit
                .as_ref()
                .map(BrokerSpendControlLimitSnapshot::from),
            spend_control_reached: value.spend_control_reached,
            plan_type: value.plan_type.as_ref(),
            rate_limit_reached_type: value.rate_limit_reached_type.as_ref(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrokerRateLimitWindow {
    used_percent: i32,
    window_duration_mins: Option<i64>,
    resets_at: Option<i64>,
}

impl From<&RateLimitWindow> for BrokerRateLimitWindow {
    fn from(value: &RateLimitWindow) -> Self {
        Self {
            used_percent: value.used_percent.round() as i32,
            window_duration_mins: value.window_minutes,
            resets_at: value.resets_at,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrokerCreditsSnapshot<'a> {
    has_credits: bool,
    unlimited: bool,
    balance: Option<&'a str>,
}

impl<'a> From<&'a CreditsSnapshot> for BrokerCreditsSnapshot<'a> {
    fn from(value: &'a CreditsSnapshot) -> Self {
        Self {
            has_credits: value.has_credits,
            unlimited: value.unlimited,
            balance: value.balance.as_deref(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BrokerSpendControlLimitSnapshot<'a> {
    limit: &'a str,
    used: &'a str,
    remaining_percent: i32,
    resets_at: i64,
}

impl<'a> From<&'a SpendControlLimitSnapshot> for BrokerSpendControlLimitSnapshot<'a> {
    fn from(value: &'a SpendControlLimitSnapshot) -> Self {
        Self {
            limit: &value.limit,
            used: &value.used,
            remaining_percent: value.remaining_percent,
            resets_at: value.resets_at,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PrepareObservationRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PrepareObservationResponse {
    protocol_version: u32,
    status: String,
    label: String,
    prior_thread_label: serde_json::Value,
    prior_thread_account_id: serde_json::Value,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ActivateObservationRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ActivateObservationResponse {
    protocol_version: u32,
    status: String,
    label: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ObserveTurnResponse {
    protocol_version: u32,
    status: String,
    label: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CancelObservationRequest<'a> {
    protocol_version: u32,
    operation: &'static str,
    label: &'a str,
    expected_account_id: &'a str,
    thread_id: &'a str,
    turn_id: &'a str,
    process_id: &'a str,
    process_pid: u32,
    process_start_ticks: Option<u64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CancelObservationResponse {
    protocol_version: u32,
    status: String,
    label: String,
}

struct ProcessIdentity {
    id: String,
    pid: u32,
    start_ticks: Option<u64>,
}

impl ProcessIdentity {
    fn new() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            pid: std::process::id(),
            start_ticks: process_start_ticks(),
        }
    }
}

pub(crate) async fn prepare_turn(
    config: TurnAuthConfig,
    thread_id: &str,
    turn_id: &str,
) -> Result<PreparedSelection, TurnAuthError> {
    let (current_label, current_account_id) = {
        let current = PROCESS_SELECTION.lock().await;
        match current.as_ref() {
            Some(selection) => (
                Some(selection.label.clone()),
                Some(selection.expected_account_id.clone()),
            ),
            None => (config.initial_label.clone(), None),
        }
    };
    let request = PrepareTurnRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "prepare_turn",
        current_label: current_label.as_deref(),
        expected_account_id: current_account_id.as_deref(),
        mode: config.mode,
        pinned_label: config.pinned_label.as_deref(),
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let response: PrepareTurnResponse = invoke_broker(
        &config.broker,
        &config.accounts_home,
        &request,
        PREPARE_BROKER_TIMEOUT,
    )
    .await?;
    if response.protocol_version != TURN_AUTH_PROTOCOL_VERSION
        || response.status != "ready"
        || response.selection_id.is_empty()
        || response.label.is_empty()
        || response.expected_account_id.is_empty()
    {
        return Err(TurnAuthError::InvalidResponse);
    }
    let prior_thread_owner = validate_prior_thread_owner(
        response.prior_thread_label,
        response.prior_thread_account_id,
    )?;
    let auth_home = validate_auth_home(&config.accounts_home, &response.auth_home).await?;
    Ok(PreparedSelection {
        config,
        selection_id: response.selection_id,
        label: response.label,
        auth_home,
        expected_account_id: response.expected_account_id,
        prior_thread_owner,
    })
}

fn validate_prior_thread_owner(
    label: serde_json::Value,
    account_id: serde_json::Value,
) -> Result<Option<PriorThreadOwner>, TurnAuthError> {
    match (label, account_id) {
        (serde_json::Value::Null, serde_json::Value::Null) => Ok(None),
        (serde_json::Value::String(label), serde_json::Value::String(account_id))
            if !label.is_empty() && !account_id.is_empty() =>
        {
            Ok(Some(PriorThreadOwner { label, account_id }))
        }
        _ => Err(TurnAuthError::InvalidResponse),
    }
}

/// Returns `None` until the first managed admission has bound the process,
/// otherwise whether the recorded process selection is exactly this response.
pub(crate) async fn recorded_selection_matches(selection: &PreparedSelection) -> Option<bool> {
    PROCESS_SELECTION
        .lock()
        .await
        .as_ref()
        .map(|current| same_identity(current, selection))
}

pub(crate) async fn record_current_selection(selection: &PreparedSelection) {
    *PROCESS_SELECTION.lock().await = Some(selection.clone());
}

pub(crate) async fn activate_selection(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
) -> Result<(), TurnAuthError> {
    let request = ActivateSelectionRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "activate_selection",
        selection_id: &selection.selection_id,
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let mut last_error = None;
    // Activation is idempotent by selection id. Retry the exact receipt once;
    // if it remains ambiguous, the caller obtains the authoritative state from
    // cancel_selection before deciding whether to restore or retain identity.
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, ActivateSelectionResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            PREPARE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "activated"
                    && response.selection_id == selection.selection_id
                    && response.label == selection.label =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

pub(crate) async fn current_recorded_selection() -> Option<PreparedSelection> {
    PROCESS_SELECTION.lock().await.clone()
}

fn same_identity(left: &PreparedSelection, right: &PreparedSelection) -> bool {
    left.label == right.label
        && left.auth_home == right.auth_home
        && left.expected_account_id == right.expected_account_id
}

pub(crate) const fn selection_requires_rebind(
    recorded_match: Option<bool>,
    cached_auth_matches: bool,
) -> bool {
    match recorded_match {
        Some(matches_recorded) => !matches_recorded || !cached_auth_matches,
        None => !cached_auth_matches,
    }
}

async fn complete_turn(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
    rate_limits: Option<&RateLimitObservation>,
) -> Result<(), TurnAuthError> {
    // The broker selects accounts from the canonical Codex quota window. A
    // sparse or noncanonical observation is causal uncertainty, not a usable
    // zero/unknown quota snapshot, so serialize it exactly like no observation.
    let rate_limits = rate_limits.filter(|observation| {
        observation.snapshot.primary.is_some()
            && observation
                .snapshot
                .limit_id
                .as_deref()
                .is_none_or(|limit_id| limit_id == "codex")
    });
    let broker_rate_limits = rate_limits.map(|observation| (&observation.snapshot).into());
    let rate_limits_observed_at_ms = rate_limits.map(|observation| observation.observed_at_unix_ms);
    let rate_limits_observation_sequence = rate_limits.map(|observation| observation.sequence);
    let request = CompleteTurnRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "complete_turn",
        selection_id: &selection.selection_id,
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
        rate_limits: broker_rate_limits,
        rate_limits_observed_at_ms,
        rate_limits_observation_sequence,
    };
    let mut last_error = None;
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, CompleteTurnResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            COMPLETE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "completed"
                    && response.selection_id == selection.selection_id
                    && response.label == selection.label =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

async fn cancel_selection_inner(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
) -> Result<CancelSelectionOutcome, TurnAuthError> {
    let request = CancelSelectionRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "cancel_selection",
        selection_id: &selection.selection_id,
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let mut last_error = None;
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, CancelSelectionResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            COMPLETE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response) => match validate_cancel_selection_response(selection, response) {
                Ok(outcome) => return Ok(outcome),
                Err(err) => last_error = Some(err),
            },
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

fn validate_cancel_selection_response(
    selection: &PreparedSelection,
    response: CancelSelectionResponse,
) -> Result<CancelSelectionOutcome, TurnAuthError> {
    if response.protocol_version != TURN_AUTH_PROTOCOL_VERSION
        || response.status != "cancelled"
        || response.selection_id != selection.selection_id
        || response.label != selection.label
    {
        return Err(TurnAuthError::InvalidResponse);
    }
    let retained_owner =
        validate_prior_thread_owner(response.retained_label, response.retained_account_id)?;
    match response.selection_state {
        CancelSelectionState::TentativeCancelled => {
            Ok(CancelSelectionOutcome::TentativeCancelled { retained_owner })
        }
        CancelSelectionState::ActivatedRetained => {
            let Some(retained_owner) = retained_owner else {
                return Err(TurnAuthError::InvalidResponse);
            };
            if retained_owner.label != selection.label
                || retained_owner.account_id != selection.expected_account_id
            {
                return Err(TurnAuthError::InvalidResponse);
            }
            Ok(CancelSelectionOutcome::ActivatedRetained { retained_owner })
        }
    }
}

async fn cancel_turn_inner(
    config: &TurnAuthConfig,
    thread_id: &str,
    turn_id: &str,
) -> Result<(), TurnAuthError> {
    let request = CancelTurnRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "cancel_turn",
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let mut last_error = None;
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, CancelTurnResponse>(
            &config.broker,
            &config.accounts_home,
            &request,
            COMPLETE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "turn_cancelled"
                    && response.thread_id == thread_id
                    && response.turn_id == turn_id =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

async fn observe_turn(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
    rate_limits: Option<&RateLimitObservation>,
) -> Result<(), TurnAuthError> {
    let rate_limits = rate_limits.filter(|observation| {
        observation.snapshot.primary.is_some()
            && observation
                .snapshot
                .limit_id
                .as_deref()
                .is_none_or(|limit_id| limit_id == "codex")
    });
    let broker_rate_limits = rate_limits.map(|observation| (&observation.snapshot).into());
    let rate_limits_observed_at_ms = rate_limits.map(|observation| observation.observed_at_unix_ms);
    let rate_limits_observation_sequence = rate_limits.map(|observation| observation.sequence);
    let request = ObserveTurnRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "observe_turn",
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
        rate_limits: broker_rate_limits,
        rate_limits_observed_at_ms,
        rate_limits_observation_sequence,
    };
    let mut last_error = None;
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, ObserveTurnResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            COMPLETE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "observed"
                    && response.label == selection.label =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

async fn prepare_observation_inner(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
) -> Result<Option<PriorThreadOwner>, TurnAuthError> {
    let request = PrepareObservationRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "prepare_observation",
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let response: PrepareObservationResponse = invoke_broker(
        &selection.config.broker,
        &selection.config.accounts_home,
        &request,
        PREPARE_BROKER_TIMEOUT,
    )
    .await?;
    if response.protocol_version != TURN_AUTH_PROTOCOL_VERSION
        || response.status != "observing"
        || response.label != selection.label
    {
        return Err(TurnAuthError::InvalidResponse);
    }
    validate_prior_thread_owner(
        response.prior_thread_label,
        response.prior_thread_account_id,
    )
}

async fn activate_observation_inner(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
) -> Result<(), TurnAuthError> {
    let request = ActivateObservationRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "activate_observation",
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let mut last_error = None;
    // Activation is idempotent by process/thread/turn. Retry the exact receipt
    // once so a lost response cannot leave the caller guessing which owner a
    // crash-recovered child binding belongs to.
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, ActivateObservationResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            PREPARE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "observation_activated"
                    && response.label == selection.label =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

async fn cancel_observation_inner(
    selection: &PreparedSelection,
    thread_id: &str,
    turn_id: &str,
) -> Result<(), TurnAuthError> {
    let request = CancelObservationRequest {
        protocol_version: TURN_AUTH_PROTOCOL_VERSION,
        operation: "cancel_observation",
        label: &selection.label,
        expected_account_id: &selection.expected_account_id,
        thread_id,
        turn_id,
        process_id: &PROCESS_IDENTITY.id,
        process_pid: PROCESS_IDENTITY.pid,
        process_start_ticks: PROCESS_IDENTITY.start_ticks,
    };
    let mut last_error = None;
    for _ in 0..BROKER_RECONCILIATION_ATTEMPTS {
        match invoke_broker::<_, CancelObservationResponse>(
            &selection.config.broker,
            &selection.config.accounts_home,
            &request,
            COMPLETE_BROKER_TIMEOUT,
        )
        .await
        {
            Ok(response)
                if response.protocol_version == TURN_AUTH_PROTOCOL_VERSION
                    && response.status == "observation_cancelled"
                    && response.label == selection.label =>
            {
                return Ok(());
            }
            Ok(_) => last_error = Some(TurnAuthError::InvalidResponse),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or(TurnAuthError::InvalidResponse))
}

async fn invoke_broker<T, R>(
    broker: &Path,
    accounts_home: &Path,
    request: &T,
    broker_timeout: Duration,
) -> Result<R, TurnAuthError>
where
    T: Serialize,
    R: for<'de> Deserialize<'de>,
{
    let payload = serde_json::to_vec(request).map_err(|_| TurnAuthError::RequestEncoding)?;
    let mut command = Command::new(broker);
    configure_broker_environment(&mut command, accounts_home);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|_| TurnAuthError::BrokerSpawn)?;
    let process_group = BrokerProcessGroup::new(child.id());
    let mut stdin = child.stdin.take().ok_or(TurnAuthError::BrokerIo)?;
    let stdout = child.stdout.take().ok_or(TurnAuthError::BrokerIo)?;
    let exchange = async {
        stdin
            .write_all(&payload)
            .await
            .map_err(|_| TurnAuthError::BrokerIo)?;
        stdin
            .shutdown()
            .await
            .map_err(|_| TurnAuthError::BrokerIo)?;
        drop(stdin);

        let mut bytes = Vec::new();
        stdout
            .take(MAX_BROKER_OUTPUT_BYTES + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| TurnAuthError::BrokerIo)?;
        if bytes.len() as u64 > MAX_BROKER_OUTPUT_BYTES {
            return Err(TurnAuthError::ResponseTooLarge);
        }
        let status = child.wait().await.map_err(|_| TurnAuthError::BrokerIo)?;
        if !status.success() {
            return Err(TurnAuthError::BrokerRefused { reason_code: None });
        }
        decode_broker_response(&bytes)
    };
    match timeout(broker_timeout, exchange).await {
        Ok(result) => result,
        Err(_) => {
            process_group.kill();
            let _ = child.start_kill();
            let _ = child.wait().await;
            Err(TurnAuthError::BrokerTimeout)
        }
    }
}

fn decode_broker_response<R>(bytes: &[u8]) -> Result<R, TurnAuthError>
where
    R: for<'de> Deserialize<'de>,
{
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|_| TurnAuthError::InvalidResponse)?;
    if value.get("status").and_then(serde_json::Value::as_str) == Some("refused") {
        let refusal: BrokerRefusalEnvelope =
            serde_json::from_value(value).map_err(|_| TurnAuthError::InvalidResponse)?;
        if refusal.protocol_version != TURN_AUTH_PROTOCOL_VERSION
            || refusal.status != "refused"
            || !valid_broker_reason_code(&refusal.reason_code)
        {
            return Err(TurnAuthError::InvalidResponse);
        }
        return Err(TurnAuthError::BrokerRefused {
            reason_code: Some(refusal.reason_code),
        });
    }
    serde_json::from_value(value).map_err(|_| TurnAuthError::InvalidResponse)
}

fn valid_broker_reason_code(reason_code: &str) -> bool {
    !reason_code.is_empty()
        && reason_code.len() <= 64
        && reason_code
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn configure_broker_environment(command: &mut Command, accounts_home: &Path) {
    command.env_clear();
    for key in BROKER_ENV_ALLOWLIST {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    for (key, value) in std::env::vars_os() {
        if key.to_str().is_some_and(|key| key.starts_with("LC_")) {
            command.env(key, value);
        }
    }
    command.env(ENV_ACCOUNTS_HOME, accounts_home);
}

async fn validate_auth_home(
    accounts_home: &Path,
    auth_home: &Path,
) -> Result<PathBuf, TurnAuthError> {
    let accounts_home = tokio::fs::canonicalize(accounts_home)
        .await
        .map_err(|_| TurnAuthError::InvalidAuthHome)?;
    let auth_home = tokio::fs::canonicalize(auth_home)
        .await
        .map_err(|_| TurnAuthError::InvalidAuthHome)?;
    if auth_home == accounts_home || !auth_home.starts_with(&accounts_home) {
        return Err(TurnAuthError::InvalidAuthHome);
    }
    Ok(auth_home)
}

fn nonempty_os(value: Option<OsString>) -> Option<OsString> {
    value.filter(|value| !value.is_empty())
}

fn nonempty_string(value: Option<OsString>) -> Option<String> {
    value
        .and_then(|value| value.into_string().ok())
        .filter(|value| !value.trim().is_empty())
}

#[cfg(target_os = "linux")]
fn process_start_ticks() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let fields_after_comm = stat.get(stat.rfind(')')? + 1..)?.split_whitespace();
    fields_after_comm.skip(19).next()?.parse().ok()
}

#[cfg(not(target_os = "linux"))]
const fn process_start_ticks() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;

    fn config_from(values: &[(&str, &str)]) -> Result<Option<TurnAuthConfig>, TurnAuthError> {
        let values = values
            .iter()
            .map(|(key, value)| ((*key).to_string(), OsString::from(value)))
            .collect::<HashMap<_, _>>();
        TurnAuthConfig::from_lookup(|key| values.get(key).cloned())
    }

    #[cfg(unix)]
    fn fake_broker(
        temp: &tempfile::TempDir,
        response: &serde_json::Value,
        exit_code: i32,
    ) -> (PathBuf, PathBuf, PathBuf) {
        let broker = temp.path().join("broker");
        let request = temp.path().join("request.json");
        let response_path = temp.path().join("response.json");
        std::fs::write(
            &response_path,
            serde_json::to_vec(response).expect("encode fake response"),
        )
        .expect("write fake response");
        std::fs::write(
            &broker,
            format!(
                "#!/bin/sh\ncat > '{}'\ncat '{}'\nexit {exit_code}\n",
                request.display(),
                response_path.display(),
            ),
        )
        .expect("write fake broker");
        std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o700))
            .expect("make fake broker executable");
        (broker, request, response_path)
    }

    #[cfg(unix)]
    fn response_loss_replay_broker(temp: &tempfile::TempDir) -> (PathBuf, PathBuf) {
        let broker = temp.path().join("response-loss-broker");
        let request_log = temp.path().join("response-loss-requests.jsonl");
        let receipts = temp.path().join("receipts");
        std::fs::create_dir_all(&receipts).expect("create response-loss receipt directory");
        std::fs::write(
            &broker,
            format!(
                r#"#!/bin/sh
body=$(cat)
printf '%s\n' "$body" >> '{request_log}'
operation=${{body#*\"operation\":\"}}
operation=${{operation%%\"*}}
receipt='{receipts}'/$operation
if [ ! -e "$receipt" ]; then
  : > "$receipt"
  exit 0
fi
case "$operation" in
  complete_turn)
    printf '%s' '{{"protocolVersion":1,"status":"completed","selectionId":"selection-primary","label":"primary"}}'
    ;;
  observe_turn)
    printf '%s' '{{"protocolVersion":1,"status":"observed","label":"primary"}}'
    ;;
  cancel_selection)
    printf '%s' '{{"protocolVersion":1,"status":"cancelled","selectionId":"selection-primary","label":"primary","selectionState":"activated_retained","retainedLabel":"primary","retainedAccountId":"account-primary"}}'
    ;;
  cancel_turn)
    thread_id=${{body#*\"threadId\":\"}}
    thread_id=${{thread_id%%\"*}}
    turn_id=${{body#*\"turnId\":\"}}
    turn_id=${{turn_id%%\"*}}
    printf '{{"protocolVersion":1,"status":"turn_cancelled","threadId":"%s","turnId":"%s"}}' "$thread_id" "$turn_id"
    ;;
  cancel_observation)
    printf '%s' '{{"protocolVersion":1,"status":"observation_cancelled","label":"primary"}}'
    ;;
  *)
    exit 37
    ;;
esac
"#,
                request_log = request_log.display(),
                receipts = receipts.display(),
            ),
        )
        .expect("write response-loss broker");
        std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o700))
            .expect("make response-loss broker executable");
        (broker, request_log)
    }

    #[cfg(unix)]
    fn hung_response_replay_broker(temp: &tempfile::TempDir) -> (PathBuf, PathBuf, PathBuf) {
        let broker = temp.path().join("hung-response-broker");
        let request_log = temp.path().join("hung-response-requests.jsonl");
        let committed = temp.path().join("broker-committed");
        std::fs::write(
            &broker,
            format!(
                r#"#!/bin/sh
body=$(cat)
printf '%s\n' "$body" >> '{request_log}'
operation=${{body#*\"operation\":\"}}
operation=${{operation%%\"*}}
if [ ! -e '{committed}' ]; then
  : > '{committed}'
  while :; do /bin/sleep 1; done
fi
: > '{committed}.replay'
while [ ! -e '{committed}.release' ]; do /bin/sleep 0.01; done
case "$operation" in
  complete_turn)
    printf '%s' '{{"protocolVersion":1,"status":"completed","selectionId":"selection-primary","label":"primary"}}'
    ;;
  observe_turn)
    printf '%s' '{{"protocolVersion":1,"status":"observed","label":"primary"}}'
    ;;
  cancel_selection)
    printf '%s' '{{"protocolVersion":1,"status":"cancelled","selectionId":"selection-primary","label":"primary","selectionState":"activated_retained","retainedLabel":"primary","retainedAccountId":"account-primary"}}'
    ;;
  cancel_turn)
    thread_id=${{body#*\"threadId\":\"}}
    thread_id=${{thread_id%%\"*}}
    turn_id=${{body#*\"turnId\":\"}}
    turn_id=${{turn_id%%\"*}}
    printf '{{"protocolVersion":1,"status":"turn_cancelled","threadId":"%s","turnId":"%s"}}' "$thread_id" "$turn_id"
    ;;
  cancel_observation)
    printf '%s' '{{"protocolVersion":1,"status":"observation_cancelled","label":"primary"}}'
    ;;
  *)
    exit 37
    ;;
esac
"#,
                request_log = request_log.display(),
                committed = committed.display(),
            ),
        )
        .expect("write hung-response broker");
        std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o700))
            .expect("make hung-response broker executable");
        (broker, request_log, committed)
    }

    #[cfg(unix)]
    fn managed_config(broker: PathBuf, accounts_home: PathBuf) -> TurnAuthConfig {
        TurnAuthConfig {
            broker,
            accounts_home,
            mode: TurnAuthMode::Auto,
            pinned_label: None,
            initial_label: Some("primary".to_string()),
        }
    }

    fn test_selection(label: &str, account_id: &str) -> PreparedSelection {
        PreparedSelection {
            config: TurnAuthConfig {
                broker: PathBuf::from("/broker"),
                accounts_home: PathBuf::from("/accounts"),
                mode: TurnAuthMode::Auto,
                pinned_label: None,
                initial_label: None,
            },
            selection_id: format!("selection-{label}"),
            label: label.to_string(),
            auth_home: PathBuf::from(format!("/accounts/{label}")),
            expected_account_id: account_id.to_string(),
            prior_thread_owner: None,
        }
    }

    #[test]
    fn absent_broker_preserves_stock_mode() {
        assert!(config_from(&[]).expect("config lookup").is_none());
    }

    #[test]
    fn quota_probe_requires_exact_opt_in_value() {
        assert!(quota_probe_configured_from(Some(OsStr::new("1"))));
        assert!(!quota_probe_configured_from(None));
        assert!(!quota_probe_configured_from(Some(OsStr::new(""))));
        assert!(!quota_probe_configured_from(Some(OsStr::new("0"))));
        assert!(!quota_probe_configured_from(Some(OsStr::new("true"))));
    }

    #[test]
    fn quota_probe_expected_account_is_ignored_outside_quota_mode() {
        assert_eq!(
            quota_probe_expected_account_id_from(
                /*quota_probe*/ false,
                Some(OsStr::new("account-secondary")),
            ),
            Ok(None)
        );
        assert_eq!(
            quota_probe_expected_account_id_from(
                /*quota_probe*/ false,
                Some(OsStr::new(" malformed ")),
            ),
            Ok(None)
        );
    }

    #[test]
    fn quota_probe_expected_account_fails_closed_when_missing_or_malformed() {
        assert_eq!(
            quota_probe_expected_account_id_from(/*quota_probe*/ true, None),
            Err(QuotaProbeExpectedAccountIdError::Missing)
        );
        for malformed in ["", " ", " account", "account ", "account\nsecondary"] {
            assert_eq!(
                quota_probe_expected_account_id_from(
                    /*quota_probe*/ true,
                    Some(OsStr::new(malformed)),
                ),
                Err(QuotaProbeExpectedAccountIdError::Malformed),
                "{malformed:?} must fail closed"
            );
        }
        assert_eq!(
            quota_probe_expected_account_id_from(
                /*quota_probe*/ true,
                Some(OsStr::new("account-primary")),
            ),
            Ok(Some("account-primary".to_string()))
        );
    }

    #[test]
    fn quota_probe_suppresses_speculative_startup_without_managed_turn_auth() {
        assert!(speculative_account_startup_suppressed_from(false, true));
        assert!(speculative_account_startup_suppressed_from(true, false));
        assert!(!speculative_account_startup_suppressed_from(false, false));
    }

    #[test]
    fn broker_and_accounts_home_must_be_absolute() {
        assert!(matches!(
            config_from(&[(ENV_BROKER, "broker"), (ENV_ACCOUNTS_HOME, "/accounts")]),
            Err(TurnAuthError::BrokerMustBeAbsolute)
        ));
        assert!(matches!(
            config_from(&[(ENV_BROKER, "/broker"), (ENV_ACCOUNTS_HOME, "accounts")]),
            Err(TurnAuthError::AccountsHomeMustBeAbsolute)
        ));
    }

    #[test]
    fn pinned_mode_requires_a_label() {
        assert!(matches!(
            config_from(&[
                (ENV_BROKER, "/broker"),
                (ENV_ACCOUNTS_HOME, "/accounts"),
                (ENV_MODE, "pinned"),
            ]),
            Err(TurnAuthError::PinnedLabelMissing)
        ));
    }

    #[test]
    fn linux_start_ticks_parser_has_a_value() {
        #[cfg(target_os = "linux")]
        assert!(process_start_ticks().is_some());
    }

    #[test]
    fn same_recorded_selection_and_loaded_auth_does_not_rebind() {
        assert!(!selection_requires_rebind(Some(true), true));
        assert!(selection_requires_rebind(Some(true), false));
        assert!(selection_requires_rebind(Some(false), true));
        assert!(!selection_requires_rebind(None, true));
    }

    #[test]
    fn authoritative_cancellation_maps_to_exact_local_identity_action() {
        let prior = test_selection("primary", "account-primary");
        let selected = test_selection("secondary", "account-secondary");
        let tentative = CancelSelectionOutcome::TentativeCancelled {
            retained_owner: Some(PriorThreadOwner {
                label: "primary".to_string(),
                account_id: "account-primary".to_string(),
            }),
        };
        assert_eq!(
            tentative
                .reconcile_against(&selected, Some(&prior))
                .expect("tentative cancellation restores the exact prior identity"),
            CancelSelectionDisposition::RestorePrior
        );

        let activated = CancelSelectionOutcome::ActivatedRetained {
            retained_owner: PriorThreadOwner {
                label: "secondary".to_string(),
                account_id: "account-secondary".to_string(),
            },
        };
        assert_eq!(
            activated
                .reconcile_against(&selected, Some(&prior))
                .expect("activated cancellation retains the exact selected identity"),
            CancelSelectionDisposition::RetainSelected
        );

        let mismatched = CancelSelectionOutcome::TentativeCancelled {
            retained_owner: None,
        };
        assert!(
            mismatched
                .reconcile_against(&selected, Some(&prior))
                .is_err()
        );
    }

    #[tokio::test]
    async fn managed_admission_exposes_account_provenance_only_after_commit() {
        let auth = codex_login::AuthManager::from_auth_for_testing(
            codex_login::CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        );
        let read = auth.acquire_auth_epoch_read().await;
        let lease = auth.publish_auth_epoch_read(read);
        let admission = ManagedTurnAdmission::root(
            test_selection("primary", "account-primary"),
            "thread".to_string(),
            "turn".to_string(),
            lease,
        );

        assert_eq!(admission.committed_account_id(), None);
        admission.commit();
        assert_eq!(admission.committed_account_id(), Some("account-primary"));

        // This unit test exercises only the synchronous provenance boundary;
        // suppress Drop's broker terminal fallback for its synthetic receipt.
        admission.terminal_reported.store(true, Ordering::Release);
    }

    #[test]
    fn ready_response_requires_complete_durable_thread_owner_metadata() {
        let base = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "ready",
            "selectionId": "selection",
            "label": "selected",
            "authHome": "/accounts/selected",
            "expectedAccountId": "account-selected",
        });
        assert!(serde_json::from_value::<PrepareTurnResponse>(base.clone()).is_err());

        let mut fresh = base.clone();
        fresh["priorThreadLabel"] = serde_json::Value::Null;
        fresh["priorThreadAccountId"] = serde_json::Value::Null;
        let fresh = serde_json::from_value::<PrepareTurnResponse>(fresh)
            .expect("explicit null owner fields are valid for a fresh thread");
        assert_eq!(
            validate_prior_thread_owner(fresh.prior_thread_label, fresh.prior_thread_account_id,)
                .expect("fresh owner metadata"),
            None
        );

        let mut mixed = base;
        mixed["priorThreadLabel"] = serde_json::Value::String("prior".to_string());
        mixed["priorThreadAccountId"] = serde_json::Value::Null;
        let mixed = serde_json::from_value::<PrepareTurnResponse>(mixed)
            .expect("both owner keys are present");
        assert!(matches!(
            validate_prior_thread_owner(mixed.prior_thread_label, mixed.prior_thread_account_id,),
            Err(TurnAuthError::InvalidResponse)
        ));
    }

    #[test]
    fn broker_rate_limits_use_recursive_camel_case_and_source_timestamp() {
        let snapshot = RateLimitSnapshot {
            limit_id: Some("codex".to_string()),
            limit_name: Some("Codex".to_string()),
            primary: Some(RateLimitWindow {
                used_percent: 41.6,
                window_minutes: Some(300),
                resets_at: Some(1_700_000_000),
            }),
            secondary: None,
            credits: Some(CreditsSnapshot {
                has_credits: true,
                unlimited: false,
                balance: Some("12.50".to_string()),
            }),
            individual_limit: Some(SpendControlLimitSnapshot {
                limit: "100".to_string(),
                used: "25".to_string(),
                remaining_percent: 75,
                resets_at: 1_700_000_100,
            }),
            spend_control_reached: Some(false),
            plan_type: Some(PlanType::Pro),
            rate_limit_reached_type: Some(RateLimitReachedType::RateLimitReached),
        };
        let request = CompleteTurnRequest {
            protocol_version: TURN_AUTH_PROTOCOL_VERSION,
            operation: "complete_turn",
            selection_id: "selection",
            label: "primary",
            expected_account_id: "account",
            thread_id: "thread",
            turn_id: "turn",
            process_id: "process",
            process_pid: 7,
            process_start_ticks: Some(9),
            rate_limits: Some((&snapshot).into()),
            rate_limits_observed_at_ms: Some(1_700_000_000_123),
            rate_limits_observation_sequence: Some(17),
        };
        let value = serde_json::to_value(request).expect("serialize broker rate limits");

        assert_eq!(value["rateLimitsObservedAtMs"], 1_700_000_000_123_u64);
        assert_eq!(value["rateLimitsObservationSequence"], 17_u64);
        assert_eq!(value["rateLimits"]["limitId"], "codex");
        assert_eq!(value["rateLimits"]["primary"]["usedPercent"], 42);
        assert_eq!(value["rateLimits"]["primary"]["windowDurationMins"], 300);
        assert_eq!(value["rateLimits"]["credits"]["hasCredits"], true);
        assert_eq!(
            value["rateLimits"]["individualLimit"]["remainingPercent"],
            75
        );
        assert_eq!(
            value["rateLimits"]["rateLimitReachedType"],
            "rate_limit_reached"
        );
        assert!(value["rateLimits"].get("limit_id").is_none());
        assert!(
            value["rateLimits"]["primary"]
                .get("window_minutes")
                .is_none()
        );
        assert!(value["rateLimits"]["credits"].get("has_credits").is_none());
    }

    #[test]
    fn absent_rate_limits_omit_source_timestamp() {
        let request = CompleteTurnRequest {
            protocol_version: TURN_AUTH_PROTOCOL_VERSION,
            operation: "complete_turn",
            selection_id: "selection",
            label: "primary",
            expected_account_id: "account",
            thread_id: "thread",
            turn_id: "turn",
            process_id: "process",
            process_pid: 7,
            process_start_ticks: None,
            rate_limits: None,
            rate_limits_observed_at_ms: None,
            rate_limits_observation_sequence: None,
        };
        let value = serde_json::to_value(request).expect("serialize absent broker rate limits");
        assert_eq!(value["rateLimits"], serde_json::Value::Null);
        assert!(value.get("rateLimitsObservedAtMs").is_none());
        assert!(value.get("rateLimitsObservationSequence").is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sparse_or_custom_quota_is_uncertain_for_root_and_child_terminal_requests() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let complete_response = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "completed",
            "selectionId": "selection-primary",
            "label": "primary",
        });
        let (broker, request_path, response_path) = fake_broker(&temp, &complete_response, 0);
        let mut selection = test_selection("primary", "account-primary");
        selection.config = managed_config(broker, accounts_home);

        let sparse = RateLimitObservation {
            snapshot: RateLimitSnapshot {
                limit_id: Some("codex".to_string()),
                limit_name: None,
                primary: None,
                secondary: None,
                credits: None,
                individual_limit: None,
                spend_control_reached: None,
                plan_type: None,
                rate_limit_reached_type: None,
            },
            observed_at_unix_ms: 100,
            sequence: 10,
        };
        let custom = RateLimitObservation {
            snapshot: RateLimitSnapshot {
                limit_id: Some("codex_other".to_string()),
                limit_name: Some("Other".to_string()),
                primary: Some(RateLimitWindow {
                    used_percent: 10.0,
                    window_minutes: Some(300),
                    resets_at: Some(400),
                }),
                secondary: None,
                credits: None,
                individual_limit: None,
                spend_control_reached: None,
                plan_type: None,
                rate_limit_reached_type: None,
            },
            observed_at_unix_ms: 200,
            sequence: 20,
        };

        for (index, observation) in [&sparse, &custom].into_iter().enumerate() {
            complete_turn(
                &selection,
                "thread-root",
                &format!("root-{index}"),
                Some(observation),
            )
            .await
            .expect("root terminal uncertainty");
            let request: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&request_path).expect("read root terminal request"),
            )
            .expect("parse root terminal request");
            assert_eq!(request["rateLimits"], serde_json::Value::Null);
            assert!(request.get("rateLimitsObservedAtMs").is_none());
            assert!(request.get("rateLimitsObservationSequence").is_none());

            std::fs::write(
                &response_path,
                br#"{"protocolVersion":1,"status":"observed","label":"primary"}"#,
            )
            .expect("replace child observation response");
            observe_turn(
                &selection,
                "thread-child",
                &format!("child-{index}"),
                Some(observation),
            )
            .await
            .expect("child terminal uncertainty");
            let request: serde_json::Value = serde_json::from_slice(
                &std::fs::read(&request_path).expect("read child terminal request"),
            )
            .expect("parse child terminal request");
            assert_eq!(request["rateLimits"], serde_json::Value::Null);
            assert!(request.get("rateLimitsObservedAtMs").is_none());
            assert!(request.get("rateLimitsObservationSequence").is_none());

            std::fs::write(
                &response_path,
                serde_json::to_vec(&complete_response).expect("encode root completion response"),
            )
            .expect("restore root completion response");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prepare_and_complete_use_v1_process_bound_protocol() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        let auth_home = accounts_home.join("secondary");
        std::fs::create_dir_all(&auth_home).expect("create auth home");
        let ready = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "ready",
            "selectionId": "selection-1",
            "label": "secondary",
            "authHome": auth_home,
            "expectedAccountId": "account-secondary",
            "priorThreadLabel": "primary",
            "priorThreadAccountId": "account-primary",
        });
        let (broker, request_path, response_path) = fake_broker(&temp, &ready, 0);
        let selection = prepare_turn(managed_config(broker, accounts_home), "thread-1", "turn-1")
            .await
            .expect("prepare selection");
        assert_eq!(
            selection
                .prior_thread_owner
                .as_ref()
                .map(|owner| owner.label.as_str()),
            Some("primary")
        );
        assert_eq!(selection.prior_thread_account_id(), Some("account-primary"));

        let request: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&request_path).expect("read prepare request"))
                .expect("parse prepare request");
        assert_eq!(request["protocolVersion"], TURN_AUTH_PROTOCOL_VERSION);
        assert_eq!(request["operation"], "prepare_turn");
        assert_eq!(request["threadId"], "thread-1");
        assert_eq!(request["turnId"], "turn-1");
        assert_eq!(request["processPid"], std::process::id());
        assert!(
            request["processId"]
                .as_str()
                .is_some_and(|id| !id.is_empty())
        );
        #[cfg(target_os = "linux")]
        assert!(request["processStartTicks"].as_u64().is_some());

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"activated","selectionId":"selection-1","label":"secondary"}"#,
        )
        .expect("replace activation response");
        activate_selection(&selection, "thread-1", "turn-1")
            .await
            .expect("activate selection");
        record_current_selection(&selection).await;
        let request: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&request_path).expect("read activation request"))
                .expect("parse activation request");
        assert_eq!(request["operation"], "activate_selection");
        assert_eq!(request["selectionId"], "selection-1");

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"completed","selectionId":"selection-1","label":"secondary"}"#,
        )
        .expect("replace completion response");
        complete_turn(&selection, "thread-1", "turn-1", None)
            .await
            .expect("complete selection");
        let request: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&request_path).expect("read complete request"))
                .expect("parse complete request");
        assert_eq!(request["operation"], "complete_turn");
        assert_eq!(request["selectionId"], "selection-1");
        assert_eq!(request["label"], "secondary");
        assert_eq!(request["expectedAccountId"], "account-secondary");
        assert_eq!(request["rateLimits"], serde_json::Value::Null);
        assert!(request.get("rateLimitsObservedAtMs").is_none());

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"observing","label":"secondary","priorThreadLabel":"primary","priorThreadAccountId":"account-primary"}"#,
        )
        .expect("replace observation prebind response");
        let prior_child_owner =
            prepare_observation_inner(&selection, "child-thread-1", "child-turn-1")
                .await
                .expect("prebind child observation");
        assert_eq!(
            prior_child_owner.as_ref().map(PriorThreadOwner::account_id),
            Some("account-primary")
        );
        let request: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&request_path).expect("read observation prebind request"),
        )
        .expect("parse observation prebind request");
        assert_eq!(request["operation"], "prepare_observation");
        assert_eq!(request["label"], "secondary");
        assert_eq!(request["expectedAccountId"], "account-secondary");
        assert_eq!(request["threadId"], "child-thread-1");
        assert_eq!(request["turnId"], "child-turn-1");
        assert!(request.get("rateLimits").is_none());

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"observation_activated","label":"secondary"}"#,
        )
        .expect("replace observation activation response");
        activate_observation_inner(&selection, "child-thread-1", "child-turn-1")
            .await
            .expect("activate child observation");
        let request: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&request_path).expect("read observation activation request"),
        )
        .expect("parse observation activation request");
        assert_eq!(request["operation"], "activate_observation");
        assert_eq!(request["label"], "secondary");
        assert_eq!(request["expectedAccountId"], "account-secondary");
        assert_eq!(request["threadId"], "child-thread-1");
        assert_eq!(request["turnId"], "child-turn-1");
        assert!(request.get("rateLimits").is_none());

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"observed","label":"secondary"}"#,
        )
        .expect("replace observation response");
        observe_turn(&selection, "child-thread-1", "child-turn-1", None)
            .await
            .expect("observe child selection");
        let request: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&request_path).expect("read observe request"))
                .expect("parse observe request");
        assert_eq!(request["operation"], "observe_turn");
        assert_eq!(request["label"], "secondary");
        assert_eq!(request["expectedAccountId"], "account-secondary");
        assert_eq!(request["threadId"], "child-thread-1");
        assert_eq!(request["turnId"], "child-turn-1");
        assert_eq!(request["processPid"], std::process::id());
        assert_eq!(request["rateLimits"], serde_json::Value::Null);
        assert!(request.get("rateLimitsObservedAtMs").is_none());

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"observation_cancelled","label":"secondary"}"#,
        )
        .expect("replace observation cancellation response");
        cancel_observation_inner(&selection, "child-thread-2", "child-turn-2")
            .await
            .expect("cancel child observation");
        let request: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&request_path).expect("read observation cancellation request"),
        )
        .expect("parse observation cancellation request");
        assert_eq!(request["operation"], "cancel_observation");
        assert_eq!(request["threadId"], "child-thread-2");

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"cancelled","selectionId":"selection-1","label":"secondary","selectionState":"activated_retained","retainedLabel":"secondary","retainedAccountId":"account-secondary"}"#,
        )
        .expect("replace cancellation response");
        let cancellation = PreparedSelectionGuard::new(
            selection.clone(),
            "thread-1".to_string(),
            "turn-cancelled".to_string(),
        )
        .cancel()
        .await
        .expect("cancel activated selection");
        assert_eq!(
            cancellation,
            CancelSelectionOutcome::ActivatedRetained {
                retained_owner: PriorThreadOwner {
                    label: "secondary".to_string(),
                    account_id: "account-secondary".to_string(),
                },
            }
        );
        let request: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&request_path).expect("read cancellation request"),
        )
        .expect("parse cancellation request");
        assert_eq!(request["operation"], "cancel_selection");
        assert_eq!(request["selectionId"], "selection-1");
        assert_eq!(request["label"], "secondary");
        assert_eq!(request["expectedAccountId"], "account-secondary");
        assert_eq!(request["turnId"], "turn-cancelled");
        assert!(request.get("rateLimits").is_none());
        assert_eq!(
            current_recorded_selection()
                .await
                .expect("activated process selection remains after cancellation")
                .expected_account_id(),
            "account-secondary"
        );

        std::fs::write(
            &response_path,
            br#"{"protocolVersion":1,"status":"cancelled","selectionId":"selection-1","label":"secondary","selectionState":"tentative_cancelled","retainedLabel":"primary","retainedAccountId":"account-primary"}"#,
        )
        .expect("replace tentative cancellation response");
        assert_eq!(
            cancel_selection_inner(&selection, "thread-1", "turn-tentative")
                .await
                .expect("cancel tentative selection"),
            CancelSelectionOutcome::TentativeCancelled {
                retained_owner: Some(PriorThreadOwner {
                    label: "primary".to_string(),
                    account_id: "account-primary".to_string(),
                }),
            }
        );
        *PROCESS_SELECTION.lock().await = None;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn terminal_and_cancellation_operations_replay_exactly_after_response_loss() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let (broker, request_log) = response_loss_replay_broker(&temp);
        let config = managed_config(broker, accounts_home);
        let mut selection = test_selection("primary", "account-primary");
        selection.config = config.clone();

        complete_turn(&selection, "thread", "complete", None)
            .await
            .expect("complete exact replay");
        observe_turn(&selection, "child-thread", "observe", None)
            .await
            .expect("observe exact replay");
        cancel_selection_inner(&selection, "thread", "cancel-selection")
            .await
            .expect("selection cancellation exact replay");
        cancel_turn_inner(&config, "thread", "cancel-turn")
            .await
            .expect("turn cancellation exact replay");
        cancel_observation_inner(&selection, "child-thread", "cancel-observation")
            .await
            .expect("observation cancellation exact replay");

        let requests = std::fs::read_to_string(request_log)
            .expect("read response-loss requests")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("parse request"))
            .collect::<Vec<_>>();
        assert_eq!(requests.len(), 10);
        for pair in requests.chunks_exact(2) {
            assert_eq!(pair[0], pair[1], "retry must replay the exact request");
        }
        assert_eq!(
            requests
                .chunks_exact(2)
                .map(|pair| pair[0]["operation"].as_str().expect("operation"))
                .collect::<Vec<_>>(),
            vec![
                "complete_turn",
                "observe_turn",
                "cancel_selection",
                "cancel_turn",
                "cancel_observation",
            ],
        );
    }

    #[cfg(unix)]
    #[test]
    fn aborted_terminal_and_cancellation_futures_reconcile_exact_receipts() {
        for case in [
            "complete",
            "observe",
            "cancel-turn-guard",
            "cancel-selection-guard",
            "cancel-root-admission",
            "cancel-child-admission",
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let accounts_home = temp.path().join("accounts");
            std::fs::create_dir_all(&accounts_home).expect("create accounts home");
            let (broker, request_log, committed) = hung_response_replay_broker(&temp);
            let output =
                std::process::Command::new(std::env::current_exe().expect("current test binary"))
                    .args([
                        "--exact",
                        "turn_auth::tests::aborted_turn_auth_replay_isolated_child",
                        "--ignored",
                        "--nocapture",
                    ])
                    .env_remove(ENV_BROKER)
                    .env("CODEX_TEST_TURN_AUTH_REPLAY_CASE", case)
                    .env("CODEX_TEST_TURN_AUTH_REPLAY_BROKER", &broker)
                    .env("CODEX_TEST_TURN_AUTH_REPLAY_ACCOUNTS", &accounts_home)
                    .env("CODEX_TEST_TURN_AUTH_REPLAY_LOG", &request_log)
                    .env("CODEX_TEST_TURN_AUTH_REPLAY_COMMITTED", &committed)
                    .output()
                    .expect("run isolated turn-auth replay case");
            assert!(
                output.status.success(),
                "isolated turn-auth replay case {case} failed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    #[ignore = "runs only in an isolated child process with turn-auth replay environment"]
    async fn aborted_turn_auth_replay_isolated_child() {
        let case = std::env::var("CODEX_TEST_TURN_AUTH_REPLAY_CASE").expect("replay case");
        let broker = PathBuf::from(
            std::env::var_os("CODEX_TEST_TURN_AUTH_REPLAY_BROKER").expect("replay broker"),
        );
        let accounts_home = PathBuf::from(
            std::env::var_os("CODEX_TEST_TURN_AUTH_REPLAY_ACCOUNTS").expect("accounts home"),
        );
        let request_log = PathBuf::from(
            std::env::var_os("CODEX_TEST_TURN_AUTH_REPLAY_LOG").expect("request log"),
        );
        let committed = PathBuf::from(
            std::env::var_os("CODEX_TEST_TURN_AUTH_REPLAY_COMMITTED").expect("commit marker"),
        );
        let config = managed_config(broker, accounts_home);
        let mut selection = test_selection("primary", "account-primary");
        selection.config = config.clone();
        let auth = codex_login::AuthManager::from_auth_for_testing(
            codex_login::CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        );
        let lease = || {
            let auth = Arc::clone(&auth);
            async move {
                let read = auth.acquire_auth_epoch_read().await;
                auth.publish_auth_epoch_read(read)
            }
        };
        let observation = RateLimitObservation {
            snapshot: RateLimitSnapshot {
                limit_id: Some("codex".to_string()),
                limit_name: Some("Codex".to_string()),
                primary: Some(RateLimitWindow {
                    used_percent: 73.0,
                    window_minutes: Some(300),
                    resets_at: Some(1_700_000_000),
                }),
                secondary: None,
                credits: None,
                individual_limit: None,
                spend_control_reached: None,
                plan_type: Some(PlanType::Pro),
                rate_limit_reached_type: None,
            },
            observed_at_unix_ms: 1_700_000_000_123,
            sequence: 41,
        };
        let expected_operation = match case.as_str() {
            "complete" => {
                let admission = Arc::new(ManagedTurnAdmission::root(
                    selection.clone(),
                    "thread".to_string(),
                    "turn".to_string(),
                    lease().await,
                ));
                admission.commit();
                let task_admission = Arc::clone(&admission);
                let task_observation = observation.clone();
                let task = tokio::spawn(async move {
                    task_admission.complete(Some(&task_observation)).await;
                });
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                drop(admission);
                "complete_turn"
            }
            "observe" => {
                let admission = Arc::new(ManagedTurnAdmission::child(
                    selection.clone(),
                    "child-thread".to_string(),
                    "child-turn".to_string(),
                    lease().await,
                ));
                admission.commit();
                let task_admission = Arc::clone(&admission);
                let task_observation = observation.clone();
                let task = tokio::spawn(async move {
                    task_admission.complete(Some(&task_observation)).await;
                });
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                drop(admission);
                "observe_turn"
            }
            "cancel-turn-guard" => {
                let task = tokio::spawn(
                    TurnPreparationGuard::new(
                        config.clone(),
                        "thread".to_string(),
                        "turn".to_string(),
                    )
                    .cancel(),
                );
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                "cancel_turn"
            }
            "cancel-selection-guard" => {
                let guard = PreparedSelectionGuard::new(
                    selection.clone(),
                    "thread".to_string(),
                    "turn".to_string(),
                );
                guard.mark_local_auth_switched(Arc::clone(&auth));
                let task = tokio::spawn(guard.cancel());
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                "cancel_selection"
            }
            "cancel-root-admission" => {
                let admission = Arc::new(ManagedTurnAdmission::root(
                    selection.clone(),
                    "thread".to_string(),
                    "turn".to_string(),
                    lease().await,
                ));
                let task_admission = Arc::clone(&admission);
                let task = tokio::spawn(async move {
                    let _ = task_admission.cancel_before_start().await;
                });
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                drop(admission);
                "cancel_selection"
            }
            "cancel-child-admission" => {
                let admission = Arc::new(ManagedTurnAdmission::child(
                    selection,
                    "child-thread".to_string(),
                    "child-turn".to_string(),
                    lease().await,
                ));
                let task_admission = Arc::clone(&admission);
                let task = tokio::spawn(async move {
                    let _ = task_admission.cancel_before_start().await;
                });
                wait_for_broker_child(&committed).await;
                task.abort();
                let _ = task.await;
                drop(admission);
                "cancel_observation"
            }
            other => panic!("unexpected replay case {other}"),
        };

        let replay_started = PathBuf::from(format!("{}.replay", committed.display()));
        wait_for_broker_child(&replay_started).await;
        assert!(matches!(
            ensure_process_observations_healthy(),
            Err(TurnAuthError::ProcessObservationReconciliationPending)
        ));
        std::fs::write(format!("{}.release", committed.display()), b"release")
            .expect("release replay response");

        timeout(Duration::from_secs(3), async {
            loop {
                let request_count = std::fs::read_to_string(&request_log)
                    .map(|requests| requests.lines().count())
                    .unwrap_or_default();
                if request_count >= 2
                    && PROCESS_OBSERVATION_RECONCILIATIONS.load(Ordering::Acquire) == 0
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("detached exact replay should finish");
        if case == "cancel-selection-guard" {
            assert!(matches!(
                ensure_process_observations_healthy(),
                Err(TurnAuthError::ProcessObservationPoisoned)
            ));
            assert!(auth.auth_cached().is_none());
            assert!(auth.auth().await.is_none());
        } else {
            ensure_process_observations_healthy()
                .expect("successful exact replay must not poison process");
        }
        let raw_requests = std::fs::read_to_string(request_log).expect("read replay requests");
        let raw_request_lines = raw_requests.lines().collect::<Vec<_>>();
        assert_eq!(raw_request_lines.len(), 2);
        assert_eq!(
            raw_request_lines[0], raw_request_lines[1],
            "Drop must replay byte-identical JSON"
        );
        let requests = raw_request_lines
            .into_iter()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("parse request"))
            .collect::<Vec<_>>();
        assert_eq!(requests[0], requests[1], "Drop must replay exact payload");
        assert_eq!(requests[0]["operation"], expected_operation);
        if matches!(case.as_str(), "complete" | "observe") {
            assert_eq!(requests[0]["rateLimits"]["limitId"], "codex");
            assert_eq!(requests[0]["rateLimitsObservedAtMs"], 1_700_000_000_123_u64);
            assert_eq!(requests[0]["rateLimitsObservationSequence"], 41_u64);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broker_refusal_is_an_admission_error() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let (broker, _, _) = fake_broker(&temp, &serde_json::json!({}), 23);

        let error = prepare_turn(
            managed_config(broker, accounts_home),
            "thread-refused",
            "turn-refused",
        )
        .await
        .expect_err("broker must refuse turn");

        assert!(matches!(
            error,
            TurnAuthError::BrokerRefused { reason_code: None }
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exit_zero_semantic_refusals_are_preserved_for_every_lifecycle_operation() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let refusal = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "refused",
            "reasonCode": "quota_exhausted",
            "message": "secret broker diagnostic must never reach the user",
        });
        let (broker, _, _) = fake_broker(&temp, &refusal, 0);
        let config = managed_config(broker, accounts_home);
        let mut selection = test_selection("primary", "account-primary");
        selection.config = config.clone();

        let errors = vec![
            prepare_turn(config.clone(), "thread", "prepare")
                .await
                .expect_err("prepare refusal"),
            activate_selection(&selection, "thread", "activate")
                .await
                .expect_err("activation refusal"),
            complete_turn(&selection, "thread", "complete", None)
                .await
                .expect_err("completion refusal"),
            cancel_selection_inner(&selection, "thread", "cancel-selection")
                .await
                .expect_err("selection cancellation refusal"),
            cancel_turn_inner(&config, "thread", "cancel-turn")
                .await
                .expect_err("turn cancellation refusal"),
            prepare_observation_inner(&selection, "child-thread", "prepare-observation")
                .await
                .expect_err("observation preparation refusal"),
            activate_observation_inner(&selection, "child-thread", "activate-observation")
                .await
                .expect_err("observation activation refusal"),
            observe_turn(&selection, "child-thread", "observe", None)
                .await
                .expect_err("observation refusal"),
            cancel_observation_inner(&selection, "child-thread", "cancel-observation")
                .await
                .expect_err("observation cancellation refusal"),
        ];

        for error in errors {
            assert!(matches!(
                error,
                TurnAuthError::BrokerRefused {
                    reason_code: Some(ref reason_code)
                } if reason_code == "quota_exhausted"
            ));
            assert_eq!(error.reason_code(), "quota_exhausted");
            assert!(!error.to_string().contains("secret broker diagnostic"));
        }
    }

    #[test]
    fn semantic_refusal_reason_code_is_bounded_and_sanitized() {
        let unsafe_refusal = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "refused",
            "reasonCode": "secret value with spaces",
            "message": "ignored",
        });
        let error = decode_broker_response::<serde_json::Value>(
            &serde_json::to_vec(&unsafe_refusal).expect("serialize refusal"),
        )
        .expect_err("unsafe reason code must not become diagnostics");
        assert!(matches!(error, TurnAuthError::InvalidResponse));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broker_cannot_escape_managed_accounts_home() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        let outside_home = temp.path().join("outside");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        std::fs::create_dir_all(&outside_home).expect("create outside home");
        let ready = serde_json::json!({
            "protocolVersion": TURN_AUTH_PROTOCOL_VERSION,
            "status": "ready",
            "selectionId": "selection-outside",
            "label": "outside",
            "authHome": outside_home,
            "expectedAccountId": "account-outside",
            "priorThreadLabel": null,
            "priorThreadAccountId": null,
        });
        let (broker, _, _) = fake_broker(&temp, &ready, 0);

        let error = prepare_turn(
            managed_config(broker, accounts_home),
            "thread-outside",
            "turn-outside",
        )
        .await
        .expect_err("outside account home must be rejected");

        assert!(matches!(error, TurnAuthError::InvalidAuthHome));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broker_environment_clears_secret_sentinels() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let broker = temp.path().join("env-broker");
        std::fs::write(
            &broker,
            "#!/bin/sh\nprintf '%s\\n%s\\n%s\\n' \"${OPENAI_API_KEY-unset}\" \"${CODEX_HOME-unset}\" \"${CODEX_ACCOUNTS_HOME-unset}\"\n",
        )
        .expect("write environment broker");
        std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o700))
            .expect("make environment broker executable");

        let mut command = Command::new(&broker);
        // Model a secret-bearing parent command environment. The production
        // sanitizer must clear these before restoring its minimal allowlist.
        command.env("OPENAI_API_KEY", "openai-secret-sentinel");
        command.env("CODEX_HOME", "codex-secret-sentinel");
        configure_broker_environment(&mut command, &accounts_home);
        let output = command.output().await.expect("run environment broker");
        assert!(output.status.success());
        let lines = String::from_utf8(output.stdout)
            .expect("utf8 broker output")
            .lines()
            .map(str::to_string)
            .collect::<Vec<_>>();
        assert_eq!(
            lines,
            vec![
                "unset".to_string(),
                "unset".to_string(),
                accounts_home.display().to_string(),
            ]
        );
    }

    #[cfg(unix)]
    async fn wait_for_broker_child(child_ready: &Path) {
        timeout(Duration::from_secs(2), async {
            while !child_ready.exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("fake broker must start its child");
    }

    #[cfg(unix)]
    fn descendant_broker(temp: &tempfile::TempDir) -> (PathBuf, PathBuf, PathBuf) {
        let broker = temp.path().join("descendant-broker");
        let child_ready = temp.path().join("child-ready");
        let orphan_sentinel = temp.path().join("orphan-sentinel");
        std::fs::write(
            &broker,
            format!(
                "#!/bin/sh\ncat >/dev/null\n(sleep 2; printf orphan > '{}') &\nprintf ready > '{}'\nsleep 30\n",
                orphan_sentinel.display(),
                child_ready.display(),
            ),
        )
        .expect("write descendant broker");
        std::fs::set_permissions(&broker, std::fs::Permissions::from_mode(0o700))
            .expect("make descendant broker executable");
        (broker, child_ready, orphan_sentinel)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broker_timeout_kills_its_entire_process_group() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let (broker, child_ready, orphan_sentinel) = descendant_broker(&temp);

        let result = invoke_broker::<_, serde_json::Value>(
            &broker,
            &accounts_home,
            &serde_json::json!({"operation": "timeout_test"}),
            Duration::from_secs(1),
        )
        .await;

        assert!(matches!(result, Err(TurnAuthError::BrokerTimeout)));
        wait_for_broker_child(&child_ready).await;
        tokio::time::sleep(Duration::from_millis(1_200)).await;
        assert!(
            !orphan_sentinel.exists(),
            "the timed-out broker's descendant must not outlive its process group"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_broker_exchange_kills_its_entire_process_group() {
        let temp = tempfile::tempdir().expect("tempdir");
        let accounts_home = temp.path().join("accounts");
        std::fs::create_dir_all(&accounts_home).expect("create accounts home");
        let (broker, child_ready, orphan_sentinel) = descendant_broker(&temp);
        let task_accounts_home = accounts_home.clone();

        let exchange = tokio::spawn(async move {
            invoke_broker::<_, serde_json::Value>(
                &broker,
                &task_accounts_home,
                &serde_json::json!({"operation": "drop_test"}),
                Duration::from_secs(30),
            )
            .await
        });
        wait_for_broker_child(&child_ready).await;
        exchange.abort();
        let _ = exchange.await;

        tokio::time::sleep(Duration::from_millis(2_200)).await;
        assert!(
            !orphan_sentinel.exists(),
            "a cancelled broker exchange must not leave descendants running"
        );
    }

    #[tokio::test]
    async fn account_epoch_write_waits_for_active_turn_read_lease() {
        let auth = codex_login::AuthManager::from_auth_for_testing(
            codex_login::CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        );
        let read = auth.acquire_auth_epoch_read().await;
        let waiting_auth = Arc::clone(&auth);
        let mut write = tokio::spawn(async move { waiting_auth.acquire_auth_epoch_write().await });
        tokio::task::yield_now().await;
        assert!(!write.is_finished());

        drop(read);
        let acquired = timeout(Duration::from_secs(1), &mut write)
            .await
            .expect("write lease should unblock")
            .expect("write task should finish");
        drop(acquired);
    }

    #[tokio::test]
    async fn child_shares_active_epoch_lease_ahead_of_queued_writer() {
        let auth = codex_login::AuthManager::from_auth_for_testing(
            codex_login::CodexAuth::create_dummy_chatgpt_auth_for_testing(),
        );
        let root_write = auth.acquire_auth_epoch_write().await;
        let root_read =
            auth.publish_auth_epoch_read(tokio::sync::OwnedRwLockWriteGuard::downgrade(root_write));

        let waiting_auth = Arc::clone(&auth);
        let mut write = tokio::spawn(async move { waiting_auth.acquire_auth_epoch_write().await });
        tokio::task::yield_now().await;
        assert!(!write.is_finished());

        let child_read = timeout(
            Duration::from_secs(1),
            auth.acquire_or_share_auth_epoch_read(),
        )
        .await
        .expect("child must clone the admitted read instead of queueing behind writer");
        assert!(!write.is_finished());

        drop(root_read);
        tokio::task::yield_now().await;
        assert!(
            !write.is_finished(),
            "the child keeps the family account epoch active"
        );
        drop(child_read);

        let acquired = timeout(Duration::from_secs(1), &mut write)
            .await
            .expect("writer should unblock after every family lease is dropped")
            .expect("write task should finish");
        drop(acquired);
    }
}
