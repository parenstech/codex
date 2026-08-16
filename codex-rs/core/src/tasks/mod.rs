mod compact;
mod lifecycle;
mod regular;
mod review;
mod user_shell;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use futures::future::BoxFuture;
use tokio::select;
use tokio::sync::Notify;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use tracing::Instrument;
use tracing::Span;
use tracing::field;
use tracing::info_span;
use tracing::trace;
use tracing::trace_span;
use tracing::warn;

use crate::codex_thread::BackgroundTerminalInfo;
use crate::config::Config;
use crate::context::ContextualUserFragment;
use crate::hook_runtime::inspect_pending_input;
use crate::hook_runtime::record_additional_contexts;
use crate::hook_runtime::record_pending_input;
use crate::session::TurnInput;
use crate::session::session::Session;
use crate::session::turn_context::TurnContext;
use crate::state::ActiveTurn;
use crate::state::PendingAdmission;
use crate::state::RunningTask;
use crate::state::TaskKind;
use codex_analytics::TurnProfileFact;
use codex_analytics::TurnTokenUsageFact;
use codex_otel::SessionTelemetry;
use codex_otel::TURN_E2E_DURATION_METRIC;
use codex_otel::TURN_MEMORY_METRIC;
use codex_otel::TURN_NETWORK_PROXY_METRIC;
use codex_otel::TURN_TOKEN_USAGE_METRIC;
use codex_otel::TURN_TOOL_CALL_METRIC;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::EventMsg;
use codex_protocol::protocol::MultiAgentVersion;
use codex_protocol::protocol::TokenUsage;
use codex_protocol::protocol::TurnAbortReason;
use codex_protocol::protocol::TurnAbortedEvent;
use codex_protocol::protocol::TurnCompleteEvent;
use codex_protocol::protocol::WarningEvent;

use codex_features::Feature;
use codex_login::CodexAuth;
use codex_protocol::account::PlanType;
use codex_protocol::error::CodexErr;
use codex_protocol::error::CodexErrorDetails;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::models::ContentItem;
use codex_protocol::protocol::Event;
pub(crate) use compact::CompactTask;
pub(crate) use regular::RegularTask;
pub(crate) use review::ReviewTask;
pub(crate) use user_shell::UserShellCommandMode;
pub(crate) use user_shell::UserShellCommandTask;
pub(crate) use user_shell::execute_user_shell_command;

const GRACEFULL_INTERRUPTION_TIMEOUT_MS: u64 = 100;
const TASK_COMPACT_METRIC: &str = "codex.task.compact";

pub(crate) type SessionTaskResult = CodexResult<Option<String>>;

pub(crate) enum MailboxParentProvenance {
    Ignore,
    Attribute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterruptedTurnHistoryMarker {
    Disabled,
    ContextualUser,
    Developer,
}

impl InterruptedTurnHistoryMarker {
    pub(crate) fn from_config_and_version(
        config: &Config,
        multi_agent_version: MultiAgentVersion,
    ) -> Self {
        if !config.agent_interrupt_message_enabled {
            return Self::Disabled;
        }
        if multi_agent_version == MultiAgentVersion::V2 {
            Self::Developer
        } else {
            Self::ContextualUser
        }
    }
}

/// Shared model-visible marker used by both the real interrupt path and
/// interrupted fork snapshots.
pub(crate) fn interrupted_turn_history_marker(
    marker: InterruptedTurnHistoryMarker,
) -> Option<ResponseItem> {
    match marker {
        InterruptedTurnHistoryMarker::Disabled => None,
        InterruptedTurnHistoryMarker::ContextualUser => Some(ContextualUserFragment::into(
            crate::context::TurnAborted::new(crate::context::TurnAborted::INTERRUPTED_GUIDANCE),
        )),
        InterruptedTurnHistoryMarker::Developer => {
            let marker = crate::context::TurnAborted::new(
                crate::context::TurnAborted::INTERRUPTED_DEVELOPER_GUIDANCE,
            );
            Some(ResponseItem::Message {
                id: None,
                role: "developer".to_string(),
                content: vec![ContentItem::InputText {
                    text: marker.render(),
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            })
        }
    }
}

fn emit_turn_network_proxy_metric(
    session_telemetry: &SessionTelemetry,
    network_proxy_active: bool,
    tmp_mem: (&str, &str),
) {
    let active = if network_proxy_active {
        "true"
    } else {
        "false"
    };
    session_telemetry.counter(
        TURN_NETWORK_PROXY_METRIC,
        /*inc*/ 1,
        &[("active", active), tmp_mem],
    );
}

fn emit_turn_memory_metric(
    session_telemetry: &SessionTelemetry,
    feature_enabled: bool,
    config_enabled: bool,
    has_citations: bool,
) {
    let read_allowed = feature_enabled && config_enabled;
    session_telemetry.counter(
        TURN_MEMORY_METRIC,
        /*inc*/ 1,
        &[
            ("read_allowed", bool_tag(read_allowed)),
            ("feature_enabled", bool_tag(feature_enabled)),
            ("config_use_memories", bool_tag(config_enabled)),
            ("has_citations", bool_tag(has_citations)),
        ],
    );
}

pub(crate) fn emit_compact_metric(
    session_telemetry: &SessionTelemetry,
    compact_type: &'static str,
    manual: bool,
) {
    session_telemetry.counter(
        TASK_COMPACT_METRIC,
        /*inc*/ 1,
        &[("type", compact_type), ("manual", bool_tag(manual))],
    );
}

fn bool_tag(value: bool) -> &'static str {
    if value { "true" } else { "false" }
}

fn turn_auth_error(err: crate::turn_auth::TurnAuthError) -> CodexErr {
    tracing::warn!(reason = err.reason_code(), "turn auth admission failed");
    if matches!(
        err,
        crate::turn_auth::TurnAuthError::ProcessObservationPoisoned
    ) {
        return managed_auth_restart_required_error();
    }
    CodexErr::InvalidRequest(format!(
        "Codex could not select an account before this turn; retry the prompt ({err})"
    ))
}

fn managed_auth_restart_required_error() -> CodexErr {
    CodexErr::InvalidRequest(
        "Codex could not safely reconcile the managed account change; restart Codex before retrying"
            .to_string(),
    )
}

fn managed_personal_account_id(auth: &CodexAuth) -> Option<String> {
    if !matches!(auth, CodexAuth::Chatgpt(_))
        || !matches!(
            auth.account_plan_type(),
            Some(
                PlanType::Free | PlanType::Go | PlanType::Plus | PlanType::Pro | PlanType::ProLite
            )
        )
        || auth.get_token().is_err()
    {
        return None;
    }
    auth.get_account_id()
}

async fn reconcile_cancelled_selection(
    auth_manager: &codex_login::AuthManager,
    account_epoch: &tokio::sync::OwnedRwLockWriteGuard<()>,
    selected: &crate::turn_auth::PreparedSelection,
    prior_recorded_selection: Option<&crate::turn_auth::PreparedSelection>,
    prior_auth_home: &Path,
    prior_auth_account_id: Option<&str>,
    local_switch_completed: bool,
    cancellation: Result<crate::turn_auth::CancelSelectionOutcome, crate::turn_auth::TurnAuthError>,
) -> Option<crate::turn_auth::CancelSelectionDisposition> {
    use crate::turn_auth::CancelSelectionDisposition;

    let disposition = match cancellation
        .and_then(|outcome| outcome.reconcile_against(selected, prior_recorded_selection))
    {
        Ok(disposition) => disposition,
        Err(_) => {
            crate::turn_auth::poison_process_observations();
            auth_manager.quarantine_managed_auth(account_epoch);
            warn!("managed account activation could not be reconciled; authentication quarantined");
            return None;
        }
    };
    let reconciled = match disposition {
        CancelSelectionDisposition::RestorePrior => {
            let current_recorded = crate::turn_auth::current_recorded_selection().await;
            if current_recorded.as_ref() != prior_recorded_selection {
                false
            } else if !local_switch_completed {
                true
            } else {
                let local_already_prior = auth_manager.auth_home() == prior_auth_home
                    && auth_manager
                        .auth_cached()
                        .and_then(|auth| auth.get_account_id())
                        .as_deref()
                        == prior_auth_account_id;
                if local_already_prior {
                    true
                } else if let Some(prior_auth_account_id) = prior_auth_account_id {
                    auth_manager
                        .switch_auth_home(account_epoch, prior_auth_home, prior_auth_account_id)
                        .await
                        .is_ok()
                        && auth_manager
                            .auth_cached()
                            .and_then(|auth| auth.get_account_id())
                            .as_deref()
                            == Some(prior_auth_account_id)
                } else {
                    false
                }
            }
        }
        CancelSelectionDisposition::RetainSelected => {
            let local_is_selected = auth_manager.auth_home() == selected.auth_home()
                && auth_manager
                    .auth_cached()
                    .and_then(|auth| auth.get_account_id())
                    .as_deref()
                    == Some(selected.expected_account_id());
            let local_is_selected = local_is_selected
                || auth_manager
                    .switch_auth_home(
                        account_epoch,
                        selected.auth_home(),
                        selected.expected_account_id(),
                    )
                    .await
                    .is_ok()
                    && auth_manager
                        .auth_cached()
                        .and_then(|auth| auth.get_account_id())
                        .as_deref()
                        == Some(selected.expected_account_id());
            if local_is_selected {
                crate::turn_auth::record_current_selection(selected).await;
            }
            local_is_selected
        }
    };
    if !reconciled {
        // The broker's authoritative state could not be matched locally. Keep
        // the epoch writer while making auth unavailable for the rest of this
        // process, then fail every subsequent managed admission until restart.
        crate::turn_auth::poison_process_observations();
        auth_manager.quarantine_managed_auth(account_epoch);
        warn!("managed account activation could not be reconciled; authentication quarantined");
    }
    reconciled.then_some(disposition)
}

struct PendingAdmissionScope {
    session: Arc<Session>,
    pending: Arc<PendingAdmission>,
    armed: bool,
}

impl PendingAdmissionScope {
    async fn install(session: &Arc<Session>, turn_id: &str) -> CodexResult<Self> {
        let pending = Arc::new(PendingAdmission::new(turn_id.to_string()));
        if !session.pending_admission_registry.try_register(&pending) {
            pending.cancel();
            pending.mark_cleanup_finished();
            return Err(CodexErr::TurnAborted);
        }
        let installed = {
            let mut active = session.active_turn.lock().await;
            let active_turn = active.get_or_insert_with(ActiveTurn::default);
            if active_turn.task.is_some() || active_turn.pending_admission.is_some() {
                false
            } else {
                active_turn.pending_admission = Some(Arc::clone(&pending));
                active_turn.preserve_for_managed_admission_retry = false;
                true
            }
        };
        if !installed || pending.is_cancelled() {
            if installed {
                let mut active = session.active_turn.lock().await;
                if let Some(active_turn) = active.as_mut()
                    && active_turn
                        .pending_admission
                        .as_ref()
                        .is_some_and(|candidate| Arc::ptr_eq(candidate, &pending))
                {
                    active_turn.pending_admission = None;
                    active_turn.preserve_for_managed_admission_retry = true;
                }
            }
            session.pending_admission_registry.clear_if(&pending);
            pending.cancel();
            pending.mark_cleanup_finished();
            return Err(CodexErr::TurnAborted);
        }
        Ok(Self {
            session: Arc::clone(session),
            pending,
            armed: true,
        })
    }

    fn pending(&self) -> &Arc<PendingAdmission> {
        &self.pending
    }

    async fn owns_active_turn(&self) -> bool {
        let active = self.session.active_turn.lock().await;
        active
            .as_ref()
            .and_then(|turn| turn.pending_admission.as_ref())
            .is_some_and(|candidate| {
                Arc::ptr_eq(candidate, &self.pending) && !candidate.is_cancelled()
            })
    }

    fn disarm_after_turn_started(&mut self, active_turn: &mut ActiveTurn) {
        if active_turn
            .pending_admission
            .as_ref()
            .is_some_and(|candidate| Arc::ptr_eq(candidate, &self.pending))
        {
            active_turn.pending_admission = None;
        }
        self.session
            .pending_admission_registry
            .clear_if(&self.pending);
        self.pending.mark_cleanup_finished();
        self.armed = false;
    }

    async fn clear(&mut self) {
        if !self.armed {
            return;
        }
        {
            let mut active = self.session.active_turn.lock().await;
            if let Some(active_turn) = active.as_mut()
                && active_turn
                    .pending_admission
                    .as_ref()
                    .is_some_and(|candidate| Arc::ptr_eq(candidate, &self.pending))
            {
                active_turn.pending_admission = None;
                active_turn.preserve_for_managed_admission_retry = true;
            }
        }
        self.session
            .pending_admission_registry
            .clear_if(&self.pending);
        self.pending.mark_cleanup_finished();
        self.armed = false;
    }
}

/// Deterministic test barrier for the interval after a managed RunningTask is
/// installed but before selected-account settings and TurnStarted are durable.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct ManagedPostInstallStartLatch {
    reached: CancellationToken,
    release: CancellationToken,
}

#[cfg(test)]
impl ManagedPostInstallStartLatch {
    pub(crate) async fn wait_until_reached(&self) {
        self.reached.cancelled().await;
    }

    pub(crate) fn release(&self) {
        self.release.cancel();
    }

    async fn reach_and_wait(&self) {
        self.reached.cancel();
        self.release.cancelled().await;
    }
}

impl Drop for PendingAdmissionScope {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.pending.cancel();
        self.session
            .pending_admission_registry
            .clear_if(&self.pending);
        let session = Arc::clone(&self.session);
        let pending = Arc::clone(&self.pending);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let mut active = session.active_turn.lock().await;
                if let Some(active_turn) = active.as_mut()
                    && active_turn
                        .pending_admission
                        .as_ref()
                        .is_some_and(|candidate| Arc::ptr_eq(candidate, &pending))
                {
                    active_turn.pending_admission = None;
                    active_turn.preserve_for_managed_admission_retry = true;
                }
                pending.mark_cleanup_finished();
            });
        } else {
            self.pending.mark_cleanup_finished();
        }
    }
}

/// Async task that drives a [`Session`] turn.
///
/// Implementations encapsulate a specific Codex workflow (regular chat,
/// reviews, ghost snapshots, etc.). Each task instance is owned by a
/// [`Session`] and executed on a background Tokio task. The trait is
/// intentionally small: implementers identify themselves via
/// [`SessionTask::kind`], perform their work in [`SessionTask::run`], and may
/// release resources in [`SessionTask::abort`].
pub(crate) trait SessionTask: Send + Sync + 'static {
    /// Describes the type of work the task performs so the session can
    /// surface it in telemetry and UI.
    fn kind(&self) -> TaskKind;

    /// Returns the tracing name for a spawned task span.
    fn span_name(&self) -> &'static str;

    /// Whether this task can issue a model request and must therefore retain
    /// the process account epoch for its lifetime.
    fn uses_model_auth(&self) -> bool {
        true
    }

    /// Executes the task until completion or cancellation.
    ///
    /// Implementations typically stream protocol events using `session` and
    /// `ctx`, returning an optional final agent message when finished. The
    /// provided `cancellation_token` is cancelled when the session requests an
    /// abort; implementers should watch for it and terminate quickly once it
    /// fires. Returning [`Some`] yields a final message that
    /// [`Session::on_task_finished`] will emit to the client. Returning
    /// [`CodexErr::TurnAborted`] completes the task through the aborted-turn
    /// lifecycle instead.
    fn run(
        self: Arc<Self>,
        session: Arc<Session>,
        ctx: Arc<TurnContext>,
        input: Vec<TurnInput>,
        cancellation_token: CancellationToken,
    ) -> impl std::future::Future<Output = SessionTaskResult> + Send;

    /// Gives the task a chance to perform cleanup after an abort.
    ///
    /// The default implementation is a no-op; override this if additional
    /// teardown or notifications are required once
    /// [`Session::abort_all_tasks`] cancels the task.
    fn abort(
        &self,
        session: Arc<Session>,
        ctx: Arc<TurnContext>,
    ) -> impl std::future::Future<Output = ()> + Send {
        async move {
            let _ = (session, ctx);
        }
    }
}

pub(crate) trait AnySessionTask: Send + Sync + 'static {
    fn kind(&self) -> TaskKind;

    fn span_name(&self) -> &'static str;

    fn uses_model_auth(&self) -> bool;

    fn run(
        self: Arc<Self>,
        session: Arc<Session>,
        ctx: Arc<TurnContext>,
        input: Vec<TurnInput>,
        cancellation_token: CancellationToken,
    ) -> BoxFuture<'static, SessionTaskResult>;

    fn abort<'a>(&'a self, session: Arc<Session>, ctx: Arc<TurnContext>) -> BoxFuture<'a, ()>;
}

impl<T> AnySessionTask for T
where
    T: SessionTask,
{
    fn kind(&self) -> TaskKind {
        SessionTask::kind(self)
    }

    fn span_name(&self) -> &'static str {
        SessionTask::span_name(self)
    }

    fn uses_model_auth(&self) -> bool {
        SessionTask::uses_model_auth(self)
    }

    fn run(
        self: Arc<Self>,
        session: Arc<Session>,
        ctx: Arc<TurnContext>,
        input: Vec<TurnInput>,
        cancellation_token: CancellationToken,
    ) -> BoxFuture<'static, SessionTaskResult> {
        Box::pin(SessionTask::run(
            self,
            session,
            ctx,
            input,
            cancellation_token,
        ))
    }

    fn abort<'a>(&'a self, session: Arc<Session>, ctx: Arc<TurnContext>) -> BoxFuture<'a, ()> {
        Box::pin(SessionTask::abort(self, session, ctx))
    }
}

impl Session {
    pub async fn spawn_task<T: SessionTask>(
        self: &Arc<Self>,
        turn_context: Arc<TurnContext>,
        input: Vec<TurnInput>,
        task: T,
    ) {
        let _ = self.try_spawn_task(turn_context, input, task).await;
    }

    pub(crate) async fn try_spawn_task<T: SessionTask>(
        self: &Arc<Self>,
        turn_context: Arc<TurnContext>,
        input: Vec<TurnInput>,
        task: T,
    ) -> CodexResult<()> {
        self.abort_all_tasks(TurnAbortReason::Replaced).await;
        self.clear_connector_selection().await;
        self.start_task(turn_context, input, task, MailboxParentProvenance::Ignore)
            .await
    }

    pub(crate) fn start_task<T: SessionTask>(
        self: &Arc<Self>,
        turn_context: Arc<TurnContext>,
        input: Vec<TurnInput>,
        task: T,
        mailbox_parent_provenance: MailboxParentProvenance,
    ) -> BoxFuture<'_, CodexResult<()>> {
        let task: Arc<dyn AnySessionTask> = Arc::new(task);
        Box::pin(self.start_task_inner(turn_context, input, task, mailbox_parent_provenance))
    }

    async fn start_task_inner(
        self: &Arc<Self>,
        turn_context: Arc<TurnContext>,
        input: Vec<TurnInput>,
        task: Arc<dyn AnySessionTask>,
        mailbox_parent_provenance: MailboxParentProvenance,
    ) -> CodexResult<()> {
        let task_kind = task.kind();
        let span_name = task.span_name();
        let managed_pending =
            task.uses_model_auth() && crate::turn_auth::managed_turn_auth_configured();
        let mut pending_scope = if managed_pending {
            Some(PendingAdmissionScope::install(self, &turn_context.sub_id).await?)
        } else {
            None
        };
        let pending_cancellation = pending_scope
            .as_ref()
            .map(|scope| scope.pending().cancellation_token());
        let managed_auth = if task.uses_model_auth() {
            match self
                .prepare_managed_turn_auth(
                    turn_context.as_ref(),
                    &input,
                    pending_cancellation.as_ref(),
                )
                .await
            {
                Ok(admission) => admission,
                Err(err) => {
                    if let Some(scope) = pending_scope.as_mut() {
                        scope.clear().await;
                    }
                    if matches!(err.details(), CodexErrorDetails::TurnAborted) {
                        return Err(err);
                    }
                    self.send_event_raw(Event {
                        id: turn_context.sub_id.clone(),
                        msg: EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                    })
                    .await;
                    return Err(err);
                }
            }
        } else {
            None
        };
        let (mut turn_context, mut effective_plugins_generation) = if managed_auth.is_some() {
            self.refresh_account_scoped_turn_context_with_plugin_generation(turn_context)
                .await
        } else {
            (turn_context, 0)
        };
        if let Some(scope) = pending_scope.as_ref()
            && !scope.owns_active_turn().await
        {
            if let Some(admission) = managed_auth.as_ref()
                && let Err(err) = admission.cancel_before_start().await
            {
                warn!(reason = err.reason_code(), "turn auth cancellation failed");
            }
            if let Some(scope) = pending_scope.as_mut() {
                scope.clear().await;
            }
            return Err(CodexErr::TurnAborted);
        }
        if managed_auth.is_none() {
            // Preserve the stock task-start path when managed authentication is
            // not configured.
            let started_at = Instant::now();
            let turn_started_at_unix_ms = turn_context
                .turn_timing_state
                .mark_turn_started(started_at)
                .await;
            turn_context
                .turn_metadata_state
                .set_turn_started_at_unix_ms(turn_started_at_unix_ms);
            let token_usage_at_turn_start = self.total_token_usage().await.unwrap_or_default();
            let cancellation_token = CancellationToken::new();
            let done = Arc::new(Notify::new());
            self.services
                .guardian_rejection_circuit_breaker
                .lock()
                .await
                .clear_turn(&turn_context.sub_id);
            let (pending_items, parent_turn_id) =
                self.input_queue.get_pending_input(&self.active_turn).await;
            if let (MailboxParentProvenance::Attribute, Some(id)) =
                (mailbox_parent_provenance, parent_turn_id)
            {
                turn_context.turn_metadata_state.set_parent_turn_id(id);
            }
            let turn_state = {
                let mut active = self.active_turn.lock().await;
                let turn = active.get_or_insert_with(ActiveTurn::default);
                debug_assert!(turn.task.is_none());
                Arc::clone(&turn.turn_state)
            };
            turn_state.lock().await.token_usage_at_turn_start = token_usage_at_turn_start.clone();
            self.input_queue
                .extend_pending_input_for_turn_state(turn_state.as_ref(), pending_items)
                .await;
            self.emit_turn_start_lifecycle(turn_context.as_ref(), &token_usage_at_turn_start)
                .await;

            let mut active = self.active_turn.lock().await;
            let turn = active.get_or_insert_with(ActiveTurn::default);
            debug_assert!(turn.task.is_none());
            let agent_execution_guard = self.services.agent_control.execution_guard(
                turn_context.multi_agent_version,
                &turn_context.session_source,
            );
            let done_clone = Arc::clone(&done);
            let session = Arc::clone(self);
            let ctx = Arc::clone(&turn_context);
            let task_for_run = Arc::clone(&task);
            let task_cancellation_token = cancellation_token.child_token();
            let reasoning_effort = turn_context.effective_reasoning_effort_for_tracing();
            let task_span = info_span!(
                "turn",
                otel.name = span_name,
                thread.id = %self.thread_id,
                turn.id = %turn_context.sub_id,
                model = %turn_context.model_info.slug,
                codex.turn.reasoning_effort = %reasoning_effort,
                codex.turn.token_usage.input_tokens = field::Empty,
                codex.turn.token_usage.cached_input_tokens = field::Empty,
                codex.turn.token_usage.cache_write_input_tokens = field::Empty,
                codex.turn.token_usage.non_cached_input_tokens = field::Empty,
                codex.turn.token_usage.output_tokens = field::Empty,
                codex.turn.token_usage.reasoning_output_tokens = field::Empty,
                codex.turn.token_usage.total_tokens = field::Empty,
            );
            let handle = tokio::spawn(
                async move {
                    let ctx_for_finish = Arc::clone(&ctx);
                    let task_result = task_for_run
                        .run(
                            Arc::clone(&session),
                            ctx,
                            input,
                            task_cancellation_token.child_token(),
                        )
                        .instrument(trace_span!("session_task.run"))
                        .await;
                    let sess = Arc::clone(&session);
                    if let Err(err) = sess.flush_rollout().await {
                        warn!("failed to flush rollout before completing turn: {err}");
                        sess.send_event(
                            ctx_for_finish.as_ref(),
                            EventMsg::Warning(WarningEvent {
                                message: format!(
                                    "Failed to save the conversation transcript; Codex will continue retrying. Error: {err}"
                                ),
                            }),
                        )
                        .await;
                    }
                    if !task_cancellation_token.is_cancelled() {
                        sess.on_task_finished(Arc::clone(&ctx_for_finish), task_result)
                            .await;
                    }
                    done_clone.notify_waiters();
                }
                .instrument(task_span),
            );
            let timer = turn_context
                .session_telemetry
                .start_timer(TURN_E2E_DURATION_METRIC, &[])
                .ok();
            turn.task = Some(RunningTask {
                done,
                handle: AbortOnDropHandle::new(handle),
                kind: task_kind,
                task,
                cancellation_token,
                turn_context: Arc::clone(&turn_context),
                managed_auth: None,
                rate_limits_observation_cursor: 0,
                _agent_execution_guard: agent_execution_guard,
                _timer: timer,
            });
            return Ok(());
        }

        let managed_auth = managed_auth.expect("managed admission checked above");
        let mut pending_scope = pending_scope.expect("managed pending admission installed");
        let token_usage_at_turn_start = self.total_token_usage().await.unwrap_or_default();
        self.services
            .guardian_rejection_circuit_breaker
            .lock()
            .await
            .clear_turn(&turn_context.sub_id);
        let turn_state = {
            let active = self.active_turn.lock().await;
            let Some(turn) = active.as_ref() else {
                drop(active);
                managed_auth.cancel_before_start().await.ok();
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            };
            let owns_pending = turn
                .pending_admission
                .as_ref()
                .is_some_and(|candidate| Arc::ptr_eq(candidate, pending_scope.pending()));
            if !owns_pending || pending_scope.pending().is_cancelled() {
                drop(active);
                managed_auth.cancel_before_start().await.ok();
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            }
            Arc::clone(&turn.turn_state)
        };
        turn_state.lock().await.token_usage_at_turn_start = token_usage_at_turn_start.clone();

        loop {
            if !pending_scope.owns_active_turn().await {
                managed_auth.cancel_before_start().await.ok();
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            }
            if let Err(err) = self
                .validate_managed_account_settings(turn_context.as_ref())
                .await
            {
                if let Err(cleanup_err) = managed_auth.cancel_before_start().await {
                    warn!(
                        reason = cleanup_err.reason_code(),
                        "turn auth cancellation failed"
                    );
                }
                pending_scope.clear().await;
                self.send_event_raw(Event {
                    id: turn_context.sub_id.clone(),
                    msg: EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                })
                .await;
                return Err(err);
            }
            let rate_limits_observation_cursor = self.rate_limits_observation_cursor().await;
            let pending_cancellation = pending_scope.pending().cancellation_token();
            let effective_plugins_guard = tokio::select! {
                biased;
                _ = pending_cancellation.cancelled() => {
                    managed_auth.cancel_before_start().await.ok();
                    pending_scope.clear().await;
                    return Err(CodexErr::TurnAborted);
                }
                guard = self.services.plugins_manager.acquire_effective_plugins_epoch_read() => guard,
            };
            if effective_plugins_guard.generation() != effective_plugins_generation {
                drop(effective_plugins_guard);
                self.mark_account_runtime_dirty();
                if let Err(err) = self.rebind_account_scoped_runtime().await {
                    if let Err(cleanup_err) = managed_auth.cancel_before_start().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth cancellation failed"
                        );
                    }
                    pending_scope.clear().await;
                    self.send_event_raw(Event {
                        id: turn_context.sub_id.clone(),
                        msg: EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                    })
                    .await;
                    return Err(err);
                }
                (turn_context, effective_plugins_generation) = self
                    .refresh_account_scoped_turn_context_with_plugin_generation(turn_context)
                    .await;
                continue;
            }
            let mut active = self.active_turn.lock().await;
            let Some(turn) = active.as_mut() else {
                drop(active);
                drop(effective_plugins_guard);
                managed_auth.cancel_before_start().await.ok();
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            };
            let owns_pending = turn
                .pending_admission
                .as_ref()
                .is_some_and(|candidate| Arc::ptr_eq(candidate, pending_scope.pending()));
            if !owns_pending || pending_scope.pending().is_cancelled() {
                drop(active);
                drop(effective_plugins_guard);
                managed_auth.cancel_before_start().await.ok();
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            }
            let Some(account_runtime_guard) =
                self.acquire_account_runtime_commit_guard(managed_auth.expected_account_id())
            else {
                drop(active);
                drop(effective_plugins_guard);
                if let Err(err) = self.rebind_account_scoped_runtime().await {
                    if let Err(cleanup_err) = managed_auth.cancel_before_start().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth cancellation failed"
                        );
                    }
                    pending_scope.clear().await;
                    self.send_event_raw(Event {
                        id: turn_context.sub_id.clone(),
                        msg: EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                    })
                    .await;
                    return Err(err);
                }
                (turn_context, effective_plugins_generation) = self
                    .refresh_account_scoped_turn_context_with_plugin_generation(turn_context)
                    .await;
                continue;
            };

            let cancellation_token = pending_scope.pending().cancellation_token();
            let done = Arc::new(Notify::new());
            let agent_execution_guard = self.services.agent_control.execution_guard(
                turn_context.multi_agent_version,
                &turn_context.session_source,
            );
            let done_clone = Arc::clone(&done);
            let session = Arc::clone(self);
            let ctx = Arc::clone(&turn_context);
            let task_for_run = Arc::clone(&task);
            let task_cancellation_token = cancellation_token.child_token();
            let (start_tx, start_rx) = oneshot::channel::<Vec<TurnInput>>();
            let reasoning_effort = turn_context.effective_reasoning_effort_for_tracing();
            let task_span = info_span!(
                "turn",
                otel.name = span_name,
                thread.id = %self.thread_id,
                turn.id = %turn_context.sub_id,
                model = %turn_context.model_info.slug,
                codex.turn.reasoning_effort = %reasoning_effort,
                codex.turn.token_usage.input_tokens = field::Empty,
                codex.turn.token_usage.cached_input_tokens = field::Empty,
                codex.turn.token_usage.cache_write_input_tokens = field::Empty,
                codex.turn.token_usage.non_cached_input_tokens = field::Empty,
                codex.turn.token_usage.output_tokens = field::Empty,
                codex.turn.token_usage.reasoning_output_tokens = field::Empty,
                codex.turn.token_usage.total_tokens = field::Empty,
            );
            let handle = tokio::spawn(
                async move {
                    let task_input = tokio::select! {
                        biased;
                        _ = task_cancellation_token.cancelled() => None,
                        input = start_rx => input.ok(),
                    };
                    let Some(task_input) = task_input else {
                        done_clone.notify_waiters();
                        return;
                    };
                    let task_input = session
                        .commit_additional_context_updates(task_input)
                        .await;
                    let ctx_for_finish = Arc::clone(&ctx);
                    let task_result = task_for_run
                        .run(
                            Arc::clone(&session),
                            ctx,
                            task_input,
                            task_cancellation_token.child_token(),
                        )
                        .instrument(trace_span!("session_task.run"))
                        .await;
                    let sess = Arc::clone(&session);
                    if let Err(err) = sess.flush_rollout().await {
                        warn!("failed to flush rollout before completing turn: {err}");
                        sess.send_event(
                            ctx_for_finish.as_ref(),
                            EventMsg::Warning(WarningEvent {
                                message: format!(
                                    "Failed to save the conversation transcript; Codex will continue retrying. Error: {err}"
                                ),
                            }),
                        )
                        .await;
                    }
                    if !task_cancellation_token.is_cancelled() {
                        sess.on_task_finished(Arc::clone(&ctx_for_finish), task_result)
                            .await;
                    }
                    done_clone.notify_waiters();
                }
                .instrument(task_span),
            );
            let timer = turn_context
                .session_telemetry
                .start_timer(TURN_E2E_DURATION_METRIC, &[])
                .ok();
            let managed_account_id = managed_auth.expected_account_id().to_string();
            managed_auth.commit();
            turn.preserve_for_managed_admission_retry = false;
            turn.task = Some(RunningTask {
                done,
                handle: AbortOnDropHandle::new(handle),
                kind: task_kind,
                task,
                cancellation_token: cancellation_token.clone(),
                turn_context: Arc::clone(&turn_context),
                managed_auth: Some(managed_auth),
                rate_limits_observation_cursor,
                _agent_execution_guard: agent_execution_guard,
                _timer: timer,
            });
            drop(account_runtime_guard);
            drop(effective_plugins_guard);
            #[cfg(test)]
            if let Some(latch) = self
                .services
                .thread_extension_data
                .get::<ManagedPostInstallStartLatch>()
            {
                latch.reach_and_wait().await;
            }
            if let Err(err) = self
                .commit_managed_account_settings(turn_context.as_ref())
                .await
            {
                // Broker activation and the account lease are already durable,
                // but the worker is still blocked on start_rx and TurnStarted
                // has not been emitted. Remove it without an abort lifecycle,
                // close the activated receipt as an uncertain/no-usage turn,
                // and retain queued TurnState input for a corrected retry.
                let mut failed_task = turn
                    .task
                    .take()
                    .expect("managed RunningTask was installed before settings commit");
                turn.preserve_for_managed_admission_retry = true;
                failed_task.cancellation_token.cancel();
                failed_task.handle.abort();
                let failed_managed_auth = failed_task.managed_auth.take();
                drop(failed_task);
                drop(active);
                if let Some(failed_managed_auth) = failed_managed_auth.as_ref() {
                    failed_managed_auth.complete(/*rate_limits*/ None).await;
                }
                drop(failed_managed_auth);
                pending_scope.clear().await;
                self.send_event_raw(Event {
                    id: turn_context.sub_id.clone(),
                    msg: EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                })
                .await;
                return Err(err);
            }
            if pending_scope.pending().is_cancelled() {
                // Connection teardown can cancel the synchronous registry while
                // selected-account settings are being committed. The task is
                // still blocked on start_rx and TurnStarted is not durable, so
                // close the activated broker receipt without publishing any
                // runnable/model work or abort lifecycle.
                let mut cancelled_task = turn
                    .task
                    .take()
                    .expect("managed RunningTask was installed before start cancellation");
                turn.preserve_for_managed_admission_retry = true;
                cancelled_task.cancellation_token.cancel();
                cancelled_task.handle.abort();
                let cancelled_managed_auth = cancelled_task.managed_auth.take();
                drop(cancelled_task);
                drop(active);
                if let Some(cancelled_managed_auth) = cancelled_managed_auth.as_ref() {
                    cancelled_managed_auth.complete(/*rate_limits*/ None).await;
                }
                drop(cancelled_managed_auth);
                pending_scope.clear().await;
                return Err(CodexErr::TurnAborted);
            }
            let started_at = Instant::now();
            let turn_started_at_unix_ms = turn_context
                .turn_timing_state
                .mark_turn_started(started_at)
                .await;
            turn_context
                .turn_metadata_state
                .set_turn_started_at_unix_ms(turn_started_at_unix_ms);
            if turn_context
                .turn_metadata_state
                .claim_turn_started_emission()
            {
                self.send_event(
                    turn_context.as_ref(),
                    EventMsg::TurnStarted(codex_protocol::protocol::TurnStartedEvent {
                        turn_id: turn_context.sub_id.clone(),
                        trace_id: turn_context.trace_id.clone(),
                        started_at: turn_context.turn_timing_state.started_at_unix_secs().await,
                        model_context_window: turn_context.model_context_window(),
                        collaboration_mode_kind: turn_context.mode,
                    }),
                )
                .await;
            }
            // Keep the synchronous connection-close cancellation hook armed
            // until TurnStarted is durably appended. A close that loses this
            // boundary race observes a normal running turn and aborts it.
            pending_scope.disarm_after_turn_started(turn);
            let parent_turn_id = self
                .input_queue
                .commit_mailbox_input_for_started_turn(turn)
                .await;
            if let (MailboxParentProvenance::Attribute, Some(id)) =
                (mailbox_parent_provenance, parent_turn_id)
            {
                turn_context.turn_metadata_state.set_parent_turn_id(id);
            }
            // Interrupt/connection teardown cannot take the newly installed
            // RunningTask until the durable TurnStarted append above finishes.
            drop(active);

            // Resume/fork reconstruction arms this only for encrypted reasoning
            // that predates the current process. Consume it after the managed
            // RunningTask is durable, while its worker is still blocked on
            // start_rx, so a refused/cancelled admission never loses the scrub.
            if self.take_resumed_encrypted_reasoning_sanitization().await {
                self.services
                    .model_client
                    .mark_cross_account_request_history(&managed_account_id);
            }

            self.maybe_emit_model_warnings_for_turn(turn_context.as_ref())
                .await;
            self.emit_turn_start_lifecycle(turn_context.as_ref(), &token_usage_at_turn_start)
                .await;
            if !cancellation_token.is_cancelled() {
                let _ = start_tx.send(input);
            }
            return Ok(());
        }
    }

    fn prepare_managed_turn_auth<'a>(
        self: &'a Arc<Self>,
        turn_context: &'a TurnContext,
        input: &'a [TurnInput],
        cancellation_token: Option<&'a CancellationToken>,
    ) -> BoxFuture<'a, CodexResult<Option<crate::turn_auth::ManagedTurnAdmission>>> {
        Box::pin(async move {
            let Some(config) =
                crate::turn_auth::TurnAuthConfig::from_env().map_err(turn_auth_error)?
            else {
                // Keep the ordinary Codex path byte-for-byte free of broker and
                // account-epoch behavior when the feature is not configured.
                return Ok(None);
            };
            crate::turn_auth::ensure_process_observations_healthy().map_err(turn_auth_error)?;
            let cancellation_token = cancellation_token.ok_or_else(|| {
                CodexErr::InvalidRequest(
                    "managed turn admission is missing its cancellation token".to_string(),
                )
            })?;
            if cancellation_token.is_cancelled() {
                return Err(CodexErr::TurnAborted);
            }

            let auth_manager = Arc::clone(&self.services.auth_manager);
            if turn_context.session_source.is_non_root_agent()
                && let Some(lease) = auth_manager.try_share_auth_epoch_read()
            {
                crate::turn_auth::ensure_process_observations_healthy().map_err(turn_auth_error)?;
                // Share an already-admitted family lease before queueing a fresh
                // read. Tokio's fair RwLock otherwise deadlocks when a parent is
                // waiting for this child while an account-switch writer is queued.
                let selection = crate::turn_auth::current_recorded_selection()
                    .await
                    .ok_or_else(|| {
                        CodexErr::InvalidRequest(
                            "Codex cannot start a managed child turn before a root account reservation"
                                .to_string(),
                        )
                    })?;
                let auth = auth_manager.auth().await.ok_or_else(|| {
                    CodexErr::InvalidRequest(
                        "Codex could not refresh the current account before this child turn"
                            .to_string(),
                    )
                })?;
                let account_id = managed_personal_account_id(&auth).ok_or_else(|| {
                    CodexErr::InvalidRequest(
                        "Codex could not verify the current account before this child turn"
                            .to_string(),
                    )
                })?;
                if account_id != selection.expected_account_id()
                    || auth_manager.auth_home() != selection.auth_home()
                    || auth_manager.refresh_failure_for_auth(&auth).is_some()
                {
                    return Err(CodexErr::InvalidRequest(
                        "Codex could not refresh the current account before this child turn"
                            .to_string(),
                    ));
                }

                let thread_id = self.thread_id.to_string();
                let admission = crate::turn_auth::ManagedTurnAdmission::child(
                    selection,
                    thread_id,
                    turn_context.sub_id.clone(),
                    lease,
                );
                let preparation = tokio::select! {
                    biased;
                    _ = cancellation_token.cancelled() => Err(CodexErr::TurnAborted),
                    result = admission.prepare_child_observation() => result.map_err(turn_auth_error),
                };
                let prior_thread_owner = match preparation {
                    Ok(prior_thread_owner) => prior_thread_owner,
                    Err(err) => {
                        if let Err(cleanup_err) = admission.cancel_before_start().await {
                            warn!(
                                reason = cleanup_err.reason_code(),
                                "turn auth child observation cancellation failed"
                            );
                        }
                        return Err(err);
                    }
                };
                let cross_account_history = prior_thread_owner
                    .as_ref()
                    .is_some_and(|owner| owner.account_id() != account_id);

                let activation = async {
                    self.prepare_account_rebind_for_selection(
                        Some(&account_id),
                        prior_thread_owner
                            .as_ref()
                            .map(crate::turn_auth::PriorThreadOwner::account_id),
                        input
                            .iter()
                            .any(TurnInput::has_account_scoped_remote_handles),
                    )
                    .await?;
                    if self.account_rebind_required(&account_id).await {
                        self.rebind_account_scoped_runtime().await?;
                    }
                    Ok(())
                }
                .await;
                if let Err(err) = activation {
                    if let Err(cleanup_err) = admission.cancel_before_start().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth child observation cancellation failed"
                        );
                    }
                    return Err(err);
                }
                let observation_activation = tokio::select! {
                    biased;
                    _ = cancellation_token.cancelled() => Err(CodexErr::TurnAborted),
                    result = admission.activate_child_observation() => result.map_err(turn_auth_error),
                };
                if let Err(err) = observation_activation {
                    // A lost activation response can still mean the broker
                    // committed the selected child owner. Arm conservative
                    // sanitization before cancellation reconciles that receipt;
                    // an unnecessary one-shot scrub is safer than replaying
                    // prior-account encrypted artifacts.
                    if cross_account_history {
                        self.services
                            .model_client
                            .mark_cross_account_request_history(&account_id);
                    }
                    if let Err(cleanup_err) = admission.cancel_before_start().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth child observation cancellation failed"
                        );
                    }
                    return Err(err);
                }
                if cross_account_history {
                    self.services
                        .model_client
                        .mark_cross_account_request_history(&account_id);
                }
                if cancellation_token.is_cancelled() {
                    if let Err(cleanup_err) = admission.cancel_before_start().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth child observation cancellation failed"
                        );
                    }
                    return Err(CodexErr::TurnAborted);
                }
                return Ok(Some(admission));
            }

            // Root turns, plus autonomous child turns with no active family
            // lease, perform a full broker preflight under the write epoch.
            let thread_id = self.thread_id.to_string();
            let account_epoch = tokio::select! {
                biased;
                _ = cancellation_token.cancelled() => return Err(CodexErr::TurnAborted),
                account_epoch = auth_manager.acquire_auth_epoch_write() => account_epoch,
            };
            crate::turn_auth::ensure_process_observations_healthy().map_err(turn_auth_error)?;
            let preparation = crate::turn_auth::TurnPreparationGuard::new(
                config,
                thread_id.clone(),
                turn_context.sub_id.clone(),
            );
            let prepared = tokio::select! {
                biased;
                _ = cancellation_token.cancelled() => Err(CodexErr::TurnAborted),
                selection = crate::turn_auth::prepare_turn(
                    preparation.config().clone(),
                    thread_id.as_str(),
                    turn_context.sub_id.as_str(),
                ) => selection.map_err(turn_auth_error),
            };
            let selection = match prepared {
                Ok(selection) => selection,
                Err(err) => {
                    if let Err(cleanup_err) = preparation.cancel().await {
                        warn!(
                            reason = cleanup_err.reason_code(),
                            "turn auth preparation cancellation failed"
                        );
                    }
                    return Err(err);
                }
            };
            let prepared_selection = preparation.into_selection_guard(selection);
            let selected = prepared_selection.selection().clone();
            let prior_recorded_selection = crate::turn_auth::current_recorded_selection().await;
            let prior_auth_home = auth_manager.auth_home();
            let prior_auth_account_id = auth_manager
                .auth_cached()
                .and_then(|auth| auth.get_account_id());
            let mut local_switch_completed = false;

            let activation = async {
                let selection = &selected;
                let recorded_match =
                    crate::turn_auth::recorded_selection_matches(selection).await;
                let cached_auth_matches = auth_manager.auth_home() == selection.auth_home()
                    && auth_manager
                        .auth_cached()
                        .and_then(|auth| auth.get_account_id())
                        .as_deref()
                        == Some(selection.expected_account_id());
                let selection_changed = crate::turn_auth::selection_requires_rebind(
                    recorded_match,
                    cached_auth_matches,
                );

                // Broker observations are the only durable source of ownership
                // for resumed account-scoped history. Validate that owner even
                // when the selected process identity is otherwise a no-op.
                self.prepare_account_rebind_for_selection(
                    Some(selection.expected_account_id()),
                    selection.prior_thread_account_id(),
                    input
                        .iter()
                        .any(TurnInput::has_account_scoped_remote_handles),
                )
                .await?;
                let session_rebind_required = self
                    .account_rebind_required(selection.expected_account_id())
                    .await;

                // Always validate even a no-op selection so external,
                // workspace, unknown-plan, and mismatched auth fail closed.
                let auth_switch = auth_manager
                    .switch_auth_home(
                        &account_epoch,
                        selection.auth_home(),
                        selection.expected_account_id(),
                    )
                    .await
                    .map_err(|_| {
                        CodexErr::InvalidRequest(
                            "Codex could not activate the selected account before this turn; retry the prompt"
                                .to_string(),
                        )
                })?;
                local_switch_completed = true;
                prepared_selection.mark_local_auth_switched(Arc::clone(&auth_manager));

                // Local auth already points at the selected home. Promote the
                // broker reservation immediately so every later failure/cancel
                // retains that same process identity instead of restoring the
                // previous account underneath Codex.
                crate::turn_auth::activate_selection(
                    selection,
                    thread_id.as_str(),
                    turn_context.sub_id.as_str(),
                )
                .await
                .map_err(turn_auth_error)?;
                crate::turn_auth::record_current_selection(selection).await;

                let auth = auth_manager.auth().await.ok_or_else(|| {
                    CodexErr::InvalidRequest(
                        "Codex could not refresh the selected account before this turn; retry the prompt"
                            .to_string(),
                    )
                })?;
                if managed_personal_account_id(&auth).as_deref()
                    != Some(selection.expected_account_id())
                    || auth_manager.refresh_failure_for_auth(&auth).is_some()
                {
                    return Err(CodexErr::InvalidRequest(
                        "Codex could not verify the selected account before this turn; retry the prompt"
                            .to_string(),
                    ));
                }

                let runtime_rebind_required =
                    selection_changed || auth_switch.changed || session_rebind_required;
                if runtime_rebind_required {
                    self.rebind_account_scoped_runtime().await?;
                }
                if selection
                    .prior_thread_account_id()
                    .is_some_and(|prior_account_id| {
                        prior_account_id != selection.expected_account_id()
                    })
                {
                    self.services
                        .model_client
                        .mark_cross_account_request_history(selection.expected_account_id());
                }
                Ok(())
            }
            .await;

            match activation {
                Ok(()) => {}
                Err(err) => {
                    let cancellation = prepared_selection.cancel().await;
                    let disposition = reconcile_cancelled_selection(
                        auth_manager.as_ref(),
                        &account_epoch,
                        &selected,
                        prior_recorded_selection.as_ref(),
                        &prior_auth_home,
                        prior_auth_account_id.as_deref(),
                        local_switch_completed,
                        cancellation,
                    )
                    .await;
                    let Some(disposition) = disposition else {
                        return Err(managed_auth_restart_required_error());
                    };
                    if disposition == crate::turn_auth::CancelSelectionDisposition::RetainSelected
                        && selected
                            .prior_thread_account_id()
                            .is_some_and(|prior_account_id| {
                                prior_account_id != selected.expected_account_id()
                            })
                    {
                        self.services
                            .model_client
                            .mark_cross_account_request_history(selected.expected_account_id());
                    }
                    return Err(err);
                }
            }
            if cancellation_token.is_cancelled() {
                let cancellation = prepared_selection.cancel().await;
                let disposition = reconcile_cancelled_selection(
                    auth_manager.as_ref(),
                    &account_epoch,
                    &selected,
                    prior_recorded_selection.as_ref(),
                    &prior_auth_home,
                    prior_auth_account_id.as_deref(),
                    local_switch_completed,
                    cancellation,
                )
                .await;
                let Some(disposition) = disposition else {
                    return Err(managed_auth_restart_required_error());
                };
                if disposition == crate::turn_auth::CancelSelectionDisposition::RetainSelected
                    && selected
                        .prior_thread_account_id()
                        .is_some_and(|prior_account_id| {
                            prior_account_id != selected.expected_account_id()
                        })
                {
                    self.services
                        .model_client
                        .mark_cross_account_request_history(selected.expected_account_id());
                }
                return Err(CodexErr::TurnAborted);
            }
            let selection = prepared_selection.into_selection();
            let account_epoch = tokio::sync::OwnedRwLockWriteGuard::downgrade(account_epoch);
            let account_epoch = auth_manager.publish_auth_epoch_read(account_epoch);
            Ok(Some(crate::turn_auth::ManagedTurnAdmission::root(
                selection,
                thread_id,
                turn_context.sub_id.clone(),
                account_epoch,
            )))
        })
    }

    /// Returns whether an extension has marked this thread as durably asleep.
    pub(crate) fn has_outstanding_durable_sleep(&self) -> bool {
        self.services
            .thread_extension_data
            .get::<codex_extension_items::sleep::SleepItem>()
            .is_some()
    }

    /// Starts a regular turn when the session is idle and pending work is waiting.
    ///
    /// Pending work includes mailbox mail marked with `trigger_turn`, or any mailbox mail while
    /// an outstanding durable sleep is attached to the thread.
    ///
    /// This helper generates a fresh sub-id for the synthetic turn before delegating to the
    /// explicit-sub-id variant.
    pub(crate) fn maybe_start_turn_for_pending_work(self: &Arc<Self>) -> BoxFuture<'static, ()> {
        let session = Arc::clone(self);
        Box::pin(async move {
            session
                .maybe_start_turn_for_pending_work_with_sub_id(uuid::Uuid::new_v4().to_string())
                .await;
        })
    }

    /// Starts a regular turn with the provided sub-id when pending work should wake an idle
    /// session.
    ///
    /// The turn is created only when the session is idle and mailbox mail either requests a turn
    /// or can wake an outstanding durable sleep.
    pub(crate) async fn maybe_start_turn_for_pending_work_with_sub_id(
        self: &Arc<Self>,
        sub_id: String,
    ) {
        if !self.input_queue.has_pending_mailbox_items().await
            || (!self.input_queue.has_trigger_turn_mailbox_items().await
                && !self.has_outstanding_durable_sleep())
        {
            return;
        }

        let reserved_turn_state = {
            let mut active_turn = self.active_turn.lock().await;
            if active_turn.is_some() {
                return;
            }
            *active_turn = Some(ActiveTurn::default());
            Arc::clone(
                &active_turn
                    .as_ref()
                    .expect("idle turn reservation was installed")
                    .turn_state,
            )
        };

        let turn_context = self.new_default_turn_with_sub_id(sub_id).await;
        if !crate::turn_auth::managed_turn_auth_configured() {
            self.maybe_emit_model_warnings_for_turn(turn_context.as_ref())
                .await;
        }
        if self
            .start_task(
                turn_context,
                Vec::new(),
                RegularTask::new(),
                MailboxParentProvenance::Attribute,
            )
            .await
            .is_err()
        {
            let mut active_turn = self.active_turn.lock().await;
            let can_clear_reservation = if let Some(active_turn) = active_turn.as_ref()
                && active_turn.task.is_none()
                && active_turn.pending_admission.is_none()
                && Arc::ptr_eq(&active_turn.turn_state, &reserved_turn_state)
            {
                active_turn.turn_state.lock().await.pending_input.is_empty()
            } else {
                false
            };
            if can_clear_reservation {
                *active_turn = None;
            }
        }
    }

    pub async fn abort_all_tasks(self: &Arc<Self>, reason: TurnAbortReason) {
        let mut aborted_turn = false;
        let mut active_turn_to_clear = None;
        let mut turn_context = None;
        let mut pending_admission = None;
        let active_turn = {
            let mut active = self.active_turn.lock().await;
            match active.as_mut() {
                Some(active_turn)
                    if active_turn.task.is_none()
                        && (active_turn.pending_admission.is_some()
                            || active_turn.preserve_for_managed_admission_retry) =>
                {
                    // A managed admission can receive queued input before it
                    // commits. Cancel its broker work in place so the same
                    // TurnState remains available to a retry; taking and
                    // dropping this taskless turn would silently lose input.
                    pending_admission = active_turn.pending_admission.clone();
                    if let Some(pending) = pending_admission.as_ref() {
                        pending.cancel();
                    }
                    None
                }
                Some(_) => active.take(),
                None => None,
            }
        };
        if let Some(mut active_turn) = active_turn {
            pending_admission = active_turn.pending_admission.take();
            if let Some(pending) = pending_admission.as_ref() {
                pending.cancel();
            }
            let task = active_turn.task.take();
            aborted_turn = task.is_some();
            turn_context = task.as_ref().map(|task| Arc::clone(&task.turn_context));
            if let Some(task) = task {
                self.handle_task_abort(task, reason.clone()).await;
            }
            if aborted_turn {
                active_turn_to_clear = Some(active_turn);
            }
        }
        if let Some(pending) = pending_admission {
            pending.wait_cleanup_finished().await;
        }

        if let Some(turn_context) = turn_context.as_deref() {
            self.emit_turn_abort_lifecycle(reason.clone(), turn_context.extension_data.as_ref())
                .await;
        }
        if let Some(active_turn) = active_turn_to_clear {
            // Let interrupted tasks observe cancellation before dropping pending approvals, or an
            // in-flight approval wait can surface as a model-visible rejection before TurnAborted.
            self.input_queue.clear_pending(&active_turn).await;
        }
        if reason == TurnAbortReason::Interrupted && aborted_turn {
            self.maybe_start_turn_for_pending_work().await;
        }
    }

    pub(crate) async fn abort_turn_if_active(
        self: &Arc<Self>,
        turn_id: &str,
        reason: TurnAbortReason,
    ) -> bool {
        let (active_turn, pending_admission) = {
            let mut active = self.active_turn.lock().await;
            match active.as_mut() {
                Some(active_turn)
                    if active_turn.task.is_none()
                        && active_turn
                            .pending_admission
                            .as_ref()
                            .is_some_and(|pending| pending.turn_id() == turn_id) =>
                {
                    let pending = active_turn
                        .pending_admission
                        .as_ref()
                        .expect("matching pending admission")
                        .clone();
                    pending.cancel();
                    (None, Some(pending))
                }
                Some(active_turn)
                    if active_turn
                        .task
                        .as_ref()
                        .is_some_and(|task| task.turn_context.sub_id == turn_id) =>
                {
                    (active.take(), None)
                }
                _ => (None, None),
            }
        };
        if let Some(pending) = pending_admission {
            pending.wait_cleanup_finished().await;
            return true;
        }
        let Some(mut active_turn) = active_turn else {
            return false;
        };

        let task = active_turn.task.take();
        let turn_context = task.as_ref().map(|task| Arc::clone(&task.turn_context));
        if let Some(task) = task {
            self.handle_task_abort(task, reason.clone()).await;
        }
        if let Some(turn_context) = turn_context.as_deref() {
            self.emit_turn_abort_lifecycle(reason.clone(), turn_context.extension_data.as_ref())
                .await;
        }
        // Let interrupted tasks observe cancellation before dropping pending approvals, or an
        // in-flight approval wait can surface as a model-visible rejection before TurnAborted.
        self.input_queue.clear_pending(&active_turn).await;

        if reason == TurnAbortReason::Interrupted {
            self.maybe_start_turn_for_pending_work().await;
        }

        true
    }

    pub(crate) async fn cancel_pending_turn_admission_and_wait(self: &Arc<Self>) -> bool {
        let Some(pending) = self.pending_admission_registry.cancel_current() else {
            return false;
        };
        let turn_id = pending.turn_id().to_string();
        pending.wait_cleanup_finished().await;
        // If the durable TurnStarted boundary won the race, cleanup disarmed
        // the pending identity but left the installed RunningTask active. Abort
        // it now; otherwise pre-start cleanup already removed the blocked task
        // without emitting a turn lifecycle.
        self.abort_turn_if_active(&turn_id, TurnAbortReason::Interrupted)
            .await;
        true
    }

    pub async fn on_task_finished(
        self: &Arc<Self>,
        turn_context: Arc<TurnContext>,
        task_result: SessionTaskResult,
    ) {
        let (last_agent_message, abort_reason) = match task_result {
            Ok(last_agent_message) => (last_agent_message, None),
            Err(err) if matches!(err.details(), CodexErrorDetails::TurnAborted) => {
                (None, Some(TurnAbortReason::Interrupted))
            }
            Err(err) => {
                warn!(%err, "session task returned an unexpected error");
                self.emit_turn_error_lifecycle(
                    turn_context.as_ref(),
                    err.to_codex_protocol_error(),
                )
                .await;
                self.track_turn_codex_error(turn_context.as_ref(), &err);
                self.send_event(
                    turn_context.as_ref(),
                    EventMsg::Error(err.to_error_event(/*message_prefix*/ None)),
                )
                .await;
                (None, None)
            }
        };
        turn_context
            .turn_metadata_state
            .cancel_git_enrichment_task();

        let turn_state_auth_and_rate_limits_cursor = {
            let mut active = self.active_turn.lock().await;
            active.as_mut().and_then(|active_turn| {
                let mut task = active_turn.task.take()?;
                task.handle.detach();
                Some((
                    Arc::clone(&active_turn.turn_state),
                    task.managed_auth.take(),
                    task.rate_limits_observation_cursor,
                ))
            })
        };
        let Some((turn_state, managed_auth, rate_limits_observation_cursor)) =
            turn_state_auth_and_rate_limits_cursor
        else {
            return;
        };
        let pending_input = self
            .input_queue
            .take_pending_input_for_turn_state(turn_state.as_ref())
            .await;
        let (turn_had_memory_citation, turn_tool_calls, token_usage_at_turn_start) = {
            let ts = turn_state.lock().await;
            (
                ts.has_memory_citation,
                ts.tool_calls,
                ts.token_usage_at_turn_start.clone(),
            )
        };
        if !pending_input.is_empty() {
            for pending_input_item in pending_input {
                let hook_outcome =
                    inspect_pending_input(self, &turn_context, &pending_input_item).await;
                if hook_outcome.should_stop {
                    record_additional_contexts(
                        self,
                        &turn_context,
                        hook_outcome.additional_contexts,
                    )
                    .await;
                } else {
                    record_pending_input(
                        self,
                        &turn_context,
                        pending_input_item,
                        hook_outcome.additional_contexts,
                    )
                    .await;
                }
            }
        }
        // Emit token usage metrics.
        {
            // TODO(jif): drop this
            let tmp_mem = (
                "tmp_mem_enabled",
                if self.enabled(Feature::MemoryTool) {
                    "true"
                } else {
                    "false"
                },
            );
            let network_proxy = self.services.network_proxy.load_full();
            let network_proxy_active = match network_proxy.as_ref() {
                Some(started_network_proxy) => {
                    match started_network_proxy.proxy().current_cfg().await {
                        Ok(config) => config.enabled,
                        Err(err) => {
                            warn!(
                                "failed to read managed network proxy state for turn metrics: {err:#}"
                            );
                            false
                        }
                    }
                }
                None => false,
            };
            emit_turn_network_proxy_metric(
                &self.services.session_telemetry,
                network_proxy_active,
                tmp_mem,
            );
            self.services.session_telemetry.histogram(
                TURN_TOOL_CALL_METRIC,
                i64::try_from(turn_tool_calls).unwrap_or(i64::MAX),
                &[tmp_mem],
            );
            let total_token_usage = self.total_token_usage().await.unwrap_or_default();
            let turn_token_usage = TokenUsage {
                input_tokens: (total_token_usage.input_tokens
                    - token_usage_at_turn_start.input_tokens)
                    .max(0),
                cached_input_tokens: (total_token_usage.cached_input_tokens
                    - token_usage_at_turn_start.cached_input_tokens)
                    .max(0),
                cache_write_input_tokens: (total_token_usage.cache_write_input_tokens
                    - token_usage_at_turn_start.cache_write_input_tokens)
                    .max(0),
                output_tokens: (total_token_usage.output_tokens
                    - token_usage_at_turn_start.output_tokens)
                    .max(0),
                reasoning_output_tokens: (total_token_usage.reasoning_output_tokens
                    - token_usage_at_turn_start.reasoning_output_tokens)
                    .max(0),
                total_tokens: (total_token_usage.total_tokens
                    - token_usage_at_turn_start.total_tokens)
                    .max(0),
                codex_rollout_budget_units: None,
            };
            let current_span = Span::current();
            current_span.record(
                "codex.turn.token_usage.input_tokens",
                turn_token_usage.input_tokens,
            );
            current_span.record(
                "codex.turn.token_usage.cached_input_tokens",
                turn_token_usage.cached_input(),
            );
            current_span.record(
                "codex.turn.token_usage.cache_write_input_tokens",
                turn_token_usage.cache_write_input_tokens,
            );
            current_span.record(
                "codex.turn.token_usage.non_cached_input_tokens",
                turn_token_usage.non_cached_input(),
            );
            current_span.record(
                "codex.turn.token_usage.output_tokens",
                turn_token_usage.output_tokens,
            );
            current_span.record(
                "codex.turn.token_usage.reasoning_output_tokens",
                turn_token_usage.reasoning_output_tokens,
            );
            current_span.record(
                "codex.turn.token_usage.total_tokens",
                turn_token_usage.total_tokens,
            );
            self.services
                .analytics_events_client
                .track_turn_token_usage(TurnTokenUsageFact {
                    turn_id: turn_context.sub_id.clone(),
                    thread_id: self.thread_id.to_string(),
                    token_usage: turn_token_usage.clone(),
                });
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.total_tokens,
                &[("token_type", "total"), tmp_mem],
            );
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.input_tokens,
                &[("token_type", "input"), tmp_mem],
            );
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.cached_input(),
                &[("token_type", "cached_input"), tmp_mem],
            );
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.cache_write_input_tokens,
                &[("token_type", "cache_write_input"), tmp_mem],
            );
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.output_tokens,
                &[("token_type", "output"), tmp_mem],
            );
            self.services.session_telemetry.histogram(
                TURN_TOKEN_USAGE_METRIC,
                turn_token_usage.reasoning_output_tokens,
                &[("token_type", "reasoning_output"), tmp_mem],
            );
        }
        emit_turn_memory_metric(
            &self.services.session_telemetry,
            turn_context.config.features.enabled(Feature::MemoryTool),
            turn_context.config.memories.use_memories,
            turn_had_memory_citation,
        );
        let started_at = turn_context.turn_timing_state.started_at_unix_secs().await;
        let (completed_at, duration_ms, profile) = turn_context
            .turn_timing_state
            .complete_profile_and_duration_ms()
            .await;
        self.services
            .analytics_events_client
            .track_turn_profile(TurnProfileFact {
                turn_id: turn_context.sub_id.clone(),
                profile,
            });
        let event = if let Some(reason) = abort_reason {
            self.emit_turn_abort_lifecycle(reason.clone(), turn_context.extension_data.as_ref())
                .await;
            EventMsg::TurnAborted(TurnAbortedEvent {
                turn_id: Some(turn_context.sub_id.clone()),
                reason,
                started_at,
                completed_at,
                duration_ms,
            })
        } else {
            let time_to_first_token_ms = turn_context
                .turn_timing_state
                .time_to_first_token_ms()
                .await;
            let error = turn_context.terminal_error.lock().await.clone();
            self.emit_turn_stop_lifecycle(turn_context.extension_data.as_ref())
                .await;
            EventMsg::TurnComplete(TurnCompleteEvent {
                turn_id: turn_context.sub_id.clone(),
                last_agent_message,
                error,
                started_at,
                completed_at,
                duration_ms,
                time_to_first_token_ms,
            })
        };
        self.send_event(turn_context.as_ref(), event).await;
        self.services
            .guardian_rejection_circuit_breaker
            .lock()
            .await
            .clear_turn(&turn_context.sub_id);

        let cleared_active_turn = {
            let mut active = self.active_turn.lock().await;
            if let Some(active_turn) = active.as_ref()
                && active_turn.task.is_none()
                && Arc::ptr_eq(&active_turn.turn_state, &turn_state)
            {
                *active = None;
                true
            } else {
                false
            }
        };
        if cleared_active_turn {
            self.emit_thread_idle_lifecycle_if_idle().await;
        }
        // Regular items were flushed before this terminal event was appended; buffering
        // thread writers may not flush it without another explicit barrier.
        if let Err(err) = self.flush_rollout().await {
            warn!("failed to flush rollout after emitting terminal turn event: {err}");
        }
        if let Some(managed_auth) = managed_auth.as_ref() {
            let rate_limits = self
                .latest_rate_limits_observation_after(rate_limits_observation_cursor)
                .await;
            managed_auth.complete(rate_limits.as_ref()).await;
        }
        drop(managed_auth);
        if cleared_active_turn {
            self.maybe_start_turn_for_pending_work().await;
        }
    }

    pub(crate) async fn close_unified_exec_processes(&self) {
        self.services
            .unified_exec_manager
            .terminate_all_processes()
            .await;
    }

    pub(crate) async fn list_background_terminals(&self) -> Vec<BackgroundTerminalInfo> {
        self.services.unified_exec_manager.list_processes().await
    }

    pub(crate) async fn terminate_background_terminal(&self, process_id: i32) -> bool {
        self.services
            .unified_exec_manager
            .terminate_process(process_id)
            .await
    }

    async fn handle_task_abort(self: &Arc<Self>, mut task: RunningTask, reason: TurnAbortReason) {
        let managed_auth = task.managed_auth.take();
        let sub_id = task.turn_context.sub_id.clone();
        trace!(task_kind = ?task.kind, sub_id, "aborting running task");
        task.cancellation_token.cancel();
        task.turn_context
            .turn_metadata_state
            .cancel_git_enrichment_task();
        let session_task = task.task;

        select! {
            _ = task.done.notified() => {
            },
            _ = tokio::time::sleep(Duration::from_millis(GRACEFULL_INTERRUPTION_TIMEOUT_MS)) => {
                warn!("task {sub_id} didn't complete gracefully after {}ms", GRACEFULL_INTERRUPTION_TIMEOUT_MS);
            }
        }

        task.handle.abort();

        session_task
            .abort(Arc::clone(self), Arc::clone(&task.turn_context))
            .await;

        if reason == TurnAbortReason::Interrupted
            && let Some(marker) = interrupted_turn_history_marker(
                InterruptedTurnHistoryMarker::from_config_and_version(
                    task.turn_context.config.as_ref(),
                    task.turn_context.multi_agent_version,
                ),
            )
        {
            self.record_conversation_items(
                task.turn_context.as_ref(),
                std::slice::from_ref(&marker),
            )
            .await;
            // Ensure the marker is durably visible before emitting TurnAborted: some clients
            // synchronously re-read the rollout on receipt of the abort event.
            if let Err(err) = self.flush_rollout().await {
                warn!("failed to flush interrupted-turn marker before emitting TurnAborted: {err}");
            }
        }

        let started_at = task
            .turn_context
            .turn_timing_state
            .started_at_unix_secs()
            .await;
        let (completed_at, duration_ms, profile) = task
            .turn_context
            .turn_timing_state
            .complete_profile_and_duration_ms()
            .await;
        self.services
            .analytics_events_client
            .track_turn_profile(TurnProfileFact {
                turn_id: task.turn_context.sub_id.clone(),
                profile,
            });
        let event = EventMsg::TurnAborted(TurnAbortedEvent {
            turn_id: Some(task.turn_context.sub_id.clone()),
            reason,
            started_at,
            completed_at,
            duration_ms,
        });
        self.send_event(task.turn_context.as_ref(), event).await;
        self.services
            .guardian_rejection_circuit_breaker
            .lock()
            .await
            .clear_turn(&task.turn_context.sub_id);
        // Regular items were flushed before this terminal event was appended; buffering
        // thread writers may not flush it without another explicit barrier.
        if let Err(err) = self.flush_rollout().await {
            warn!("failed to flush rollout after emitting terminal turn event: {err}");
        }
        if let Some(managed_auth) = managed_auth.as_ref() {
            let rate_limits = self
                .latest_rate_limits_observation_after(task.rate_limits_observation_cursor)
                .await;
            managed_auth.complete(rate_limits.as_ref()).await;
        }
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
