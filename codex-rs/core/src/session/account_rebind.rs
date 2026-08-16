use super::Session;
use super::TurnContext;
use super::build_hooks_for_config;
use codex_login::CodexAuth;
use codex_models_manager::manager::RefreshStrategy;
use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

const ACTIVE_TURN_REFUSAL: &str =
    "account failover refused because this thread still has an active turn, tool call, or approval";
const REMOTE_HANDLE_REFUSAL: &str = "account failover refused because this turn or thread contains an account-scoped uploaded file, encrypted artifact, or hosted input";
const REMOTE_CONTEXT_REFUSAL: &str =
    "account failover refused because this thread has used an account-scoped hosted connector";
const ENCRYPTED_CONTEXT_REFUSAL: &str = "account failover refused because this thread contains encrypted Responses content from another account";

impl Session {
    /// Returns whether this session still retains state from a different
    /// account. Process-shared auth/plugin state cannot answer this for another
    /// idle session, so turn admission checks the session-local binding too.
    pub(crate) async fn account_rebind_required(&self, expected_account_id: &str) -> bool {
        let effective_plugins_generation =
            self.services.plugins_manager.effective_plugins_generation();
        let identity_changed = self
            .state
            .lock()
            .await
            .account_identity_changed(expected_account_id);
        identity_changed
            || self
                .mcp_refresh
                .account_runtime_identity_changed(expected_account_id)
            || self.mcp_refresh.is_account_runtime_pending()
            || self
                .mcp_refresh
                .effective_plugins_generation_changed(effective_plugins_generation)
    }

    /// Records that account-derived plugin, hook, skill, or MCP state changed
    /// outside turn admission. Managed-mode background callbacks may only set
    /// this invalidation; the next foreground turn consumes it while holding
    /// the auth epoch.
    pub(crate) fn mark_account_runtime_dirty(&self) {
        self.mcp_refresh.invalidate_account_runtime();
    }

    #[cfg(test)]
    pub(crate) fn account_runtime_generation_for_tests(&self) -> u64 {
        self.mcp_refresh.account_runtime_generation()
    }

    /// Rebuilds account-derived turn snapshots against one completed effective
    /// plugin generation. The odd/even generation is a seqlock: a mutation
    /// that begins or ends anywhere across the rebuild forces a retry.
    pub(crate) async fn refresh_account_scoped_turn_context_with_plugin_generation(
        &self,
        turn_context: Arc<TurnContext>,
    ) -> (Arc<TurnContext>, u64) {
        loop {
            let before = self.services.plugins_manager.effective_plugins_generation();
            if !codex_core_plugins::PluginsManager::effective_plugins_generation_is_stable(before) {
                tokio::task::yield_now().await;
                continue;
            }

            let refreshed = self
                .refresh_account_scoped_turn_context(Arc::clone(&turn_context))
                .await;
            let after = self.services.plugins_manager.effective_plugins_generation();
            if before == after
                && codex_core_plugins::PluginsManager::effective_plugins_generation_is_stable(after)
            {
                return (refreshed, after);
            }
        }
    }

    pub(crate) async fn mark_account_scoped_remote_context(&self) {
        self.state.lock().await.mark_account_scoped_remote_context();
    }

    /// Seeds the exact parent account for a live managed fork before the child
    /// is registered or accepts input. Cold resume/default paths must not call
    /// this because launch auth is not durable provenance.
    pub(crate) async fn seed_live_managed_fork_remote_context_owner(
        &self,
        account_id: String,
    ) -> CodexResult<()> {
        if account_id.trim().is_empty()
            || !self
                .state
                .lock()
                .await
                .seed_live_managed_fork_remote_context_owner(account_id)
        {
            return Err(CodexErr::InvalidRequest(
                "managed fork account provenance conflicts with the child session".to_string(),
            ));
        }
        Ok(())
    }

    /// Validates that an admitted parent may be used as the provenance source
    /// for a typed live fork. Neutral/unowned parents are seedable; an existing
    /// different owner is never overwritten.
    pub(crate) async fn validate_live_managed_fork_owner(
        &self,
        account_id: &str,
    ) -> CodexResult<()> {
        let state = self.state.lock().await;
        if account_id.trim().is_empty()
            || state
                .account_scoped_remote_context_owner()
                .is_some_and(|owner| owner != account_id)
            || state
                .bound_account_id()
                .is_some_and(|bound_account_id| bound_account_id != account_id)
        {
            return Err(CodexErr::InvalidRequest(
                "managed fork account provenance conflicts with the parent session".to_string(),
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    #[cfg(test)]
    pub(crate) async fn resumed_encrypted_reasoning_requires_sanitization(&self) -> bool {
        self.state
            .lock()
            .await
            .resumed_encrypted_reasoning_requires_sanitization()
    }

    pub(crate) async fn take_resumed_encrypted_reasoning_sanitization(&self) -> bool {
        self.state
            .lock()
            .await
            .take_resumed_encrypted_reasoning_sanitization()
    }

    /// Holds account-runtime invalidation behind the final admission check so
    /// a background callback cannot dirty this session between validation and
    /// installation of its RunningTask. Drop the guard immediately after the
    /// task is committed; callbacks arriving later apply to the next turn.
    pub(crate) fn acquire_account_runtime_commit_guard(
        &self,
        expected_account_id: &str,
    ) -> Option<super::mcp_refresh::AccountRuntimeCommitGuard<'_>> {
        self.mcp_refresh.acquire_account_runtime_commit(
            expected_account_id,
            self.services.plugins_manager.effective_plugins_generation(),
        )
    }

    /// Checks state that must remain owned by the current account.
    ///
    /// The turn admission gate calls this while holding the process-wide auth
    /// epoch write lease and before changing the AuthManager credential home.
    async fn ensure_account_rebind_safe(
        &self,
        expected_account_id: Option<&str>,
        durable_prior_account_id: Option<&str>,
        current_input_account_scoped: bool,
    ) -> CodexResult<()> {
        let reserved_turn_state = {
            let active_turn = self.active_turn.lock().await;
            match active_turn.as_ref() {
                Some(active_turn) if active_turn.task.is_some() => {
                    return Err(CodexErr::InvalidRequest(ACTIVE_TURN_REFUSAL.to_string()));
                }
                Some(active_turn) => Some(Arc::clone(&active_turn.turn_state)),
                None => None,
            }
        };
        if let Some(turn_state) = reserved_turn_state
            && turn_state.lock().await.has_account_rebind_blockers()
        {
            return Err(CodexErr::InvalidRequest(ACTIVE_TURN_REFUSAL.to_string()));
        }

        let mut state = self.state.lock().await;
        let history_is_account_scoped = state.has_account_scoped_remote_context();
        if history_is_account_scoped || current_input_account_scoped {
            let message =
                if current_input_account_scoped || state.has_account_scoped_remote_handles() {
                    REMOTE_HANDLE_REFUSAL
                } else if state.has_account_scoped_encrypted_artifacts() {
                    ENCRYPTED_CONTEXT_REFUSAL
                } else {
                    REMOTE_CONTEXT_REFUSAL
                };
            let stored_owner = state
                .account_scoped_remote_context_owner()
                .map(str::to_owned);
            if stored_owner.as_deref().is_some()
                && durable_prior_account_id.is_some()
                && stored_owner.as_deref() != durable_prior_account_id
            {
                return Err(CodexErr::InvalidRequest(message.to_string()));
            }
            let known_owner = stored_owner
                .as_deref()
                .or(durable_prior_account_id)
                .or_else(|| {
                    (!history_is_account_scoped)
                        .then_some(state.bound_account_id())
                        .flatten()
                })
                .map(str::to_owned);
            if expected_account_id.is_none() || known_owner.as_deref() != expected_account_id {
                return Err(CodexErr::InvalidRequest(message.to_string()));
            }
            if history_is_account_scoped && stored_owner.is_none() {
                state.bind_account_scoped_remote_context_owner(
                    known_owner.expect("matching expected account requires a known owner"),
                );
            }
        }

        Ok(())
    }

    /// Quiesces account-authenticated speculative work before AuthManager is
    /// pointed at another credential home.
    #[cfg(test)]
    pub(crate) async fn prepare_account_rebind(&self) -> CodexResult<()> {
        self.prepare_account_rebind_for_account(/*expected_account_id*/ None)
            .await
    }

    /// Quiesces speculative work and refuses nonportable remote context before
    /// the AuthManager is changed to `expected_account_id`.
    pub(crate) async fn prepare_account_rebind_for_account(
        &self,
        expected_account_id: Option<&str>,
    ) -> CodexResult<()> {
        self.prepare_account_rebind_for_selection(
            expected_account_id,
            /*durable_prior_account_id*/ None,
            /*current_input_account_scoped*/ false,
        )
        .await
    }

    /// Validates account-owned transcript/input state against the broker's
    /// durable thread owner before any credential-home mutation.
    pub(crate) async fn prepare_account_rebind_for_selection(
        &self,
        expected_account_id: Option<&str>,
        durable_prior_account_id: Option<&str>,
        current_input_account_scoped: bool,
    ) -> CodexResult<()> {
        self.ensure_account_rebind_safe(
            expected_account_id,
            durable_prior_account_id,
            current_input_account_scoped,
        )
        .await?;
        if self.conversation.running_state().await.is_some() {
            return Err(CodexErr::InvalidRequest(
                "account failover refused while a realtime conversation is active".to_string(),
            ));
        }
        if let Some(startup_prewarm) = self.take_session_startup_prewarm().await {
            startup_prewarm.abort().await;
        }
        Ok(())
    }

    /// Rebinds every session cache whose contents or authorization belong to
    /// the selected ChatGPT account. This must run after AuthManager changes
    /// credential homes and before the next turn is published as started.
    pub(crate) async fn rebind_account_scoped_runtime(self: &Arc<Self>) -> CodexResult<()> {
        let auth = Box::pin(self.services.auth_manager.auth()).await;
        let account_id = auth
            .as_ref()
            .and_then(CodexAuth::get_account_id)
            .ok_or_else(|| {
                CodexErr::InvalidRequest(
                    "account failover requires ChatGPT authentication with an account id"
                        .to_string(),
                )
            })?;

        self.prepare_account_rebind_for_account(Some(&account_id))
            .await?;

        // Managed App Server startup deliberately initializes PluginsManager
        // without launch-account auth. Publish the selected auth mode under
        // the admission epoch before rebuilding hooks or plugin projections.
        self.services
            .plugins_manager
            .set_auth_mode(auth.as_ref().map(CodexAuth::api_auth_mode));

        let account_runtime_generation = self.mcp_refresh.account_runtime_generation();
        let account_runtime_dirty = self.mcp_refresh.is_account_runtime_pending()
            || self.mcp_refresh.effective_plugins_generation_changed(
                self.services.plugins_manager.effective_plugins_generation(),
            );
        let (session_identity_changed, http_client_factory) = {
            let state = self.state.lock().await;
            (
                state.account_identity_changed(&account_id),
                state
                    .session_configuration
                    .original_config_do_not_use
                    .http_client_factory(),
            )
        };

        let plugins_changed = self
            .services
            .plugins_manager
            .rebind_auth_identity(Some(account_id.clone()))
            .await;
        let effective_plugins_guard = self
            .services
            .plugins_manager
            .acquire_effective_plugins_epoch_read()
            .await;
        let effective_plugins_generation = effective_plugins_guard.generation();
        run_account_rebind_sequence(
            session_identity_changed,
            account_runtime_dirty,
            Box::pin(async move { plugins_changed }),
            Box::pin(async {
                self.services
                    .models_manager
                    .rebind_auth_identity(Some(account_id.clone()))
                    .await
            }),
            Box::pin(async {
                {
                    let mut state = self.state.lock().await;
                    state.clear_account_rate_limits();
                }
                self.services
                    .tool_approvals
                    .lock()
                    .await
                    .clear_account_scoped();
            }),
            Box::pin(async {
                let _ = self
                    .services
                    .models_manager
                    .raw_model_catalog(RefreshStrategy::OnlineIfUncached, http_client_factory)
                    .await;
            }),
            Box::pin(self.rebuild_plugin_hooks_for_account()),
            Box::pin(async {
                self.mark_mcp_runtime_dirty();
                self.refresh_mcp_if_dirty().await;
            }),
        )
        .await;

        let current_auth = Box::pin(self.services.auth_manager.auth()).await;
        if current_auth
            .as_ref()
            .and_then(CodexAuth::get_account_id)
            .as_deref()
            != Some(account_id.as_str())
            || !self
                .services
                .mcp_runtime
                .current_auth_matches(current_auth.as_ref())
        {
            return Err(CodexErr::InvalidRequest(
                "account failover could not publish account-scoped tool state; retry or restart Codex"
                    .to_string(),
            ));
        }

        if session_identity_changed {
            self.state
                .lock()
                .await
                .bind_account_identity(account_id.clone());
        }
        self.mcp_refresh.publish_account_runtime_through(
            account_id,
            account_runtime_generation,
            effective_plugins_generation,
        );
        drop(effective_plugins_guard);

        Ok(())
    }

    async fn rebuild_plugin_hooks_for_account(&self) {
        self.services.skills_service.clear_cache();
        let config = {
            let state = self.state.lock().await;
            Arc::clone(&state.session_configuration.original_config_do_not_use)
        };
        let environments = self.services.turn_environments.snapshot().await;
        let hooks = build_hooks_for_config(
            config.as_ref(),
            self.services.plugins_manager.as_ref(),
            environments.single_local_environment(),
        )
        .await;

        let state = self.state.lock().await;
        if Arc::ptr_eq(
            &state.session_configuration.original_config_do_not_use,
            &config,
        ) {
            self.services.hooks.store(Arc::new(hooks));
        }
    }
}

type AccountRebindCheck<'a> = Pin<Box<dyn Future<Output = bool> + Send + 'a>>;
type AccountRebindStep<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

/// Completes all managed account work in the admitted foreground. This
/// deliberately returns no plugin-change signal: managed rebind must not start
/// account-scoped background warmups that could retain the auth epoch into the
/// next turn. Unmanaged process startup retains its separate warmup path.
async fn run_account_rebind_sequence(
    session_identity_changed: bool,
    account_runtime_dirty: bool,
    rebind_plugins: AccountRebindCheck<'_>,
    rebind_models: AccountRebindCheck<'_>,
    clear_session_state: AccountRebindStep<'_>,
    refresh_models: AccountRebindStep<'_>,
    rebuild_hooks: AccountRebindStep<'_>,
    refresh_mcp: AccountRebindStep<'_>,
) {
    let plugins_changed = rebind_plugins.await;
    let models_changed = rebind_models.await;
    if session_identity_changed {
        clear_session_state.await;
    }
    if models_changed {
        refresh_models.await;
    }
    if session_identity_changed || account_runtime_dirty || plugins_changed {
        rebuild_hooks.await;
    }
    refresh_mcp.await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::tests::make_session_and_context;
    use crate::session_startup_prewarm::SessionStartupPrewarmHandle;
    use crate::state::ActiveTurn;
    use codex_login::AuthManager;
    use codex_protocol::models::ResponseItem;
    use codex_protocol::protocol::CreditsSnapshot;
    use codex_protocol::protocol::RateLimitSnapshot;
    use codex_protocol::protocol::RateLimitWindow;
    use codex_protocol::protocol::ReviewDecision;
    use codex_utils_output_truncation::TruncationPolicy;
    use serde::Serialize;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use std::time::Instant;

    #[derive(Serialize)]
    struct ApprovalKey<'a> {
        server: &'a str,
        connector: &'a str,
        tool: &'a str,
    }

    fn old_account_rate_limits() -> RateLimitSnapshot {
        RateLimitSnapshot {
            limit_id: Some("codex".to_string()),
            limit_name: Some("Codex".to_string()),
            primary: Some(RateLimitWindow {
                used_percent: 90.0,
                window_minutes: Some(300),
                resets_at: Some(100),
            }),
            secondary: None,
            credits: Some(CreditsSnapshot {
                has_credits: true,
                unlimited: false,
                balance: Some("2.00".to_string()),
            }),
            individual_limit: None,
            spend_control_reached: None,
            plan_type: Some(codex_protocol::account::PlanType::Plus),
            rate_limit_reached_type: None,
        }
    }

    async fn session_with_chatgpt_auth() -> Arc<Session> {
        let (mut session, _) = make_session_and_context().await;
        session.services.auth_manager =
            AuthManager::from_auth_for_testing(CodexAuth::create_dummy_chatgpt_auth_for_testing());
        Arc::new(session)
    }

    async fn two_sessions_with_shared_account_b() -> (Arc<Session>, Arc<Session>, String) {
        let (mut first, _) = make_session_and_context().await;
        let (mut second, _) = make_session_and_context().await;
        let shared_auth =
            AuthManager::from_auth_for_testing(CodexAuth::create_dummy_chatgpt_auth_for_testing());
        first.services.auth_manager = Arc::clone(&shared_auth);
        second.services.auth_manager = Arc::clone(&shared_auth);
        second.services.plugins_manager = Arc::clone(&first.services.plugins_manager);
        second.services.models_manager = Arc::clone(&first.services.models_manager);

        let account_b = shared_auth
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        first
            .services
            .plugins_manager
            .rebind_auth_identity(Some(account_b.clone()))
            .await;
        first
            .services
            .models_manager
            .rebind_auth_identity(Some(account_b.clone()))
            .await;
        first
            .state
            .lock()
            .await
            .bind_account_identity("account-a".to_string());
        second
            .state
            .lock()
            .await
            .bind_account_identity(account_b.clone());

        (Arc::new(first), Arc::new(second), account_b)
    }

    #[tokio::test]
    async fn account_a_to_b_rebind_clears_only_account_scoped_approvals() {
        let session = session_with_chatgpt_auth().await;
        let account_b = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        {
            let mut state = session.state.lock().await;
            state.bind_account_identity("account-a".to_string());
            state.set_rate_limits(old_account_rate_limits());
        }
        let account_scoped_key = ApprovalKey {
            server: "apps",
            connector: "calendar",
            tool: "create_event",
        };
        let local_key = ApprovalKey {
            server: "local-files",
            connector: "none",
            tool: "read",
        };
        {
            let mut approvals = session.services.tool_approvals.lock().await;
            approvals.put_account_scoped(&account_scoped_key, ReviewDecision::ApprovedForSession);
            approvals.put(&local_key, ReviewDecision::ApprovedForSession);
        }

        session
            .rebind_account_scoped_runtime()
            .await
            .expect("idle account rebind should succeed");

        assert!(session.state.lock().await.latest_rate_limits.is_none());
        assert_eq!(
            session
                .services
                .tool_approvals
                .lock()
                .await
                .get(&account_scoped_key),
            None
        );
        assert_eq!(
            session.services.tool_approvals.lock().await.get(&local_key),
            Some(ReviewDecision::ApprovedForSession)
        );
        assert!(!session.account_rebind_required(&account_b).await);
        let auth = session.services.auth_manager.auth().await;
        assert!(
            session
                .services
                .mcp_runtime
                .current_auth_matches(auth.as_ref())
        );
    }

    #[tokio::test]
    async fn idle_session_rebinds_when_another_session_already_published_the_global_account() {
        let (first, _second, account_b) = two_sessions_with_shared_account_b().await;

        assert!(first.account_rebind_required(&account_b).await);
        first
            .rebind_account_scoped_runtime()
            .await
            .expect("the stale idle session should publish account B");

        assert!(!first.account_rebind_required(&account_b).await);
        let auth = first.services.auth_manager.auth().await;
        assert!(
            first
                .services
                .mcp_runtime
                .current_auth_matches(auth.as_ref())
        );
    }

    #[tokio::test]
    async fn stale_idle_session_refuses_account_b_when_its_history_contains_account_a_file() {
        let (first, _second, account_b) = two_sessions_with_shared_account_b().await;
        let account_a_file = ResponseItem::FunctionCall {
            id: None,
            name: "read_file".to_string(),
            namespace: Some("apps".to_string()),
            arguments: r#"{"file":"sediment://file_account_a"}"#.to_string(),
            encrypted_function_args: None,
            call_id: "call-a".to_string(),
            internal_chat_message_metadata_passthrough: None,
        };
        first
            .state
            .lock()
            .await
            .record_items([&account_a_file], TruncationPolicy::Bytes(1024));

        assert!(first.account_rebind_required(&account_b).await);
        let error = first
            .rebind_account_scoped_runtime()
            .await
            .expect_err("account A file must block stale-session rebinding to B");

        assert!(error.to_string().contains("uploaded file"));
        assert!(first.account_rebind_required(&account_b).await);
    }

    #[tokio::test]
    async fn stale_idle_session_refuses_encrypted_account_a_artifact_under_account_b() {
        let (first, _second, account_b) = two_sessions_with_shared_account_b().await;
        let encrypted_compaction = ResponseItem::Compaction {
            id: None,
            encrypted_content: "account-a-encrypted-compaction".to_string(),
            internal_chat_message_metadata_passthrough: None,
        };
        first
            .state
            .lock()
            .await
            .record_items([&encrypted_compaction], TruncationPolicy::Bytes(1024));

        let error = first
            .rebind_account_scoped_runtime()
            .await
            .expect_err("encrypted account A content must block stale-session rebinding to B");

        assert!(error.to_string().contains("encrypted Responses content"));
        assert!(first.account_rebind_required(&account_b).await);
    }

    #[tokio::test]
    async fn active_turn_refusal_does_not_clear_account_state() {
        let session = session_with_chatgpt_auth().await;
        session
            .state
            .lock()
            .await
            .set_rate_limits(old_account_rate_limits());
        let approval_key = ApprovalKey {
            server: "apps",
            connector: "calendar",
            tool: "create_event",
        };
        session
            .services
            .tool_approvals
            .lock()
            .await
            .put_account_scoped(&approval_key, ReviewDecision::ApprovedForSession);
        let active_turn = ActiveTurn::default();
        active_turn.turn_state.lock().await.tool_calls = 1;
        *session.active_turn.lock().await = Some(active_turn);

        let error = session
            .rebind_account_scoped_runtime()
            .await
            .expect_err("active turn must refuse account rebind");

        assert!(error.to_string().contains("active turn"));
        assert!(session.state.lock().await.latest_rate_limits.is_some());
        assert_eq!(
            session
                .services
                .tool_approvals
                .lock()
                .await
                .get(&approval_key),
            Some(ReviewDecision::ApprovedForSession)
        );
    }

    #[tokio::test]
    async fn taskless_reserved_turn_without_tool_work_can_prepare_rebind() {
        let session = session_with_chatgpt_auth().await;
        *session.active_turn.lock().await = Some(ActiveTurn::default());

        session
            .prepare_account_rebind()
            .await
            .expect("taskless turn reservation should not block account rebind");
    }

    #[tokio::test]
    async fn uploaded_file_refusal_does_not_clear_account_state() {
        let session = session_with_chatgpt_auth().await;
        let remote_file = ResponseItem::FunctionCall {
            id: None,
            name: "read_file".to_string(),
            namespace: Some("apps".to_string()),
            arguments: r#"{"file":"sediment://file_account_a"}"#.to_string(),
            encrypted_function_args: None,
            call_id: "call-1".to_string(),
            internal_chat_message_metadata_passthrough: None,
        };
        {
            let mut state = session.state.lock().await;
            state.set_rate_limits(old_account_rate_limits());
            state.record_items([&remote_file], TruncationPolicy::Bytes(1024));
        }
        let approval_key = ApprovalKey {
            server: "apps",
            connector: "drive",
            tool: "read_file",
        };
        session
            .services
            .tool_approvals
            .lock()
            .await
            .put_account_scoped(&approval_key, ReviewDecision::ApprovedForSession);

        let error = session
            .rebind_account_scoped_runtime()
            .await
            .expect_err("account-owned uploaded file must refuse account rebind");

        assert!(error.to_string().contains("uploaded file"));
        assert!(session.state.lock().await.latest_rate_limits.is_some());
        assert_eq!(
            session
                .services
                .tool_approvals
                .lock()
                .await
                .get(&approval_key),
            Some(ReviewDecision::ApprovedForSession)
        );
    }

    #[tokio::test]
    async fn resumed_hosted_context_uses_durable_owner_not_launch_auth() {
        let session = session_with_chatgpt_auth().await;
        let launch_account_a = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        session
            .state
            .lock()
            .await
            .mark_account_scoped_remote_context();

        let missing_owner_error = session
            .prepare_account_rebind_for_selection(
                Some(launch_account_a.as_str()),
                /*durable_prior_account_id*/ None,
                /*current_input_account_scoped*/ false,
            )
            .await
            .expect_err("launch auth must never be inferred as resumed transcript owner");
        assert!(missing_owner_error.to_string().contains("hosted connector"));

        let durable_account_b = "durable-account-b";
        let mismatch_error = session
            .prepare_account_rebind_for_selection(
                Some(launch_account_a.as_str()),
                Some(durable_account_b),
                /*current_input_account_scoped*/ false,
            )
            .await
            .expect_err("durable account B history must refuse launch account A");
        assert!(mismatch_error.to_string().contains("hosted connector"));

        session
            .prepare_account_rebind_for_selection(
                Some(durable_account_b),
                Some(durable_account_b),
                /*current_input_account_scoped*/ false,
            )
            .await
            .expect("broker-selected durable owner B must resume B-owned context");

        let later_switch_error = session
            .prepare_account_rebind_for_selection(
                Some(launch_account_a.as_str()),
                Some(durable_account_b),
                /*current_input_account_scoped*/ false,
            )
            .await
            .expect_err("seeded account B history must remain pinned to B");

        assert!(later_switch_error.to_string().contains("hosted connector"));
        assert_eq!(
            session
                .services
                .auth_manager
                .auth()
                .await
                .and_then(|auth| auth.get_account_id()),
            Some(launch_account_a)
        );
    }

    #[tokio::test]
    async fn account_scoped_current_input_requires_a_known_matching_owner() {
        let session = session_with_chatgpt_auth().await;
        let account_a = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        session
            .state
            .lock()
            .await
            .bind_account_identity(account_a.clone());

        session
            .prepare_account_rebind_for_selection(
                Some(&account_a),
                /*durable_prior_account_id*/ None,
                /*current_input_account_scoped*/ true,
            )
            .await
            .expect("current bound owner may reuse its own account-scoped input");
        let error = session
            .prepare_account_rebind_for_selection(
                Some("account-b"),
                /*durable_prior_account_id*/ Some(&account_a),
                /*current_input_account_scoped*/ true,
            )
            .await
            .expect_err("account A input must not cross to account B");
        assert!(error.to_string().contains("uploaded file"));
    }

    #[tokio::test]
    async fn live_managed_fork_seed_is_retained_for_future_scoped_input_and_cannot_change() {
        let session = session_with_chatgpt_auth().await;

        session
            .seed_live_managed_fork_remote_context_owner("account-a".to_string())
            .await
            .expect("first typed live-fork owner should seed neutral copied history");
        assert_eq!(
            session
                .state
                .lock()
                .await
                .account_scoped_remote_context_owner(),
            Some("account-a")
        );
        session
            .seed_live_managed_fork_remote_context_owner("account-a".to_string())
            .await
            .expect("idempotent live-fork owner seed should be accepted");
        session
            .validate_live_managed_fork_owner("account-a")
            .await
            .expect("the stored owner should validate for a same-account live fork");
        assert!(
            session
                .validate_live_managed_fork_owner("account-b")
                .await
                .is_err(),
            "a different admitted account cannot fork account-A-owned context"
        );
        let error = session
            .seed_live_managed_fork_remote_context_owner("account-b".to_string())
            .await
            .expect_err("a typed live fork must never overwrite its parent account owner");
        assert!(error.to_string().contains("provenance conflicts"));

        session
            .state
            .lock()
            .await
            .bind_account_identity("account-b".to_string());
        let error = session
            .validate_live_managed_fork_owner("account-a")
            .await
            .expect_err("a conflicting committed runtime account must block fork provenance");
        assert!(error.to_string().contains("provenance conflicts"));
    }

    #[tokio::test]
    async fn neutral_live_fork_seed_retags_to_the_first_admitted_account() {
        let session = session_with_chatgpt_auth().await;
        session
            .seed_live_managed_fork_remote_context_owner("account-a".to_string())
            .await
            .expect("neutral live fork should retain its source provenance");

        {
            let mut state = session.state.lock().await;
            state.bind_account_identity("account-b".to_string());
            assert_eq!(
                state.account_scoped_remote_context_owner(),
                Some("account-b"),
                "a dormant owner seed must follow the neutral child's admitted account"
            );
            let account_b_file = ResponseItem::Message {
                id: None,
                role: "user".to_string(),
                content: vec![codex_protocol::models::ContentItem::InputText {
                    text: "inspect sediment://account-b-file".to_string(),
                }],
                phase: None,
                internal_chat_message_metadata_passthrough: None,
            };
            state.record_items([&account_b_file], TruncationPolicy::Bytes(1024));
            assert_eq!(
                state.account_scoped_remote_context_owner(),
                Some("account-b")
            );
        }

        session
            .prepare_account_rebind_for_selection(
                Some("account-b"),
                Some("account-b"),
                /*current_input_account_scoped*/ false,
            )
            .await
            .expect("new B-scoped history must validate against durable owner B");
    }

    #[tokio::test]
    async fn hosted_connector_context_allows_same_account_runtime_refresh() {
        let session = session_with_chatgpt_auth().await;
        let account_id = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        {
            let mut state = session.state.lock().await;
            state.bind_account_identity(account_id.clone());
            state.mark_account_scoped_remote_context();
        }

        session
            .prepare_account_rebind_for_account(Some(&account_id))
            .await
            .expect("same-account token/runtime refresh should keep connector context valid");
    }

    #[tokio::test]
    async fn prepare_rebind_aborts_account_bound_startup_prewarm() {
        struct DropFlag(Arc<AtomicBool>);

        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let session = session_with_chatgpt_auth().await;
        let dropped = Arc::new(AtomicBool::new(false));
        let task_dropped = Arc::clone(&dropped);
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            let _drop_flag = DropFlag(task_dropped);
            let _ = started_tx.send(());
            std::future::pending::<CodexResult<crate::client::ModelClientSession>>().await
        });
        started_rx.await.expect("prewarm task should start");
        session
            .set_session_startup_prewarm(SessionStartupPrewarmHandle::new(
                task,
                Instant::now(),
                Duration::from_secs(30),
            ))
            .await;

        session
            .prepare_account_rebind()
            .await
            .expect("idle prewarm should be aborted before account switch");

        assert!(dropped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn managed_rebind_sequence_ends_at_foreground_mcp_publication() {
        let stages = Arc::new(StdMutex::new(Vec::new()));
        let record = |stage| -> AccountRebindStep<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
            })
        };
        let check = |stage, changed| -> AccountRebindCheck<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
                changed
            })
        };

        run_account_rebind_sequence(
            true,
            false,
            check("plugin-fence", true),
            check("model-fence", true),
            record("session-state"),
            record("model-refresh"),
            record("hooks"),
            record("mcp"),
        )
        .await;

        assert_eq!(
            *stages.lock().expect("stage mutex"),
            vec![
                "plugin-fence",
                "model-fence",
                "session-state",
                "model-refresh",
                "hooks",
                "mcp"
            ]
        );
    }

    #[tokio::test]
    async fn same_identity_only_refreshes_auth_sensitive_mcp_runtime() {
        let stages = Arc::new(StdMutex::new(Vec::new()));
        let record = |stage| -> AccountRebindStep<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
            })
        };
        let check = |stage| -> AccountRebindCheck<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
                false
            })
        };

        run_account_rebind_sequence(
            false,
            false,
            check("plugin-fence"),
            check("model-fence"),
            record("session-state"),
            record("model-refresh"),
            record("hooks"),
            record("mcp"),
        )
        .await;

        assert_eq!(
            *stages.lock().expect("stage mutex"),
            vec!["plugin-fence", "model-fence", "mcp"]
        );
    }

    #[tokio::test]
    async fn shared_cache_change_rebuilds_same_account_session_without_clearing_its_state() {
        let stages = Arc::new(StdMutex::new(Vec::new()));
        let record = |stage| -> AccountRebindStep<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
            })
        };
        let check = |stage, changed| -> AccountRebindCheck<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
                changed
            })
        };

        run_account_rebind_sequence(
            false,
            false,
            check("plugin-fence", true),
            check("model-fence", true),
            record("session-state"),
            record("model-refresh"),
            record("hooks"),
            record("mcp"),
        )
        .await;

        assert_eq!(
            *stages.lock().expect("stage mutex"),
            vec![
                "plugin-fence",
                "model-fence",
                "model-refresh",
                "hooks",
                "mcp"
            ]
        );
    }

    #[tokio::test]
    async fn dirty_same_account_runtime_rebuilds_hooks_before_mcp_publication() {
        let stages = Arc::new(StdMutex::new(Vec::new()));
        let record = |stage| -> AccountRebindStep<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
            })
        };
        let check = |stage| -> AccountRebindCheck<'static> {
            let stages = Arc::clone(&stages);
            Box::pin(async move {
                stages.lock().expect("stage mutex").push(stage);
                false
            })
        };

        run_account_rebind_sequence(
            false,
            true,
            check("plugin-fence"),
            check("model-fence"),
            record("session-state"),
            record("model-refresh"),
            record("hooks"),
            record("mcp"),
        )
        .await;
        assert_eq!(
            *stages.lock().expect("stage mutex"),
            vec!["plugin-fence", "model-fence", "hooks", "mcp"]
        );
    }

    #[tokio::test]
    async fn completed_plugin_mutation_requires_rebind_before_delayed_callback_runs() {
        let session = session_with_chatgpt_auth().await;
        let account_id = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        session
            .state
            .lock()
            .await
            .bind_account_identity(account_id.clone());
        session.mcp_refresh.publish_account_runtime_through(
            account_id.clone(),
            session.mcp_refresh.account_runtime_generation(),
            session
                .services
                .plugins_manager
                .effective_plugins_generation(),
        );
        assert!(!session.account_rebind_required(&account_id).await);

        session
            .services
            .plugins_manager
            .rebind_auth_identity(Some("plugin-account-mutated-before-callback".to_string()))
            .await;

        assert!(session.account_rebind_required(&account_id).await);
        assert!(
            session
                .acquire_account_runtime_commit_guard(&account_id)
                .is_none(),
            "a completed plugin mutation must fail commit before any callback dirties the session"
        );
    }

    #[tokio::test]
    async fn plugin_mutation_between_context_rebuild_and_final_commit_forces_retry() {
        let (mut raw_session, turn_context) = make_session_and_context().await;
        raw_session.services.auth_manager =
            AuthManager::from_auth_for_testing(CodexAuth::create_dummy_chatgpt_auth_for_testing());
        let session = Arc::new(raw_session);
        let account_id = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        session
            .state
            .lock()
            .await
            .bind_account_identity(account_id.clone());
        session.mcp_refresh.publish_account_runtime_through(
            account_id.clone(),
            session.mcp_refresh.account_runtime_generation(),
            session
                .services
                .plugins_manager
                .effective_plugins_generation(),
        );

        let (_refreshed, rebuilt_generation) = session
            .refresh_account_scoped_turn_context_with_plugin_generation(Arc::new(turn_context))
            .await;
        session
            .services
            .plugins_manager
            .rebind_auth_identity(Some("mutation-between-rebuild-and-commit".to_string()))
            .await;

        let final_plugin_guard = session
            .services
            .plugins_manager
            .acquire_effective_plugins_epoch_read()
            .await;
        assert_ne!(final_plugin_guard.generation(), rebuilt_generation);
        assert!(
            session
                .acquire_account_runtime_commit_guard(&account_id)
                .is_none(),
            "the final commit must retry rather than install context built from the prior plugin generation"
        );
    }

    #[tokio::test]
    async fn commit_guard_defers_background_invalidation_until_running_task_commit() {
        let session = session_with_chatgpt_auth().await;
        let account_id = session
            .services
            .auth_manager
            .auth()
            .await
            .and_then(|auth| auth.get_account_id())
            .expect("test ChatGPT auth should have an account id");
        session
            .state
            .lock()
            .await
            .bind_account_identity(account_id.clone());
        session.mcp_refresh.publish_account_runtime_through(
            account_id.clone(),
            session.mcp_refresh.account_runtime_generation(),
            session
                .services
                .plugins_manager
                .effective_plugins_generation(),
        );

        let commit_guard = session
            .acquire_account_runtime_commit_guard(&account_id)
            .expect("clean matching runtime should enter the commit boundary");
        let delayed_session = Arc::clone(&session);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let delayed_invalidation = std::thread::spawn(move || {
            started_tx.send(()).expect("signal callback start");
            delayed_session.mark_account_runtime_dirty();
            finished_tx.send(()).expect("signal callback finish");
        });

        started_rx.recv().expect("callback thread should start");
        std::thread::sleep(Duration::from_millis(20));
        assert!(finished_rx.try_recv().is_err());

        drop(commit_guard);
        finished_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("background invalidation should finish after commit");
        delayed_invalidation
            .join()
            .expect("background invalidation should finish after commit");
        assert!(session.account_rebind_required(&account_id).await);
    }
}
