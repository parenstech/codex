//! Session-wide mutable state.

use codex_protocol::models::AdditionalPermissionProfile;
use codex_protocol::models::AgentMessageInputContent;
use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::ResponseItem;
use codex_sandboxing::policy_transforms::merge_permission_profiles;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use super::AdditionalContextStore;
use super::auto_compact_window::AutoCompactWindow;
use super::auto_compact_window::AutoCompactWindowIds;
use super::auto_compact_window::AutoCompactWindowSnapshot;
use crate::context_manager::ContextManager;
use crate::session::PreviousTurnSettings;
use crate::session::session::SessionConfiguration;
use crate::session::time_reminder::CurrentTimeReminderState;
use crate::session_startup_prewarm::SessionStartupPrewarmHandle;
use codex_protocol::protocol::RateLimitSnapshot;
use codex_protocol::protocol::TokenUsage;
use codex_protocol::protocol::TokenUsageInfo;
use codex_protocol::protocol::TurnContextItem;
use codex_utils_output_truncation::TruncationPolicy;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RateLimitObservation {
    pub(crate) snapshot: RateLimitSnapshot,
    pub(crate) observed_at_unix_ms: u64,
    pub(crate) sequence: u64,
}

/// Persistent, session-scoped state previously stored directly on `Session`.
pub(crate) struct SessionState {
    pub(crate) session_configuration: SessionConfiguration,
    pub(crate) history: ContextManager,
    pub(crate) latest_rate_limits: Option<RateLimitSnapshot>,
    /// Latest observation for the canonical Codex quota bucket. The UI-facing
    /// `latest_rate_limits` may instead contain another named bucket, but only
    /// this stream is safe to attribute to managed-account selection.
    latest_canonical_rate_limits_observation: Option<RateLimitObservation>,
    /// Exact ChatGPT identity whose account-scoped state is currently retained.
    /// This is session-local even though plugin and model caches are process-shared.
    bound_account_id: Option<String>,
    /// A hosted connector call makes the transcript nonportable even when it
    /// contains no explicit uploaded-file URI.
    account_scoped_remote_context: bool,
    /// Durable owner of the nonportable transcript state. Resumed history
    /// starts unknown and is seeded only from the broker's thread binding.
    account_scoped_remote_context_owner: Option<String>,
    /// One-shot fence for encrypted reasoning reconstructed from a pre-process
    /// rollout. Its account provenance cannot be inferred from the launch
    /// credential, so the first durable managed admission sanitizes it even
    /// when the broker has no prior thread owner.
    resumed_encrypted_reasoning_requires_sanitization: bool,
    pub(crate) server_reasoning_included: bool,
    pub(crate) mcp_dependency_prompted: HashSet<String>,
    pub(crate) additional_context: AdditionalContextStore,
    /// Settings used by the latest regular user turn, used for turn-to-turn
    /// model/realtime handling on subsequent regular turns (including full-context
    /// reinjection after resume or `/compact`).
    previous_turn_settings: Option<PreviousTurnSettings>,
    /// Runtime accounting state for the active auto-compaction window.
    auto_compact_window: AutoCompactWindow,
    /// Startup prewarmed session prepared during session initialization.
    pub(crate) startup_prewarm: Option<SessionStartupPrewarmHandle>,
    pub(crate) current_time_reminder: CurrentTimeReminderState,
    pub(crate) active_connector_selection: HashSet<String>,
    pub(crate) pending_session_start_sources: VecDeque<codex_hooks::SessionStartSource>,
    granted_permissions_by_environment_id: HashMap<String, AdditionalPermissionProfile>,
    next_turn_is_first: bool,
}

impl SessionState {
    /// Create a new session state mirroring previous `State::default()` semantics.
    #[cfg(test)]
    pub(crate) fn new(session_configuration: SessionConfiguration) -> Self {
        Self::new_with_auto_compact_window_ids(
            session_configuration,
            AutoCompactWindowIds::new_initial(),
        )
    }

    pub(crate) fn new_with_auto_compact_window_ids(
        session_configuration: SessionConfiguration,
        auto_compact_window_ids: AutoCompactWindowIds,
    ) -> Self {
        let history = ContextManager::new();
        Self {
            session_configuration,
            history,
            latest_rate_limits: None,
            latest_canonical_rate_limits_observation: None,
            bound_account_id: None,
            account_scoped_remote_context: false,
            account_scoped_remote_context_owner: None,
            resumed_encrypted_reasoning_requires_sanitization: false,
            server_reasoning_included: false,
            mcp_dependency_prompted: HashSet::new(),
            additional_context: AdditionalContextStore::default(),
            previous_turn_settings: None,
            auto_compact_window: AutoCompactWindow::new_with_ids(auto_compact_window_ids),
            startup_prewarm: None,
            current_time_reminder: CurrentTimeReminderState::default(),
            active_connector_selection: HashSet::new(),
            pending_session_start_sources: VecDeque::new(),
            granted_permissions_by_environment_id: HashMap::new(),
            next_turn_is_first: true,
        }
    }

    // History helpers
    pub(crate) fn record_items<I>(&mut self, items: I, policy: TruncationPolicy)
    where
        I: IntoIterator,
        I::Item: std::ops::Deref<Target = ResponseItem>,
    {
        let bound_account_id = self.bound_account_id.clone();
        let account_scoped_remote_context = &mut self.account_scoped_remote_context;
        let account_scoped_remote_context_owner = &mut self.account_scoped_remote_context_owner;
        self.history.record_items(
            items.into_iter().inspect(|item| {
                if response_item_uses_codex_apps(item)
                    || response_item_has_account_scoped_remote_handle(item)
                    || response_item_has_account_scoped_encrypted_artifact(item)
                {
                    *account_scoped_remote_context = true;
                    if account_scoped_remote_context_owner.is_none() {
                        *account_scoped_remote_context_owner = bound_account_id.clone();
                    }
                }
            }),
            policy,
        );
    }

    pub(crate) fn previous_turn_settings(&self) -> Option<PreviousTurnSettings> {
        self.previous_turn_settings.clone()
    }
    pub(crate) fn set_previous_turn_settings(
        &mut self,
        previous_turn_settings: Option<PreviousTurnSettings>,
    ) {
        self.previous_turn_settings = previous_turn_settings;
    }

    pub(crate) fn set_next_turn_is_first(&mut self, value: bool) {
        self.next_turn_is_first = value;
    }

    pub(crate) fn take_next_turn_is_first(&mut self) -> bool {
        let is_first_turn = self.next_turn_is_first;
        self.next_turn_is_first = false;
        is_first_turn
    }

    pub(crate) fn clone_history(&self) -> ContextManager {
        self.history.clone()
    }

    pub(crate) fn replace_history(
        &mut self,
        items: Vec<ResponseItem>,
        reference_context_item: Option<TurnContextItem>,
    ) {
        self.account_scoped_remote_context = items.iter().any(|item| {
            response_item_uses_codex_apps(item)
                || response_item_has_account_scoped_remote_handle(item)
                || response_item_has_account_scoped_encrypted_artifact(item)
        });
        self.account_scoped_remote_context_owner = if self.account_scoped_remote_context {
            self.bound_account_id.clone()
        } else {
            None
        };
        self.history.replace(items);
        self.history
            .set_reference_context_item(reference_context_item);
        self.auto_compact_window.clear_prefill();
    }

    pub(crate) fn set_token_info(&mut self, info: Option<TokenUsageInfo>) {
        self.history.set_token_info(info);
    }

    pub(crate) fn set_reference_context_item(&mut self, item: Option<TurnContextItem>) {
        self.history.set_reference_context_item(item);
    }

    pub(crate) fn reference_context_item(&self) -> Option<TurnContextItem> {
        self.history.reference_context_item()
    }

    // Token/rate limit helpers
    pub(crate) fn update_token_info_from_usage(
        &mut self,
        usage: &TokenUsage,
        model_context_window: Option<i64>,
    ) {
        self.history.update_token_info(usage, model_context_window);
    }

    pub(crate) fn ensure_auto_compact_window_server_prefill_from_usage(
        &mut self,
        usage: &TokenUsage,
    ) {
        self.auto_compact_window
            .ensure_server_observed_prefill_from_usage(usage);
    }

    pub(crate) fn set_auto_compact_window_estimated_prefill(&mut self, tokens: i64) {
        self.auto_compact_window.set_estimated_prefill(tokens);
    }

    pub(crate) fn auto_compact_window_snapshot(&self) -> AutoCompactWindowSnapshot {
        self.auto_compact_window.snapshot()
    }

    pub(crate) fn claim_token_budget_reminder(&mut self) -> bool {
        self.auto_compact_window.claim_token_budget_reminder()
    }

    pub(crate) fn claim_auto_compact_fallback(&mut self) -> bool {
        self.auto_compact_window.claim_auto_compact_fallback()
    }

    pub(crate) fn auto_compact_window_number(&self) -> u64 {
        self.auto_compact_window.window_number()
    }

    pub(crate) fn auto_compact_window_ids(&self) -> AutoCompactWindowIds {
        self.auto_compact_window.ids()
    }

    pub(crate) fn restore_auto_compact_window(
        &mut self,
        window_number: u64,
        ids: AutoCompactWindowIds,
    ) {
        self.auto_compact_window.restore(window_number, ids);
    }

    pub(crate) fn advance_auto_compact_window(&mut self) -> (u64, AutoCompactWindowIds) {
        self.auto_compact_window.advance()
    }

    pub(crate) fn request_new_context_window(&mut self) {
        self.auto_compact_window.request_new_context_window();
    }

    pub(crate) fn take_new_context_window_request(&mut self) -> bool {
        self.auto_compact_window.take_new_context_window_request()
    }

    pub(crate) fn start_new_context_window(&mut self) -> (u64, AutoCompactWindowIds) {
        let window = self.auto_compact_window.advance();
        self.auto_compact_window.clear_prefill();
        window
    }

    pub(crate) fn token_info(&self) -> Option<TokenUsageInfo> {
        self.history.token_info()
    }

    pub(crate) fn set_rate_limits(&mut self, snapshot: RateLimitSnapshot) {
        let is_canonical_codex = snapshot
            .limit_id
            .as_deref()
            .is_none_or(|limit_id| limit_id == "codex");
        if is_canonical_codex {
            let wall_clock_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
                .unwrap_or(1)
                .max(1);
            let observed_at_unix_ms = next_rate_limit_observed_at_unix_ms(wall_clock_unix_ms);
            let sequence = next_rate_limit_observation_sequence();
            let snapshot = merge_rate_limit_fields(
                self.latest_canonical_rate_limits_observation
                    .as_ref()
                    .map(|observation| &observation.snapshot),
                snapshot.clone(),
            );
            self.latest_canonical_rate_limits_observation = Some(RateLimitObservation {
                snapshot,
                observed_at_unix_ms,
                sequence,
            });
        }
        self.latest_rate_limits = Some(merge_rate_limit_fields(
            self.latest_rate_limits.as_ref(),
            snapshot,
        ));
    }

    /// Clears quota metadata before accepting observations from another account.
    /// Rate-limit responses are sparse, so retaining the previous snapshot would
    /// otherwise merge the old account's credits or weekly window into the new one.
    pub(crate) fn clear_account_rate_limits(&mut self) {
        self.latest_rate_limits = None;
        self.latest_canonical_rate_limits_observation = None;
    }

    pub(crate) fn latest_rate_limits_observation(&self) -> Option<RateLimitObservation> {
        self.latest_canonical_rate_limits_observation
            .clone()
            .filter(|observation| observation.snapshot.primary.is_some())
    }

    /// Captures the latest accepted canonical Codex quota observation for a
    /// turn-completion cursor. A later completion must publish only a canonical
    /// observation strictly newer than this value, otherwise it could attribute
    /// a prior turn or another named quota bucket to the selected account.
    pub(crate) fn rate_limits_observation_cursor(&self) -> u64 {
        self.latest_canonical_rate_limits_observation
            .as_ref()
            .map(|observation| observation.observed_at_unix_ms)
            .unwrap_or(0)
    }

    pub(crate) fn latest_rate_limits_observation_after(
        &self,
        cursor: u64,
    ) -> Option<RateLimitObservation> {
        self.latest_rate_limits_observation()
            .filter(|observation| observation.observed_at_unix_ms > cursor)
    }

    pub(crate) fn account_identity_changed(&self, account_id: &str) -> bool {
        self.bound_account_id.as_deref() != Some(account_id)
    }

    pub(crate) fn bind_account_identity(&mut self, account_id: String) {
        // A live-fork seed reserves provenance for the account selected when
        // the child was created, even before copied history contains anything
        // account-scoped. A neutral child may still move accounts before its
        // first hosted handle; retag that dormant seed with the admitted
        // account. Once scoped context exists, preflight must preserve and
        // validate its original owner instead.
        if !self.has_account_scoped_remote_context()
            && self.account_scoped_remote_context_owner.is_some()
        {
            self.account_scoped_remote_context_owner = Some(account_id.clone());
        }
        self.bound_account_id = Some(account_id);
    }

    pub(crate) fn mark_account_scoped_remote_context(&mut self) {
        self.account_scoped_remote_context = true;
        if self.account_scoped_remote_context_owner.is_none() {
            self.account_scoped_remote_context_owner = self.bound_account_id.clone();
        }
    }

    pub(crate) fn has_account_scoped_remote_context(&self) -> bool {
        self.account_scoped_remote_context
            || self.has_account_scoped_remote_handles()
            || self.has_account_scoped_encrypted_artifacts()
    }

    pub(crate) fn account_scoped_remote_context_owner(&self) -> Option<&str> {
        self.account_scoped_remote_context_owner.as_deref()
    }

    pub(crate) fn bind_account_scoped_remote_context_owner(&mut self, account_id: String) {
        self.account_scoped_remote_context_owner = Some(account_id);
    }

    /// Seeds provenance for an explicitly typed live managed fork. The owner
    /// is retained even while copied history is neutral because the child's
    /// first input may introduce an account-scoped handle.
    pub(crate) fn seed_live_managed_fork_remote_context_owner(
        &mut self,
        account_id: String,
    ) -> bool {
        match self.account_scoped_remote_context_owner.as_deref() {
            Some(existing) => existing == account_id,
            None => {
                self.account_scoped_remote_context_owner = Some(account_id);
                true
            }
        }
    }

    pub(crate) fn bound_account_id(&self) -> Option<&str> {
        self.bound_account_id.as_deref()
    }

    /// Returns true when the transcript contains an OpenAI-hosted file reference.
    /// These handles are authorized to the account that uploaded them and cannot
    /// be carried transparently into a request authenticated as another account.
    pub(crate) fn has_account_scoped_remote_handles(&self) -> bool {
        self.history
            .raw_items()
            .iter()
            .any(response_item_has_account_scoped_remote_handle)
    }

    /// Returns true when the transcript contains encrypted Responses artifacts
    /// that cannot be replayed under a different ChatGPT account.
    pub(crate) fn has_account_scoped_encrypted_artifacts(&self) -> bool {
        self.history
            .raw_items()
            .iter()
            .any(response_item_has_account_scoped_encrypted_artifact)
    }

    /// Arms a one-shot scrub when reconstructed history contains ordinary
    /// encrypted reasoning. Call this exactly once after resume/fork history
    /// reconstruction; live reasoning recorded later must not re-arm it.
    pub(crate) fn arm_resumed_encrypted_reasoning_sanitization(&mut self) {
        self.resumed_encrypted_reasoning_requires_sanitization |= self
            .history
            .raw_items()
            .iter()
            .any(response_item_has_encrypted_reasoning);
    }

    #[cfg(test)]
    #[cfg(test)]
    pub(crate) fn resumed_encrypted_reasoning_requires_sanitization(&self) -> bool {
        self.resumed_encrypted_reasoning_requires_sanitization
    }

    /// Consumes the resume scrub only after broker admission is durable.
    pub(crate) fn take_resumed_encrypted_reasoning_sanitization(&mut self) -> bool {
        std::mem::take(&mut self.resumed_encrypted_reasoning_requires_sanitization)
    }

    pub(crate) fn token_info_and_rate_limits(
        &self,
    ) -> (Option<TokenUsageInfo>, Option<RateLimitSnapshot>) {
        (self.token_info(), self.latest_rate_limits.clone())
    }

    pub(crate) fn set_token_usage_full(&mut self, context_window: i64) {
        self.history.set_token_usage_full(context_window);
    }

    pub(crate) fn get_total_token_usage(&self, server_reasoning_included: bool) -> i64 {
        self.history
            .get_total_token_usage(server_reasoning_included)
    }

    pub(crate) fn set_server_reasoning_included(&mut self, included: bool) {
        self.server_reasoning_included = included;
    }

    pub(crate) fn server_reasoning_included(&self) -> bool {
        self.server_reasoning_included
    }

    pub(crate) fn record_mcp_dependency_prompted<I>(&mut self, names: I)
    where
        I: IntoIterator<Item = String>,
    {
        self.mcp_dependency_prompted.extend(names);
    }

    pub(crate) fn mcp_dependency_prompted(&self) -> HashSet<String> {
        self.mcp_dependency_prompted.clone()
    }

    pub(crate) fn set_session_startup_prewarm(
        &mut self,
        startup_prewarm: SessionStartupPrewarmHandle,
    ) {
        self.startup_prewarm = Some(startup_prewarm);
    }

    pub(crate) fn take_session_startup_prewarm(&mut self) -> Option<SessionStartupPrewarmHandle> {
        self.startup_prewarm.take()
    }

    // Adds connector IDs to the active set and returns the merged selection.
    pub(crate) fn merge_connector_selection<I>(&mut self, connector_ids: I) -> HashSet<String>
    where
        I: IntoIterator<Item = String>,
    {
        self.active_connector_selection.extend(connector_ids);
        self.active_connector_selection.clone()
    }

    // Returns the current connector selection tracked on session state.
    pub(crate) fn get_connector_selection(&self) -> HashSet<String> {
        self.active_connector_selection.clone()
    }

    // Removes all currently tracked connector selections.
    pub(crate) fn clear_connector_selection(&mut self) {
        self.active_connector_selection.clear();
    }

    pub(crate) fn queue_pending_session_start_source(
        &mut self,
        value: codex_hooks::SessionStartSource,
    ) {
        self.pending_session_start_sources.push_back(value);
    }

    pub(crate) fn take_pending_session_start_source(
        &mut self,
    ) -> Option<codex_hooks::SessionStartSource> {
        self.pending_session_start_sources.pop_front()
    }

    pub(crate) fn record_granted_permissions(
        &mut self,
        environment_id: &str,
        permissions: AdditionalPermissionProfile,
    ) {
        let granted_permissions = merge_permission_profiles(
            self.granted_permissions_by_environment_id
                .get(environment_id),
            Some(&permissions),
        );
        if let Some(granted_permissions) = granted_permissions {
            self.granted_permissions_by_environment_id
                .insert(environment_id.to_string(), granted_permissions);
        }
    }

    pub(crate) fn granted_permissions(
        &self,
        environment_id: &str,
    ) -> Option<AdditionalPermissionProfile> {
        self.granted_permissions_by_environment_id
            .get(environment_id)
            .cloned()
    }
}

static LAST_RATE_LIMIT_OBSERVED_AT_UNIX_MS: AtomicU64 = AtomicU64::new(0);
static LAST_RATE_LIMIT_OBSERVATION_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn next_rate_limit_observed_at_unix_ms(wall_clock_unix_ms: u64) -> u64 {
    let mut previous = LAST_RATE_LIMIT_OBSERVED_AT_UNIX_MS.load(Ordering::Acquire);
    loop {
        let next = wall_clock_unix_ms.max(1).max(previous.saturating_add(1));
        match LAST_RATE_LIMIT_OBSERVED_AT_UNIX_MS.compare_exchange_weak(
            previous,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return next,
            Err(actual) => previous = actual,
        }
    }
}

fn next_rate_limit_observation_sequence() -> u64 {
    let mut previous = LAST_RATE_LIMIT_OBSERVATION_SEQUENCE.load(Ordering::Acquire);
    loop {
        let next = previous.saturating_add(1).max(1);
        match LAST_RATE_LIMIT_OBSERVATION_SEQUENCE.compare_exchange_weak(
            previous,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return next,
            Err(actual) => previous = actual,
        }
    }
}

const OPENAI_FILE_URI_PREFIX: &str = "sediment://";

pub(crate) fn response_item_has_account_scoped_remote_handle(item: &ResponseItem) -> bool {
    match item {
        ResponseItem::Message { content, .. } => content.iter().any(|item| match item {
            ContentItem::InputImage { image_url, .. } => is_account_scoped_remote_handle(image_url),
            ContentItem::InputAudio { audio_url } => is_account_scoped_remote_handle(audio_url),
            ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                is_account_scoped_remote_handle(text)
            }
        }),
        ResponseItem::AgentMessage { content, .. } => content.iter().any(|content| match content {
            AgentMessageInputContent::InputText { text } => is_account_scoped_remote_handle(text),
            AgentMessageInputContent::EncryptedContent { .. } => false,
        }),
        ResponseItem::FunctionCall { arguments, .. }
        | ResponseItem::CustomToolCall {
            input: arguments, ..
        } => serialized_value_has_account_scoped_remote_handle(arguments),
        ResponseItem::ToolSearchCall {
            execution,
            arguments,
            ..
        } => {
            is_account_scoped_remote_handle(execution)
                || json_value_has_account_scoped_remote_handle(arguments)
        }
        ResponseItem::FunctionCallOutput { output, .. }
        | ResponseItem::CustomToolCallOutput { output, .. } => serde_json::to_value(output)
            .is_ok_and(|value| json_value_has_account_scoped_remote_handle(&value)),
        ResponseItem::ToolSearchOutput {
            execution, tools, ..
        } => {
            is_account_scoped_remote_handle(execution)
                || tools
                    .iter()
                    .any(json_value_has_account_scoped_remote_handle)
        }
        ResponseItem::ImageGenerationCall { result, .. } => is_account_scoped_remote_handle(result),
        ResponseItem::AdditionalTools { .. }
        | ResponseItem::Reasoning { .. }
        | ResponseItem::LocalShellCall { .. }
        | ResponseItem::WebSearchCall { .. }
        | ResponseItem::Compaction { .. }
        | ResponseItem::CompactionTrigger { .. }
        | ResponseItem::ContextCompaction { .. }
        | ResponseItem::Other => false,
    }
}

/// Detects encrypted Responses artifacts that cannot be made portable by
/// dropping a server item ID. Compactions, agent messages, encrypted function
/// arguments, and encrypted tool outputs must remain bound to their originating
/// account. Ordinary reasoning encryption is intentionally excluded because
/// managed sampling removes prior-turn reasoning before an account switch.
pub(crate) fn response_item_has_account_scoped_encrypted_artifact(item: &ResponseItem) -> bool {
    match item {
        ResponseItem::AgentMessage { content, .. } => content
            .iter()
            .any(|content| matches!(content, AgentMessageInputContent::EncryptedContent { .. })),
        ResponseItem::FunctionCall {
            encrypted_function_args,
            ..
        } => encrypted_function_args
            .as_ref()
            .is_some_and(|arguments| !arguments.is_empty()),
        ResponseItem::FunctionCallOutput { output, .. }
        | ResponseItem::CustomToolCallOutput { output, .. } => {
            output.content_items().is_some_and(|items| {
                items.iter().any(|item| {
                    matches!(item, FunctionCallOutputContentItem::EncryptedContent { .. })
                })
            })
        }
        ResponseItem::Compaction { .. } => true,
        ResponseItem::ContextCompaction {
            encrypted_content, ..
        } => encrypted_content.is_some(),
        ResponseItem::AdditionalTools { .. }
        | ResponseItem::Message { .. }
        | ResponseItem::Reasoning { .. }
        | ResponseItem::LocalShellCall { .. }
        | ResponseItem::ToolSearchCall { .. }
        | ResponseItem::CustomToolCall { .. }
        | ResponseItem::ToolSearchOutput { .. }
        | ResponseItem::WebSearchCall { .. }
        | ResponseItem::ImageGenerationCall { .. }
        | ResponseItem::CompactionTrigger { .. }
        | ResponseItem::Other => false,
    }
}

fn response_item_has_encrypted_reasoning(item: &ResponseItem) -> bool {
    matches!(
        item,
        ResponseItem::Reasoning {
            encrypted_content: Some(_),
            ..
        }
    )
}

pub(crate) fn response_item_uses_codex_apps(item: &ResponseItem) -> bool {
    match item {
        ResponseItem::FunctionCall {
            name, namespace, ..
        }
        | ResponseItem::CustomToolCall {
            name, namespace, ..
        } => {
            is_codex_apps_tool_identifier(name)
                || namespace
                    .as_deref()
                    .is_some_and(is_codex_apps_tool_identifier)
        }
        ResponseItem::ToolSearchCall {
            execution,
            arguments,
            ..
        } => is_codex_apps_tool_identifier(execution) || json_value_uses_codex_apps(arguments),
        ResponseItem::ToolSearchOutput {
            execution, tools, ..
        } => {
            is_codex_apps_tool_identifier(execution) || tools.iter().any(json_value_uses_codex_apps)
        }
        _ => false,
    }
}

fn is_codex_apps_tool_identifier(value: &str) -> bool {
    value == "codex_apps"
        || value.starts_with("codex_apps__")
        || value.starts_with("mcp__codex_apps")
}

pub(crate) fn is_account_scoped_hosted_connector_reference(value: &str) -> bool {
    value.starts_with("app://") || is_codex_apps_tool_identifier(value)
}

fn serialized_value_has_account_scoped_remote_handle(value: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(value).map_or_else(
        |_| is_account_scoped_remote_handle(value),
        |value| json_value_has_account_scoped_remote_handle(&value),
    )
}

fn json_value_has_account_scoped_remote_handle(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(value) => is_account_scoped_remote_handle(value),
        serde_json::Value::Array(values) => values
            .iter()
            .any(json_value_has_account_scoped_remote_handle),
        serde_json::Value::Object(values) => values
            .values()
            .any(json_value_has_account_scoped_remote_handle),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            false
        }
    }
}

fn json_value_uses_codex_apps(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(value) => is_codex_apps_tool_identifier(value),
        serde_json::Value::Array(values) => values.iter().any(json_value_uses_codex_apps),
        serde_json::Value::Object(values) => values.values().any(json_value_uses_codex_apps),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            false
        }
    }
}

pub(crate) fn is_account_scoped_remote_handle(value: &str) -> bool {
    value.contains(OPENAI_FILE_URI_PREFIX)
}

// Sometimes new snapshots don't include credits or plan information.
// Preserve those from the previous snapshot when missing. For `limit_id`, treat
// missing values as the default `"codex"` bucket.
fn merge_rate_limit_fields(
    previous: Option<&RateLimitSnapshot>,
    mut snapshot: RateLimitSnapshot,
) -> RateLimitSnapshot {
    if snapshot.limit_id.is_none() {
        snapshot.limit_id = Some("codex".to_string());
    }
    if snapshot.credits.is_none() {
        snapshot.credits = previous.and_then(|prior| prior.credits.clone());
    }
    if snapshot.individual_limit.is_none() {
        snapshot.individual_limit = previous.and_then(|prior| prior.individual_limit.clone());
    }
    if snapshot.spend_control_reached.is_none() {
        snapshot.spend_control_reached = previous.and_then(|prior| prior.spend_control_reached);
    }
    if snapshot.plan_type.is_none() {
        snapshot.plan_type = previous.and_then(|prior| prior.plan_type);
    }
    snapshot
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
