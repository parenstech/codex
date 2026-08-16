use super::*;
use std::sync::atomic::AtomicBool;

fn review_reasoning_effort_for_preview(
    current_effort: Option<ReasoningEffortConfig>,
    review_model_info: &ModelInfo,
    parent_model: &str,
    speculative_account_startup_suppressed: bool,
) -> Option<ReasoningEffortConfig> {
    let Some(current_effort) = current_effort else {
        return None;
    };
    if speculative_account_startup_suppressed
        || review_model_info.slug == parent_model
        || review_model_info.used_fallback_model_metadata
        || review_model_info
            .supported_reasoning_levels
            .iter()
            .any(|preset| preset.effort == current_effort)
    {
        return Some(current_effort);
    }

    let supported_reasoning_levels = &review_model_info.supported_reasoning_levels;
    supported_reasoning_levels
        .get(supported_reasoning_levels.len().saturating_sub(1) / 2)
        .map(|preset| preset.effort.clone())
        .or_else(|| review_model_info.default_reasoning_level.clone())
}

/// Spawn a review thread using the given prompt.
pub(super) async fn spawn_review_thread(
    sess: Arc<Session>,
    config: Arc<Config>,
    parent_turn_context: Arc<TurnContext>,
    sub_id: String,
    resolved: crate::review_prompts::ResolvedReviewRequest,
) {
    let model_is_task_override = config.review_model.is_some();
    let model = config
        .review_model
        .clone()
        .unwrap_or_else(|| parent_turn_context.model_info.slug.clone());
    let speculative_account_startup_suppressed =
        crate::turn_auth::speculative_account_startup_suppressed();
    let (review_model_info, available_models) = if speculative_account_startup_suppressed {
        let (_model, model_info, available_models) = super::bundled_account_neutral_model_snapshot(
            &Some(model.clone()),
            /*allow_provider_model_fallback*/ false,
            config.as_ref(),
        )
        .await;
        (model_info, available_models)
    } else {
        let model_info = sess
            .services
            .models_manager
            .get_model_info(&model, &config.to_models_manager_config())
            .await;
        let available_models = sess
            .services
            .models_manager
            .list_models(
                RefreshStrategy::OnlineIfUncached,
                config.http_client_factory(),
            )
            .await;
        (model_info, available_models)
    };
    // For reviews, disable web_search and view_image regardless of global settings.
    let mut review_features = sess.features.clone();
    let _ = review_features.disable(Feature::WebSearchRequest);
    let _ = review_features.disable(Feature::WebSearchCached);
    let _ = review_features.disable(Feature::Goals);
    let review_web_search_mode = WebSearchMode::Disabled;
    let unified_exec_shell_mode = UnifiedExecShellMode::for_session(
        codex_tools::unified_exec_feature_mode_for_features(review_features.get()),
        crate::tools::tool_user_shell_type(sess.services.user_shell.as_ref()),
        sess.services.shell_zsh_path.as_ref(),
        sess.services.main_execve_wrapper_exe.as_ref(),
    );

    let review_prompt = resolved.prompt.clone();
    let provider = parent_turn_context.provider.clone();
    let auth_manager = parent_turn_context.auth_manager.clone();
    let model_info = review_model_info.clone();

    // Build per‑turn client with the requested model/family.
    let mut per_turn_config = (*parent_turn_context.config).clone();
    // Preserve configured overrides without carrying over the parent model's defaults.
    per_turn_config.token_budget = config.token_budget.clone();
    per_turn_config.model = Some(model.clone());
    per_turn_config.features = review_features.clone();
    // The handler's `config` is the immutable session-startup snapshot. The
    // parent turn carries any later thread-settings update and is authoritative
    // for this review.
    let configured_reasoning_effort = parent_turn_context.configured_reasoning_effort.clone();
    per_turn_config.model_reasoning_effort = review_reasoning_effort_for_preview(
        configured_reasoning_effort.clone(),
        &review_model_info,
        &parent_turn_context.model_info.slug,
        speculative_account_startup_suppressed,
    );
    if let Err(err) = per_turn_config.web_search_mode.set(review_web_search_mode) {
        let fallback_value = per_turn_config.web_search_mode.value();
        tracing::warn!(
            error = %err,
            ?review_web_search_mode,
            ?fallback_value,
            "review web_search_mode is disallowed by requirements; keeping constrained value"
        );
    }

    let session_telemetry = parent_turn_context
        .session_telemetry
        .clone()
        .with_model(model.as_str(), review_model_info.slug.as_str());
    let auth_manager_for_context = auth_manager.clone();
    let provider_for_context = provider.clone();
    let session_telemetry_for_context = session_telemetry.clone();
    let reasoning_effort = per_turn_config.model_reasoning_effort.clone();
    let reasoning_summary = per_turn_config
        .model_reasoning_summary
        .unwrap_or(model_info.default_reasoning_summary);
    let session_source = parent_turn_context.session_source.clone();
    let (
        forked_from_thread_id,
        thread_source,
        service_tier,
        configured_service_tier,
        base_instructions,
        base_instructions_is_model_derived,
    ) = {
        let state = sess.state.lock().await;
        (
            state.session_configuration.forked_from_thread_id,
            state.session_configuration.thread_source.clone(),
            state
                .session_configuration
                .service_tier
                .clone()
                .or_else(|| config.service_tier.clone()),
            state
                .session_configuration
                .configured_service_tier
                .clone()
                .or_else(|| config.service_tier.clone()),
            BaseInstructions {
                text: match state.session_configuration.base_instructions_source {
                    BaseInstructionsSource::Model => {
                        review_model_info.get_model_instructions(parent_turn_context.personality)
                    }
                    BaseInstructionsSource::Config | BaseInstructionsSource::History => {
                        state.session_configuration.base_instructions.clone()
                    }
                },
            },
            state.session_configuration.base_instructions_source == BaseInstructionsSource::Model,
        )
    };
    per_turn_config.service_tier = service_tier;

    let per_turn_config = Arc::new(per_turn_config);
    let review_turn_id = sub_id.to_string();
    let turn_metadata_state = Arc::new(TurnMetadataState::new(
        sess.session_id().to_string(),
        sess.thread_id().to_string(),
        forked_from_thread_id,
        parent_turn_context.parent_thread_id,
        &session_source,
        thread_source,
        review_turn_id.clone(),
        #[allow(deprecated)]
        parent_turn_context.cwd.clone(),
        &parent_turn_context.permission_profile(),
        parent_turn_context.windows_sandbox_level,
        parent_turn_context.network.is_some(),
    ));

    let extension_data = Arc::new(codex_extension_api::ExtensionData::new(
        review_turn_id.clone(),
    ));
    extension_data.insert(parent_turn_context.skills_snapshot().as_ref().clone());

    let review_turn_context = TurnContext {
        sub_id: review_turn_id.clone(),
        trace_id: current_span_trace_id(),
        realtime_active: parent_turn_context.realtime_active,
        code_mode_available: parent_turn_context.code_mode_available,
        config: per_turn_config,
        auth_manager: auth_manager_for_context,
        model_info: model_info.clone(),
        base_instructions,
        base_instructions_is_model_derived,
        model_is_task_override,
        managed_account_settings: None,
        configured_service_tier,
        configured_reasoning_effort,
        session_telemetry: session_telemetry_for_context,
        provider: provider_for_context,
        reasoning_effort,
        reasoning_summary,
        session_source,
        history_mode: parent_turn_context.history_mode,
        parent_thread_id: parent_turn_context.parent_thread_id,
        originator: parent_turn_context.originator.clone(),
        environments: parent_turn_context.environments.clone(),
        available_models,
        unified_exec_shell_mode,
        current_date: parent_turn_context.current_date.clone(),
        timezone: parent_turn_context.timezone.clone(),
        app_server_client_name: parent_turn_context.app_server_client_name.clone(),
        developer_instructions: None,
        mode: parent_turn_context.mode,
        collaboration_mode_developer_instructions: parent_turn_context
            .collaboration_mode_developer_instructions
            .clone(),
        multi_agent_version: MultiAgentVersion::Disabled,
        multi_agent_version_is_task_override: true,
        personality: parent_turn_context.personality,
        network: parent_turn_context.network.clone(),
        windows_sandbox_level: parent_turn_context.windows_sandbox_level,
        #[allow(deprecated)]
        cwd: parent_turn_context.cwd.clone(),
        final_output_json_schema: None,
        dynamic_tools: parent_turn_context.dynamic_tools.clone(),
        turn_metadata_state,
        extension_data,
        turn_timing_state: Arc::new(TurnTimingState::default()),
        terminal_error: Arc::new(Mutex::new(None)),
        server_model_warning_emitted: AtomicBool::new(false),
        model_verification_emitted: AtomicBool::new(false),
    };

    // Seed the child task with the review prompt as the initial user message.
    let input = vec![TurnInput::UserInput {
        content: vec![UserInput::Text {
            text: review_prompt,
            // Review prompt is synthesized; no UI element ranges to preserve.
            text_elements: Vec::new(),
        }],
        client_id: None,
    }];
    let tc = Arc::new(review_turn_context);
    if tc.environments.single_local_environment_cwd().is_some() {
        tc.turn_metadata_state.spawn_git_enrichment_task();
    }
    // TODO(ccunningham): Review turns currently rely on `spawn_task` for TurnComplete but do not
    // emit a parent TurnStarted. Consider giving review a full parent turn lifecycle
    // (TurnStarted + TurnComplete) for consistency with other standalone tasks.
    if sess
        .try_spawn_task(tc.clone(), input, ReviewTask::new())
        .await
        .is_err()
    {
        return;
    }

    // Announce entering review mode so UIs can switch modes.
    let item = TurnItem::EnteredReviewMode(EnteredReviewModeItem {
        id: uuid::Uuid::now_v7().to_string(),
        target: resolved.target,
        user_facing_hint: resolved.user_facing_hint,
    });
    sess.emit_turn_item_started(&tc, &item).await;
    sess.emit_turn_item_completed(&tc, item).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use codex_protocol::openai_models::ReasoningEffortPreset;

    #[test]
    fn managed_review_defers_reasoning_clamp_until_selected_catalog() {
        let mut speculative_model =
            codex_models_manager::model_info::model_info_from_slug("speculative-review-model");
        speculative_model.slug = "speculative-review-model".to_string();
        speculative_model.used_fallback_model_metadata = false;
        speculative_model.supported_reasoning_levels = vec![ReasoningEffortPreset {
            description: "medium".to_string(),
            effort: ReasoningEffortConfig::Medium,
        }];

        assert_eq!(
            review_reasoning_effort_for_preview(
                Some(ReasoningEffortConfig::XHigh),
                &speculative_model,
                "parent-model",
                /*speculative_account_startup_suppressed*/ true,
            ),
            Some(ReasoningEffortConfig::XHigh)
        );
        assert_eq!(
            review_reasoning_effort_for_preview(
                Some(ReasoningEffortConfig::XHigh),
                &speculative_model,
                "parent-model",
                /*speculative_account_startup_suppressed*/ false,
            ),
            Some(ReasoningEffortConfig::Medium)
        );

        let launch_effort = Some(ReasoningEffortConfig::High);
        let runtime_parent_effort = Some(ReasoningEffortConfig::Low);
        assert_ne!(launch_effort, runtime_parent_effort);
        assert_eq!(
            review_reasoning_effort_for_preview(
                runtime_parent_effort,
                &speculative_model,
                "parent-model",
                /*speculative_account_startup_suppressed*/ true,
            ),
            Some(ReasoningEffortConfig::Low)
        );
    }
}
