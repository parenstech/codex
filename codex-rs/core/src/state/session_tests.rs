use super::*;
use crate::session::tests::make_session_configuration_for_tests;
use crate::state::AutoCompactWindowSnapshot;
use codex_protocol::models::AgentMessageInputContent;
use codex_protocol::models::FunctionCallOutputContentItem;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::protocol::CreditsSnapshot;
use codex_protocol::protocol::RateLimitWindow;
use codex_protocol::protocol::SpendControlLimitSnapshot;
use pretty_assertions::assert_eq;

fn rate_limit_snapshot(limit_id: Option<&str>, used_percent: f64) -> RateLimitSnapshot {
    RateLimitSnapshot {
        limit_id: limit_id.map(str::to_string),
        limit_name: limit_id.map(str::to_string),
        primary: Some(RateLimitWindow {
            used_percent,
            window_minutes: Some(300),
            resets_at: Some(400),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    }
}

#[test]
fn rate_limit_observation_timestamp_advances_across_equal_or_rolled_back_clock_reads() {
    let first_session = next_rate_limit_observed_at_unix_ms(41);
    let second_session_same_clock = next_rate_limit_observed_at_unix_ms(41);
    let first_session_rolled_back_clock = next_rate_limit_observed_at_unix_ms(3);

    assert!(first_session > 0);
    assert!(second_session_same_clock > first_session);
    assert!(first_session_rolled_back_clock > second_session_same_clock);
}

#[test]
fn rate_limit_observation_sequence_advances_process_wide() {
    let first_session = next_rate_limit_observation_sequence();
    let second_session = next_rate_limit_observation_sequence();
    let child_session = next_rate_limit_observation_sequence();

    assert!(first_session > 0);
    assert!(second_session > first_session);
    assert!(child_session > second_session);
}

#[tokio::test]
async fn turn_cursor_excludes_stale_rate_limit_observation_until_a_new_snapshot_arrives() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex".to_string()),
        limit_name: None,
        primary: None,
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });
    let cursor = state.rate_limits_observation_cursor();

    assert_eq!(state.latest_rate_limits_observation_after(cursor), None);

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex".to_string()),
        limit_name: None,
        primary: Some(RateLimitWindow {
            used_percent: 3.0,
            window_minutes: Some(300),
            resets_at: Some(400),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });

    let observation = state
        .latest_rate_limits_observation_after(cursor)
        .expect("a newly accepted snapshot should cross the turn cursor");
    assert!(observation.observed_at_unix_ms > cursor);
    assert!(observation.sequence > 0);
}

#[tokio::test]
async fn managed_quota_observation_ignores_custom_bucket_after_canonical_codex() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(rate_limit_snapshot(Some("codex"), 100.0));
    state.set_rate_limits(rate_limit_snapshot(Some("codex_other"), 10.0));

    assert_eq!(
        state
            .latest_rate_limits
            .as_ref()
            .and_then(|snapshot| snapshot.limit_id.as_deref()),
        Some("codex_other"),
        "the UI-facing latest bucket remains unchanged",
    );
    let observation = state
        .latest_rate_limits_observation_after(0)
        .expect("canonical Codex quota must remain available to the broker");
    assert_eq!(observation.snapshot.limit_id.as_deref(), Some("codex"));
    assert_eq!(
        observation
            .snapshot
            .primary
            .as_ref()
            .map(|window| window.used_percent),
        Some(100.0),
    );
}

#[tokio::test]
async fn managed_quota_observation_uses_canonical_codex_after_custom_bucket() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(rate_limit_snapshot(Some("codex_other"), 10.0));
    assert_eq!(state.rate_limits_observation_cursor(), 0);
    assert_eq!(state.latest_rate_limits_observation_after(0), None);

    state.set_rate_limits(rate_limit_snapshot(None, 100.0));
    let observation = state
        .latest_rate_limits_observation_after(0)
        .expect("missing limit id must normalize to the canonical Codex bucket");
    assert_eq!(observation.snapshot.limit_id.as_deref(), Some("codex"));
    assert_eq!(
        observation
            .snapshot
            .primary
            .as_ref()
            .map(|window| window.used_percent),
        Some(100.0),
    );
}

#[tokio::test]
async fn managed_quota_observation_treats_custom_only_updates_as_uncertain() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(rate_limit_snapshot(Some("codex_other"), 10.0));

    assert_eq!(state.rate_limits_observation_cursor(), 0);
    assert_eq!(state.latest_rate_limits_observation_after(0), None);
}

#[tokio::test]
// Verifies connector merging deduplicates repeated IDs.
async fn merge_connector_selection_deduplicates_entries() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let merged = state.merge_connector_selection([
        "calendar".to_string(),
        "calendar".to_string(),
        "drive".to_string(),
    ]);

    assert_eq!(
        merged,
        HashSet::from(["calendar".to_string(), "drive".to_string()])
    );
}

#[tokio::test]
// Verifies clearing connector selection removes all saved IDs.
async fn clear_connector_selection_removes_entries() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    state.merge_connector_selection(["calendar".to_string()]);

    state.clear_connector_selection();

    assert_eq!(state.get_connector_selection(), HashSet::new());
}

#[tokio::test]
async fn set_rate_limits_defaults_limit_id_to_codex_when_missing() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: None,
        limit_name: None,
        primary: Some(RateLimitWindow {
            used_percent: 12.0,
            window_minutes: Some(60),
            resets_at: Some(100),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });

    assert_eq!(
        state
            .latest_rate_limits
            .as_ref()
            .and_then(|v| v.limit_id.clone()),
        Some("codex".to_string())
    );
}

#[tokio::test]
async fn clearing_account_rate_limits_prevents_sparse_next_account_inheritance() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex".to_string()),
        limit_name: Some("Codex".to_string()),
        primary: Some(RateLimitWindow {
            used_percent: 91.0,
            window_minutes: Some(300),
            resets_at: Some(100),
        }),
        secondary: Some(RateLimitWindow {
            used_percent: 82.0,
            window_minutes: Some(10_080),
            resets_at: Some(200),
        }),
        credits: Some(CreditsSnapshot {
            has_credits: true,
            unlimited: false,
            balance: Some("1.25".to_string()),
        }),
        individual_limit: None,
        spend_control_reached: Some(true),
        plan_type: Some(codex_protocol::account::PlanType::Plus),
        rate_limit_reached_type: None,
    });

    let old_observation = state
        .latest_rate_limits_observation()
        .expect("a rate-limit snapshot should have a coherent observation timestamp");
    assert!(old_observation.observed_at_unix_ms > 0);
    assert!(old_observation.sequence > 0);

    state.clear_account_rate_limits();
    assert_eq!(state.latest_rate_limits_observation(), None);
    state.set_rate_limits(RateLimitSnapshot {
        limit_id: None,
        limit_name: None,
        primary: Some(RateLimitWindow {
            used_percent: 12.0,
            window_minutes: Some(300),
            resets_at: Some(300),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });

    let new_observation = state
        .latest_rate_limits_observation()
        .expect("the next account snapshot should have its own observation timestamp");
    assert!(new_observation.observed_at_unix_ms > 0);
    assert!(new_observation.sequence > old_observation.sequence);

    assert_eq!(
        state.latest_rate_limits,
        Some(RateLimitSnapshot {
            limit_id: Some("codex".to_string()),
            limit_name: None,
            primary: Some(RateLimitWindow {
                used_percent: 12.0,
                window_minutes: Some(300),
                resets_at: Some(300),
            }),
            secondary: None,
            credits: None,
            individual_limit: None,
            spend_control_reached: None,
            plan_type: None,
            rate_limit_reached_type: None,
        })
    );
}

#[tokio::test]
async fn account_identity_binding_is_session_local_and_exact() {
    let mut first = SessionState::new(make_session_configuration_for_tests().await);
    let mut second = SessionState::new(make_session_configuration_for_tests().await);

    first.bind_account_identity("account-a".to_string());
    second.bind_account_identity("account-a".to_string());
    second.bind_account_identity("account-b".to_string());

    assert!(!first.account_identity_changed("account-a"));
    assert!(first.account_identity_changed("account-b"));
    assert!(!second.account_identity_changed("account-b"));
}

#[tokio::test]
async fn codex_apps_call_marks_transcript_account_scoped_without_a_file_uri() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let hosted_call = ResponseItem::FunctionCall {
        id: None,
        name: "mcp__codex_apps__calendar_create_event".to_string(),
        namespace: Some("mcp__codex_apps__calendar".to_string()),
        arguments: r#"{"title":"plain text only"}"#.to_string(),
        encrypted_function_args: None,
        call_id: "call-hosted".to_string(),
        internal_chat_message_metadata_passthrough: None,
    };

    state.record_items([&hosted_call], TruncationPolicy::Bytes(1024));

    assert!(state.has_account_scoped_remote_context());
    assert!(!state.has_account_scoped_remote_handles());
}

#[tokio::test]
async fn local_mcp_call_does_not_pin_transcript_to_chatgpt_account() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let local_call = ResponseItem::FunctionCall {
        id: None,
        name: "mcp__docs__search".to_string(),
        namespace: Some("mcp__docs".to_string()),
        arguments: r#"{"query":"codex"}"#.to_string(),
        encrypted_function_args: None,
        call_id: "call-local".to_string(),
        internal_chat_message_metadata_passthrough: None,
    };

    state.record_items([&local_call], TruncationPolicy::Bytes(1024));

    assert!(!state.has_account_scoped_remote_context());
}

#[tokio::test]
async fn account_scoped_file_handles_are_detected_without_rejecting_plain_history() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let plain = ResponseItem::Message {
        id: None,
        role: "user".to_string(),
        content: vec![codex_protocol::models::ContentItem::InputText {
            text: "continue the local work".to_string(),
        }],
        phase: None,
        internal_chat_message_metadata_passthrough: None,
    };
    state.record_items(
        [&plain],
        codex_utils_output_truncation::TruncationPolicy::Bytes(1024),
    );
    assert!(!state.has_account_scoped_remote_handles());

    let remote_file = ResponseItem::FunctionCall {
        id: None,
        name: "read_file".to_string(),
        namespace: Some("apps".to_string()),
        arguments: r#"{"file":"use sediment://file_account_a"}"#.to_string(),
        encrypted_function_args: None,
        call_id: "call-1".to_string(),
        internal_chat_message_metadata_passthrough: None,
    };
    state.record_items(
        [&remote_file],
        codex_utils_output_truncation::TruncationPolicy::Bytes(1024),
    );

    assert!(state.has_account_scoped_remote_handles());
}

#[test]
fn textual_and_tool_search_file_handles_are_detected_conservatively() {
    let remote_items = [
        ResponseItem::Message {
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: "inspect sediment://text-file".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Message {
            id: None,
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                text: "result sediment://output-file".to_string(),
            }],
            phase: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::AgentMessage {
            id: None,
            author: "agent-a".to_string(),
            recipient: "agent-b".to_string(),
            content: vec![AgentMessageInputContent::InputText {
                text: "forward sediment://agent-file".to_string(),
            }],
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::ToolSearchCall {
            id: None,
            call_id: Some("search-remote-input".to_string()),
            status: Some("completed".to_string()),
            execution: "client".to_string(),
            arguments: serde_json::json!({"query": "sediment://search-input"}),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::ToolSearchOutput {
            id: None,
            call_id: Some("search-remote-output".to_string()),
            status: "completed".to_string(),
            execution: "client".to_string(),
            tools: vec![serde_json::json!({"file": "sediment://search-output"})],
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::ImageGenerationCall {
            id: None,
            status: "completed".to_string(),
            revised_prompt: None,
            result: "sediment://generated-image".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
    ];

    for item in &remote_items {
        assert!(
            response_item_has_account_scoped_remote_handle(item),
            "expected textual remote handle to pin transcript: {item:?}"
        );
    }
}

#[tokio::test]
async fn codex_apps_tool_search_pins_history_but_local_search_remains_portable() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let hosted_search_call = ResponseItem::ToolSearchCall {
        id: None,
        call_id: Some("search-apps".to_string()),
        status: Some("completed".to_string()),
        execution: "client".to_string(),
        arguments: serde_json::json!({"query": "codex_apps__calendar"}),
        internal_chat_message_metadata_passthrough: None,
    };
    let hosted_search_output = ResponseItem::ToolSearchOutput {
        id: None,
        call_id: Some("search-apps".to_string()),
        status: "completed".to_string(),
        execution: "client".to_string(),
        tools: vec![serde_json::json!({"name": "mcp__codex_apps__calendar_read"})],
        internal_chat_message_metadata_passthrough: None,
    };
    let local_search_output = ResponseItem::ToolSearchOutput {
        id: None,
        call_id: Some("search-local".to_string()),
        status: "completed".to_string(),
        execution: "client".to_string(),
        tools: vec![serde_json::json!({"name": "mcp__docs__search"})],
        internal_chat_message_metadata_passthrough: None,
    };

    assert!(response_item_uses_codex_apps(&hosted_search_call));
    assert!(response_item_uses_codex_apps(&hosted_search_output));
    assert!(!response_item_uses_codex_apps(&local_search_output));
    assert!(!response_item_has_account_scoped_remote_handle(
        &hosted_search_output
    ));

    state.record_items(
        [&hosted_search_call, &hosted_search_output],
        TruncationPolicy::Bytes(4096),
    );

    assert!(state.has_account_scoped_remote_context());
    assert!(!state.has_account_scoped_remote_handles());
}

#[tokio::test]
async fn irreducible_encrypted_response_artifacts_pin_transcript_to_account() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);
    let encrypted_items = vec![
        ResponseItem::AgentMessage {
            id: None,
            author: "agent-a".to_string(),
            recipient: "agent-b".to_string(),
            content: vec![AgentMessageInputContent::EncryptedContent {
                encrypted_content: "encrypted-agent-message".to_string(),
            }],
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::FunctionCall {
            id: None,
            name: "remote_tool".to_string(),
            namespace: None,
            arguments: "{}".to_string(),
            encrypted_function_args: Some(vec!["encrypted-arguments".to_string()]),
            call_id: "call-encrypted-arguments".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::FunctionCallOutput {
            id: None,
            call_id: "call-encrypted-output".to_string(),
            output: FunctionCallOutputPayload::from_content_items(vec![
                FunctionCallOutputContentItem::EncryptedContent {
                    encrypted_content: "encrypted-function-output".to_string(),
                },
            ]),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::CustomToolCallOutput {
            id: None,
            call_id: "custom-encrypted-output".to_string(),
            name: Some("remote_custom_tool".to_string()),
            output: FunctionCallOutputPayload::from_content_items(vec![
                FunctionCallOutputContentItem::EncryptedContent {
                    encrypted_content: "encrypted-custom-output".to_string(),
                },
            ]),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::Compaction {
            id: None,
            encrypted_content: "encrypted-compaction".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::ContextCompaction {
            id: None,
            encrypted_content: Some("encrypted-context-compaction".to_string()),
            internal_chat_message_metadata_passthrough: None,
        },
    ];

    for item in &encrypted_items {
        assert!(
            response_item_has_account_scoped_encrypted_artifact(item),
            "expected encrypted artifact to pin transcript: {item:?}"
        );
    }
    state.record_items(encrypted_items.iter(), TruncationPolicy::Bytes(4096));

    assert!(state.has_account_scoped_remote_context());
    assert!(state.has_account_scoped_encrypted_artifacts());
    assert!(!state.has_account_scoped_remote_handles());
}

#[test]
fn removable_or_empty_encrypted_fields_do_not_pin_transcript() {
    let removable_or_empty = [
        ResponseItem::Reasoning {
            id: None,
            summary: Vec::new(),
            content: None,
            encrypted_content: Some("removable-reasoning".to_string()),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::AgentMessage {
            id: None,
            author: "agent-a".to_string(),
            recipient: "agent-b".to_string(),
            content: vec![AgentMessageInputContent::InputText {
                text: "plain text".to_string(),
            }],
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::FunctionCall {
            id: None,
            name: "local_tool".to_string(),
            namespace: None,
            arguments: "{}".to_string(),
            encrypted_function_args: Some(Vec::new()),
            call_id: "call-empty-encryption".to_string(),
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::ContextCompaction {
            id: None,
            encrypted_content: None,
            internal_chat_message_metadata_passthrough: None,
        },
        ResponseItem::FunctionCallOutput {
            id: None,
            call_id: "call-plain-output".to_string(),
            output: FunctionCallOutputPayload::from_content_items(vec![
                FunctionCallOutputContentItem::InputText {
                    text: "plain output".to_string(),
                },
            ]),
            internal_chat_message_metadata_passthrough: None,
        },
    ];

    for item in &removable_or_empty {
        assert!(
            !response_item_has_account_scoped_encrypted_artifact(item),
            "expected item to remain portable: {item:?}"
        );
    }
}

#[tokio::test]
async fn resumed_encrypted_reasoning_scrub_is_armed_and_consumed_once() {
    let mut state = SessionState::new(make_session_configuration_for_tests().await);
    let resumed_reasoning = ResponseItem::Reasoning {
        id: None,
        summary: Vec::new(),
        content: None,
        encrypted_content: Some("encrypted-before-process-start".to_string()),
        internal_chat_message_metadata_passthrough: None,
    };
    state.record_items([&resumed_reasoning], TruncationPolicy::Bytes(4096));

    assert!(!state.resumed_encrypted_reasoning_requires_sanitization());
    state.arm_resumed_encrypted_reasoning_sanitization();
    assert!(state.resumed_encrypted_reasoning_requires_sanitization());
    assert!(state.take_resumed_encrypted_reasoning_sanitization());
    assert!(!state.take_resumed_encrypted_reasoning_sanitization());

    let live_reasoning = ResponseItem::Reasoning {
        id: None,
        summary: Vec::new(),
        content: None,
        encrypted_content: Some("encrypted-after-selected-account".to_string()),
        internal_chat_message_metadata_passthrough: None,
    };
    state.record_items([&live_reasoning], TruncationPolicy::Bytes(4096));
    assert!(
        !state.resumed_encrypted_reasoning_requires_sanitization(),
        "new same-account reasoning must not re-arm the one-shot resume scrub"
    );
}

#[tokio::test]
async fn account_binding_retags_only_a_dormant_live_fork_owner() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut neutral = SessionState::new(session_configuration.clone());
    assert!(neutral.seed_live_managed_fork_remote_context_owner("account-a".to_string()));
    neutral.bind_account_identity("account-b".to_string());
    assert_eq!(
        neutral.account_scoped_remote_context_owner(),
        Some("account-b")
    );

    let mut scoped = SessionState::new(session_configuration);
    assert!(scoped.seed_live_managed_fork_remote_context_owner("account-a".to_string()));
    scoped.mark_account_scoped_remote_context();
    scoped.bind_account_identity("account-b".to_string());
    assert_eq!(
        scoped.account_scoped_remote_context_owner(),
        Some("account-a"),
        "actual scoped context must retain the account that created it"
    );
}

#[tokio::test]
async fn replace_history_clears_auto_compact_window_prefill() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_auto_compact_window_estimated_prefill(/*tokens*/ 100);
    state.replace_history(Vec::new(), /*reference_context_item*/ None);

    assert_eq!(
        state.auto_compact_window_snapshot(),
        AutoCompactWindowSnapshot {
            prefill_input_tokens: None,
        }
    );
}

#[tokio::test]
async fn set_rate_limits_defaults_to_codex_when_limit_id_missing_after_other_bucket() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex_other".to_string()),
        limit_name: Some("codex_other".to_string()),
        primary: Some(RateLimitWindow {
            used_percent: 20.0,
            window_minutes: Some(60),
            resets_at: Some(200),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });
    state.set_rate_limits(RateLimitSnapshot {
        limit_id: None,
        limit_name: None,
        primary: Some(RateLimitWindow {
            used_percent: 30.0,
            window_minutes: Some(60),
            resets_at: Some(300),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });

    assert_eq!(
        state
            .latest_rate_limits
            .as_ref()
            .and_then(|v| v.limit_id.clone()),
        Some("codex".to_string())
    );
}

#[tokio::test]
async fn set_rate_limits_carries_account_metadata_from_codex_to_codex_other() {
    let session_configuration = make_session_configuration_for_tests().await;
    let mut state = SessionState::new(session_configuration);

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex".to_string()),
        limit_name: Some("codex".to_string()),
        primary: Some(RateLimitWindow {
            used_percent: 10.0,
            window_minutes: Some(60),
            resets_at: Some(100),
        }),
        secondary: None,
        credits: Some(CreditsSnapshot {
            has_credits: true,
            unlimited: false,
            balance: Some("50".to_string()),
        }),
        individual_limit: Some(SpendControlLimitSnapshot {
            limit: "25000".to_string(),
            used: "8000".to_string(),
            remaining_percent: 68,
            resets_at: 300,
        }),
        spend_control_reached: Some(true),
        plan_type: Some(codex_protocol::account::PlanType::Plus),
        rate_limit_reached_type: None,
    });

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex_other".to_string()),
        limit_name: None,
        primary: Some(RateLimitWindow {
            used_percent: 30.0,
            window_minutes: Some(120),
            resets_at: Some(200),
        }),
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: None,
        plan_type: None,
        rate_limit_reached_type: None,
    });

    assert_eq!(
        state.latest_rate_limits,
        Some(RateLimitSnapshot {
            limit_id: Some("codex_other".to_string()),
            limit_name: None,
            primary: Some(RateLimitWindow {
                used_percent: 30.0,
                window_minutes: Some(120),
                resets_at: Some(200),
            }),
            secondary: None,
            credits: Some(CreditsSnapshot {
                has_credits: true,
                unlimited: false,
                balance: Some("50".to_string()),
            }),
            individual_limit: Some(SpendControlLimitSnapshot {
                limit: "25000".to_string(),
                used: "8000".to_string(),
                remaining_percent: 68,
                resets_at: 300,
            }),
            spend_control_reached: Some(true),
            plan_type: Some(codex_protocol::account::PlanType::Plus),
            rate_limit_reached_type: None,
        })
    );

    state.set_rate_limits(RateLimitSnapshot {
        limit_id: Some("codex_other".to_string()),
        limit_name: None,
        primary: None,
        secondary: None,
        credits: None,
        individual_limit: None,
        spend_control_reached: Some(false),
        plan_type: None,
        rate_limit_reached_type: None,
    });

    assert_eq!(
        state
            .latest_rate_limits
            .as_ref()
            .and_then(|snapshot| snapshot.spend_control_reached),
        Some(false)
    );
}
