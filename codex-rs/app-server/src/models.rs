use std::sync::Arc;

use codex_app_server_protocol::Model;
use codex_app_server_protocol::ModelServiceTier;
use codex_app_server_protocol::ModelUpgradeInfo;
use codex_app_server_protocol::ReasoningEffortOption;
use codex_core::ThreadManager;
use codex_http_client::HttpClientFactory;
use codex_models_manager::manager::RefreshStrategy;
use codex_protocol::openai_models::ModelPreset;
use codex_protocol::openai_models::ReasoningEffortPreset;

pub async fn supported_models(
    thread_manager: Arc<ThreadManager>,
    include_hidden: bool,
    http_client_factory: HttpClientFactory,
) -> Vec<Model> {
    thread_manager
        .list_models(RefreshStrategy::OnlineIfUncached, http_client_factory)
        .await
        .into_iter()
        .filter(|preset| include_hidden || preset.show_in_picker)
        .map(model_from_preset)
        .collect()
}

/// Returns only the catalog compiled into this binary. This path never reads
/// the shared model cache, consults AuthManager, or opens the models endpoint,
/// so App Server can answer picker bootstrap requests before managed turn
/// admission selects an account.
pub fn supported_bundled_models(include_hidden: bool) -> Vec<Model> {
    let Ok(response) = codex_models_manager::bundled_models_response() else {
        return Vec::new();
    };
    let mut models = response.models;
    models.sort_by_key(|model| model.priority);
    let presets = models.into_iter().map(ModelPreset::from).collect();
    let mut presets = ModelPreset::filter_by_auth(presets, /*chatgpt_mode*/ true);
    ModelPreset::mark_default_by_picker_visibility(&mut presets);
    presets
        .into_iter()
        .filter(|preset| include_hidden || preset.show_in_picker)
        .map(model_from_preset)
        .collect()
}

fn model_from_preset(preset: ModelPreset) -> Model {
    Model {
        id: preset.id.to_string(),
        model: preset.model.to_string(),
        upgrade: preset.upgrade.as_ref().map(|upgrade| upgrade.id.clone()),
        upgrade_info: preset.upgrade.as_ref().map(|upgrade| ModelUpgradeInfo {
            model: upgrade.id.clone(),
            upgrade_copy: upgrade.upgrade_copy.clone(),
            model_link: upgrade.model_link.clone(),
            migration_markdown: upgrade.migration_markdown.clone(),
        }),
        availability_nux: preset.availability_nux.map(Into::into),
        display_name: preset.display_name.to_string(),
        description: preset.description.to_string(),
        model_specialty: preset.model_specialty,
        hidden: !preset.show_in_picker,
        supported_reasoning_efforts: reasoning_efforts_from_preset(
            preset.supported_reasoning_efforts,
        ),
        default_reasoning_effort: preset.default_reasoning_effort,
        input_modalities: preset.input_modalities,
        supports_personality: preset.supports_personality,
        additional_speed_tiers: preset.additional_speed_tiers,
        service_tiers: preset
            .service_tiers
            .into_iter()
            .map(|service_tier| ModelServiceTier {
                id: service_tier.id,
                name: service_tier.name,
                description: service_tier.description,
            })
            .collect(),
        default_service_tier: preset.default_service_tier,
        is_default: preset.is_default,
    }
}

fn reasoning_efforts_from_preset(
    efforts: Vec<ReasoningEffortPreset>,
) -> Vec<ReasoningEffortOption> {
    efforts
        .into_iter()
        .map(|preset| ReasoningEffortOption {
            reasoning_effort: preset.effort,
            description: preset.description,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::model_from_preset;
    use super::supported_bundled_models;
    use codex_protocol::openai_models::ModelPreset;

    #[test]
    fn account_neutral_model_picker_uses_only_the_compiled_catalog() {
        let visible = supported_bundled_models(/*include_hidden*/ false);
        let with_hidden = supported_bundled_models(/*include_hidden*/ true);

        assert!(!visible.is_empty());
        assert!(with_hidden.len() >= visible.len());
        assert_eq!(visible.iter().filter(|model| model.is_default).count(), 1);

        let response = codex_models_manager::bundled_models_response().expect("bundled catalog");
        let mut expected_presets = ModelPreset::filter_by_auth(
            response.models.into_iter().map(ModelPreset::from).collect(),
            /*chatgpt_mode*/ true,
        );
        ModelPreset::mark_default_by_picker_visibility(&mut expected_presets);
        let expected_with_hidden = expected_presets
            .iter()
            .cloned()
            .map(model_from_preset)
            .collect::<Vec<_>>();
        let expected_visible = expected_presets
            .into_iter()
            .filter(|preset| preset.show_in_picker)
            .map(model_from_preset)
            .collect::<Vec<_>>();
        assert_eq!(with_hidden, expected_with_hidden);
        assert_eq!(visible, expected_visible);
    }
}
