use std::collections::BTreeMap;

use crate::context::AdditionalContextDeveloperFragment;
use crate::context::AdditionalContextUserFragment;
use crate::context::ContextualUserFragment;
use codex_protocol::models::ResponseInputItem;
use codex_protocol::protocol::AdditionalContextEntry;
use codex_protocol::protocol::AdditionalContextKind;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AdditionalContextStore {
    values: BTreeMap<String, AdditionalContextEntry>,
}

impl AdditionalContextStore {
    /// Computes the model-visible delta without advancing the retained
    /// additional-context snapshot. Idle turn admission uses this distinction
    /// so a refused or cancelled turn can retry the same context update.
    pub(crate) fn preview(
        &self,
        values: &BTreeMap<String, AdditionalContextEntry>,
    ) -> Vec<ResponseInputItem> {
        values
            .iter()
            .filter(|(key, value)| self.values.get(*key) != Some(*value))
            .map(|(key, entry)| match entry.kind {
                AdditionalContextKind::Untrusted => {
                    AdditionalContextUserFragment::new(key.clone(), entry.value.clone())
                        .into_response_input_item()
                }
                AdditionalContextKind::Application => {
                    AdditionalContextDeveloperFragment::new(key.clone(), entry.value.clone())
                        .into_response_input_item()
                }
            })
            .collect()
    }

    /// Advances the retained snapshot and returns the delta committed by this
    /// turn. Callers must invoke this only once turn admission is irreversible.
    pub(crate) fn commit(
        &mut self,
        values: BTreeMap<String, AdditionalContextEntry>,
    ) -> Vec<ResponseInputItem> {
        let fragments = self.preview(&values);
        self.values = values;
        fragments
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn application_context(value: &str) -> BTreeMap<String, AdditionalContextEntry> {
        BTreeMap::from([(
            "workspace".to_string(),
            AdditionalContextEntry {
                value: value.to_string(),
                kind: AdditionalContextKind::Application,
            },
        )])
    }

    #[test]
    fn refused_admission_does_not_consume_previewed_context() {
        let mut store = AdditionalContextStore::default();
        let values = application_context("first");

        let refused_preview = store.preview(&values);
        let retry_preview = store.preview(&values);

        assert_eq!(retry_preview, refused_preview);
        assert_eq!(retry_preview.len(), 1);
        assert_eq!(store.commit(values.clone()), retry_preview);
        assert!(store.preview(&values).is_empty());
    }
}
