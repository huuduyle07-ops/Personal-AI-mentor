# DST.2 model card

## Status

DST.2A froze and replayed the existing deterministic baselines. Learned implementation, model selection, artifacts, thresholds and validation measurements await approval. The production comparison point is frozen variant B below, corresponding to historical DST.1 variant C. [Baseline identity](AUDIT.md)

## Candidates proposed for DST.2B

| Candidate | Description |
| --- | --- |
| A | Original stateless NLU from the frozen Git commit. |
| B | DST.1 deterministic parser with dialogue state. The stateless DST.1 ablation can provide historical context. |
| C | `DecisionTreeClassifier`. |
| D | `RandomForestClassifier`. |
| E | `LogisticRegression`. |
| F | `LinearSVC` with a validated margin threshold or separately calibrated confidence. Treat raw decision scores as margins. |
| G | Existing local generative NLU when its backend, model digest and runtime configuration are verified. |

Compare standalone proposal quality and hybrid arbitration with deterministic rules where appropriate. Keep the production dialogue and downstream validation contract common across learned candidates. A learned prediction can propose an interpretation, with deterministic checks for slot evidence, owner, numbered approval, pending status and revisions, KST day, SQLite transactions and receipt deduplication. Preserve abstention when interpretation or evidence remains insufficient. Keep numerical duration extraction deterministic. The model has no authority to execute controls.

## Planned feature ablation and selection

| Ablation | Feature groups |
| --- | --- |
| F1 | Structured semantic features describing observable quantities, roles, polarity, uncertainty, time and operation evidence. |
| F2 | Word TF-IDF. |
| F3 | Character TF-IDF. |
| F4 | Word and character features with structured semantic features. |
| F5 | F4 with inference-time state, including pending intent, missing slots and dialogue status. |

Fit preprocessing only on training folds using a scikit-learn `Pipeline` and `ColumnTransformer` where applicable. Exclude IDs, gold labels, scenario/split/family metadata and information unavailable at the evaluated turn. Use validation for model, feature, hyperparameter and threshold selection. Track margins and abstentions, and freeze the candidate bundle before any blind scoring. The planned scope is lightweight CPU classifiers with no neural sequence, embedding or attention models. [Evaluation protocol](PROTOCOL.md)
