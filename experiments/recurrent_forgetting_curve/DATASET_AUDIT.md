# Dataset feasibility

FC.2 can reconstruct enough verified **learner–lexeme sessions** for an offline order comparison. The public file aggregates attempts within each lesson or practice session. It cannot provide the order of individual answers or a direct measure of first-attempt recall in a multi-attempt session. [Official column documentation](https://github.com/duolingo/halflife-regression#data-set) · [Settles and Meeder, 2016](https://aclanthology.org/P16-1174/)

## Verified historical sample

The first 1,000,000 canonical CSV rows match the SHA-256 saved with the FC.1 deployment artifact. Their timestamps cover 23.50 hours, from February 28, 2013 at 18:28 UTC to March 1, 2013 at 17:58 UTC. The authors describe roughly two weeks of logs in the full 379,004,009-byte gzip. FC.2 audited the historical prefix and reserved an additional bounded segment for learner freshness. [Aggregate audit](results/dataset_audit.json) · [Frozen cohort manifest](results/manifest.json)

| Measure | Rows or distinct groups |
|---|---:|
| Anonymous learners | 20,204 |
| Vocabulary items, keyed by learning language and lexeme ID | 12,176 |
| Learner–item sequences | 621,377 |
| Raw sequences of length 1 / 2 / 3 / 4–7 / 8+ | 430,123 / 105,343 / 45,428 / 35,799 / 4,684 |
| Verified segments of length 1 / 2 / 3 / 4–7 / 8+ | 483,327 / 107,822 / 42,423 / 30,420 / 2,982 |
| Longest raw sequence / longest verified segment | 72 / 46 |
| Missing learner IDs / languages / lexeme IDs / timestamps / recorded gaps | 0 / 0 / 0 / 0 / 0 |
| One-attempt sessions / multi-attempt sessions / partly correct sessions | 596,858 / 403,142 / 88,347 |

The file order reversed calendar time in 16,907 adjacent transitions across all records. Within a learner–item pair, one timestamp tie affected two rows. Both are discarded. After sorting by timestamp, 42,279 of 378,622 examined links failed the gap check and 5,018 failed the exposure or correct-count increment check. The mismatch categories can overlap. A failed link starts a new segment. The link uses the preceding session’s attempt outcome and the current row’s **prior** counts as verification of an observed timestamp transition. Counts cannot establish order on their own. There is no assumption that a segment began when a learner first saw the word.

| Gap measure | p25 | Median | p90 | p99 | Maximum |
|---|---:|---:|---:|---:|---:|
| Source `delta`, including earlier unobserved sessions | 8.4 min | 19.9 hr | 16.0 days | 110.3 days | 448.8 days |
| Verified adjacent sessions inside the prefix | 3.6 min | 6.4 min | 83.9 min | 16.9 hr | 21.6 hr |

Under the historical 70/15/15 learner split, 102,156 / 23,975 / 23,246 targets had at least two verified prior sessions. Of these, 9,421 / 2,274 / 2,427 had a prediction gap of at least one hour. All partitions passed the advance feasibility requirements in [audit_config.json](audit_config.json), including minimum unique-learner coverage. The audit scanned the historical sample for structure and target types. Model selection uses learner-disjoint validation and a later-source test cohort that is outside this audit's million rows.

## Target, leakage and coverage

- Score the session fraction `session_correct / session_seen`. The published `p_recall` agreed within 0.005 on every audited row. A one-attempt row has a binary label. A fractional row provides aggregate outcomes for the whole session.
- Keep the target’s `delta` and prior exposure/correct counts. Exclude its answers, attempt count, reconstructed fraction, future records and identifiers from model input. A target can become a history event for a later strictly verified target after its outcome is observed.
- Recurrent histories contain prior event values and their historical gaps. They omit absolute timestamps, source row indices, cumulative counter values within historical events, and derived order positions so the shuffled control cannot trivially sort events back into order.
- Learner and language-scoped lexeme IDs group and partition records. Shared vocabulary across learners is expected. The learners were unseen within FC.1 and the FC.2 development cohort for the later-source holdout. SLAM uses a separate release with anonymous identifiers and a different exercise-level target, so cross-release learner overlap cannot be verified. The personalization comparison used synthetic learners for benchmark selection. The app’s local quiz uses individual correctness and a retry exclusion, and its private data was outside FC.2.
- The collection window truncates local history, and Duolingo’s exercise scheduling influences both gaps and outcomes. Long reported target gaps often lead back to sessions outside the observed history. These traces cannot establish a causal forgetting rate or validation on the Korean deck.

## Provenance and license

Credit Burr Settles, Brendan Meeder, and Duolingo, Inc. Cite *A Trainable Spaced Repetition Model for Language Learning*, ACL 2016, and *Duolingo Spaced Repetition Data*, Harvard Dataverse V1, DOI `10.7910/DVN/N8XJME`. The file record identifies datafile `3091087`, `settles.acl16.learning_traces.13m.csv.gz`, and full-gzip MD5 `0a1cae5eb7ad4b0bd9c0de91d74fcced`. This study downloaded a byte range and verifies canonical row hashes. The remote MD5 identifies the full archive. [Dataverse record](https://doi.org/10.7910/DVN/N8XJME) · [ACL paper](https://aclanthology.org/P16-1174/)

The Dataverse terms specify **CC BY-NC 4.0** for the data. Attribute the source, link the license, identify changes, and restrict reuse to noncommercial purposes. FC.2 changes the grouping, cohort splits, feature representation and aggregate reporting. It publishes aggregate evidence and local reproduction code. Duolingo’s linked HLR source code has a separate MIT license. [Dataset license](https://creativecommons.org/licenses/by-nc/4.0/) · [Official HLR repository](https://github.com/duolingo/halflife-regression)
