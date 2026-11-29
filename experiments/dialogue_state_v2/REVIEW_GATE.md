# DST.2A review gate closure

The contract, evaluation conventions and independent author handoff are ready. Work stops at this gate pending explicit authorization for DST.2B. The audit confirmed non-independent benchmark construction, substantial grammar overlap, limited lexical coverage and false resolution in the historical evaluator. The evidence does not establish intentional manipulation. [Audit](AUDIT.md)

## Baseline and freeze verification

| Item | Verified value |
| --- | --- |
| Reconstructed audited DST.1 commit | `540b6ff01943ab5cca1cf9995499977fd9273873` |
| Annotated tag | `dst1-audited` |
| Captured `develop` parent and pre-DST source | `7a8bb6d0b4620dcbeb2e55a7de89a816c43f7e68` |
| Portable Git bundle SHA-256 | `7e1b55846feab39a7d85a63b79bdfae9974302844b08ca2f40c98c8db736d691` |
| Original freeze archive SHA-256 | `311373063ec2afcb72f82c80823d137b00282fb1483fde9a603f2b7f579c836c` |
| Original freeze manifest SHA-256 | `145fd01176a47bc80042421e9501668f55d68ef9f0411a2ed82dc9f9cff36a85` |

The tag is registered locally and carried by the portable Git bundle. The reconstruction starts from the recorded parent and writes the 70 audited `dst1/` files from the original archive as raw Git blobs. Other paths are inherited from the parent. The commit identifies the audited working-tree snapshot. The exact revision used for the original historical run was unrecorded. [Git bundle](dst1-audited.bundle) · [Freeze manifest](DST1_FREEZE.json) · [Original archive](dst1-baseline.zip)

The verifier imported the tag into a temporary Git store, checked its parent, checked that all changed paths belonged to the freeze, and matched all 70 DST.1 Git blobs and all 70 corresponding working-tree files to the manifest. It also matched 28 pre-DST entries through Git archive with the original Windows line-ending conversion and checked all 98 files in the original freeze archive. The frozen implementation, evaluator, scenarios and scores matched byte for byte. [Verifier](verify_dst1_revision.py) · [Historical score file](../dialogue_state/results.json)

From the repository root, run the same verification and frozen regression suite with the recorded Python environment.

```powershell
& .venv/Scripts/python.exe -B -m experiments.dialogue_state_v2.verify_dst1_revision --worktree
& .venv/Scripts/python.exe -I -B experiments/dialogue_state_v2/audit_replay.py test
```

If you want the tag in a checkout that contains the recorded parent, import the bundle with the following command.

```powershell
git fetch experiments/dialogue_state_v2/dst1-audited.bundle refs/tags/dst1-audited:refs/tags/dst1-audited
```

The frozen production regression suite passed 379 tests in 19.78 seconds on CPython 3.11.9. The run reported one `audioop` deprecation warning from discord.py. [Audit reproduction](README.md#reproduce-dst2a)

## Contract and scoring decisions

- Score grounded meaning independently of execution permission. Every plan mutation requires the owner's valid explicit numbered approval. Treat a plan change through the frozen baseline's bare or reply-reference approval paths as a DST.2 authorization failure. A hardened rules-only guard receives its own candidate identity. [Behavior](BEHAVIOR.md) · [Protocol](PROTOCOL.md#comparison-and-permissions)
- Use the frozen primary macro-F1 projection, full-set mixed-intent diagnostics and the documented abstention and authorization rules. Require gains of at least 5 absolute points in macro-F1 and strict resolution with positive lower bounds on the paired 95% intervals. Use 10,000 paired family-bootstrap replicates with PCG64 seed 42. [Protocol](PROTOCOL.md#primary-semantic-metric)

## Evaluator integrity

The 15 controlled tests passed. Correct controls resolved. The scorer rejected missing answers, wrong facts, irrelevant or repeated clarification, same-value unauthorized writes, wrong proposal lifecycle, incorrect approval, missing authorized effects and silence in place of a refusal. SQLite instrumentation observed a same-value update whose before and after snapshots matched. The tests used controlled response and database defects to verify the scorer. [Observed results](EVALUATOR_INTEGRITY.md) · [Test code](test_evaluator_integrity.py)

## Independent author handoff

The ZIP contains exactly `BEHAVIOR.md`, `dataset.schema.json` and `DATASET_CARD.md`. Each entry matches its source file byte for byte. The ZIP SHA-256 is `5ac8ecea16bf8941b8207edd59c8f3fd44a784334308f776b0dcf77af11def8c`. The schema passed Draft 2020-12 metaschema validation and 38 in-memory acceptance and rejection checks. Timestamp checks used an inline offset-bearing date-time validator because the optional format dependency was absent. [Handoff ZIP](dst2-author-handoff.zip) · [Schema](dataset.schema.json)

When blind test authoring is authorized, give the detached agent this ZIP in a separate workspace with no access to this repository, chat history, parser, features, known regressions, historical scenarios or model outputs. The custodian receives the submission privately. [Authoring and submission instructions](DATASET_CARD.md)

## Remaining blockers

| Phase | Required before proceeding |
| --- | --- |
| DST.2B | Explicit authorization and reviewed development data with scenario-family-separated training and validation. |
| Blind authoring and freeze | A detached author with the restricted package, qualified review for the covered languages, and a custodian who can validate independence and freeze the submission outside the implementation workspace. |
| DST.2C | A frozen validation-selected candidate, comparator and runtime settings. Freeze and validate the offline scoring runner, production observation adapters and multilingual reply adjudication process. Confirm receipt of a separately frozen independent corpus. |

No candidate was trained or selected. No independent blind dataset was authored or scored.
