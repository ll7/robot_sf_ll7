# Research findings in the evidence registry

A finding keeps a bounded claim tied to the software state that motivated it, the experiment that
tested it, and the analysis and review that explain its current standing. Record a finding when
another agent could reuse an interim result or run a concrete falsification test. Keep design
rationale in [reasoning notes](../reasoning/) and use [evidence bundles](../evidence/) for
checksummed evidence payloads.

## Record, run and review

1. **Register the hypothesis before running it.** Add `<id>.yaml` using the
   [record schema](finding.schema.json). Write one sentence, name the campaign, give a full
   producing Git SHA and list the literal repository-relative files or directories whose changes
   could invalidate the claim. Declare the development or evaluation seed tier, or use
   `deterministic` for a seedless check. For a prospective test, commit and publish the
   preregistration with its UTC timestamp, prediction, decisive test, planned sample size and
   interval plan. Specify what would change your mind. Use `historical` for backfilled evidence
   whose prospective registration cannot be established.
2. **Append the result.** Add a new YAML document after `---` with the run ID if available,
   start timestamp, sample count and unit, interval or reason it is inapplicable, and remaining
   uncertainty. Report negative and null results with the same fields. The bound SHA identifies
   the tested software, while `analysis.script` and `analysis.pr` identify the analysis.
   Link a versioned W&B run or artifact, a `nas-manifest:<sha256>` identifier, or a public
   receipt with its SHA-256. State which bytes the digest covers. Keep raw data, seed values,
   machine names and private paths outside the public record. Historical receipts may explicitly
   use `null` for unrecoverable provenance. Record the gap in the uncertainty field. The CLI
   reports missing historical digests.
3. **Append the verdict after independent review.** Every finding starts as `hypothesis`.
   An independent reviewer checks the claim against the registered test, the producing commit,
   the seed tier and the result, then records `supported` or `refuted` with the date, prior and
   new status, verdict link and reviewer. Reviewers verify the preregistration was published
   before acquisition. Every supported finding gets a `recheck_due` date. A later independent
   recheck appends a dated `recheck` document with its evidence and next due date. A finding's
   status covers its stated scope. Benchmark or dissertation admission follows the existing
   review process.
4. **Preserve claims and history.** Append a YAML document for each result, transition or recheck.
   Keep the first document and previous events as published. Give a materially changed claim or
   a claim rebound to different software a new ID, then append a transition to
   `superseded-by:<new-id>` on the old finding and link the evidence. Keep both files. The
   CLI audits parsed document prefixes across the first-parent history of `origin/main` and
   checks working files against the published prefixes. The report identifies the main commits
   that rewrote or removed records and flags broken supersession chains.

Use quoted dates of the form `'YYYY-MM-DD'` and quoted timestamps so YAML preserves them as
strings. For an example with research evidence and review history, see
[the release pattern checks](release-008-pedestrian-patterns.yaml). The
[head-on hypothesis](head-on-lateral-attraction.yaml) shows prospective registration.

## Check freshness

Fetch the remote reference and use the existing registry entry point.

```bash
git fetch origin main
uv run python scripts/tools/lint_evidence_registry.py --list-findings
uv run python scripts/tools/lint_evidence_registry.py --list-findings \
  --status supported --staleness possibly-stale
```

The report reads the finding files in the working tree and evaluates them against one resolved
`origin/main` commit. It lists first-parent commits that changed a bound path, including changes
later reverted. For a diverged release commit, it reports main-side changes since the shared Git
ancestor and flags remaining differences against the release. When the main-side log shows no
bound-path changes, the report also compares the bound and main trees to catch a study commit
merged through another parent. A missing commit, bound path or
complete history produces `possibly-stale`, as does an overdue review. A superseded finding
reports `superseded`. Use `--as-of YYYY-MM-DD` to reproduce a dated report.

Add a probe when a deterministic, cheap observable can distinguish changed behavior from source
edits. A probe is a tracked Python script that prints one stable result token and exits zero.
Record the script and expected token in the finding. Run `--run-probes` explicitly in a trusted,
clean checkout of the fetched main commit. If the probe covers the finding's scope, a match
takes precedence over path changes, which remain visible, and a changed token flags possible
staleness. Absent or failed probes fall back to Git, and an overdue review remains visible even
after a matching probe. Set `informational: true` when the probe covers only part of the finding.
The [HSFM probe](../../../scripts/tools/probe_hsfm_translation.py) reports one deterministic
translation step while the pilot's freshness still follows Git and its review status.
The [campaign regression](https://github.com/ll7/robot_sf_ll7/pull/10551) checks the full
scenario-to-trajectory path.

Treat a stale row as a request to inspect its commits and repeat the cheapest decisive check.
Keep the historical result and append the independent recheck, or supersede it if the claim or
binding changes. Findings and diagnostics are advisory under
[#10451](https://github.com/ll7/robot_sf_ll7/issues/10451). The existing registry workflow publishes the report on its scheduled and manual runs. The job
summary lists the findings, and the downloadable report includes changing commits. The command
reports elapsed time and the number of path queries. The initial five records took about half a second on a local
full-history checkout. Each opt-in probe has a ten-second timeout. The CLI does not launch a
campaign or download evidence.
