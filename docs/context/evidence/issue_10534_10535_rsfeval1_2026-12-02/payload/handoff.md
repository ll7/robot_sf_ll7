<!-- AI-GENERATED NEEDS-REVIEW -->

# RSFEVAL1 guard and escape evaluation handoff

Campaign `frRSFEVAL1-20261202` ran as Slurm array `37081`. The launch manifest
uses `paper-matrix-v2-guard-escape-eval-0.1.2` as its campaign ID. This packet
supports evidence intake for [#10534][g19] (G19) and [#10535][g16] (G16).
The preregistration defines the paired comparisons and decision rules. This
handoff records diagnostic evidence for independent review before dissertation
claim admission.

## Run identities

- Frozen 0.0.8 plant `373dbfde4f39667cf9e8732dabe7df5118bdeab1`.
- Applied treatment source `837c7b82776ccf7cdc07fc96e8f67a4edd6f4679`
  ([runtime PR #10548][treatment]). Its full-index binary diff from the frozen
  plant matches the launch patch. Decode [guard-ablation.patch.gz] with
  `gzip -dc guard-ablation.patch.gz` to recover the exact applied bytes.
  The decoded patch SHA-256 is
  `4c091b538f8da1e57dcb82229488d2f555040c6c6334714e948c9ab2ff8ef74f`.
- The tracking commit is the Git revision from which this bundle is fetched.
  The bundle manifest’s `commit` field identifies the frozen plant.
- Evaluation seed-set identity `release_eval_0_0_8`, with frozen source-file
  SHA-256 `a8803bade9f39d504d508ba530208ca66acc343376304afd586b82d3308ce706`.
- The two guarded PPO arms share checkpoint
  `ppo_expert_br06_v3_15m_all_maps_randomized_20260304T075200` (174,820,762 bytes,
  SHA-256 `8367af109a27e8879ced0c8913f6eff26df7ec59c31ea88f9a297bb2c141eb09`).

## Launch inputs

The launch froze at `2026-12-02T11:42:51Z`. The producer [SHA256SUMS] inventory
(SHA-256 `5420dda7118e9fc92923b6f4bf4044b4c5ae60b49d24469bd46b51e58de5262a`)
binds all ten original package files. [manifest.json.txt] is the exact launch
`manifest.json` (SHA-256
`839faa05a2f9e156a91475b8e0db5629e2bc2eb919965c727d9949a7915dcdd9`). Its
`arms` array records all 18 bindings, including the guard and escape settings,
the released YAML path and hash, and the effective config hash for each arm.
`frozen_input_sha256` binds the frozen inputs to the plant revision.

[PREREGISTRATION.md] and [groups.yaml] preserve the original design and cell
groups. [campaign.py.txt], [merge_verify.py.txt], [analysis.py.txt], and
[upload_wandb.py.txt] preserve exact source bytes. Recover the producer
filenames by removing the `.txt` suffix. The package README and Slurm
submission script are represented by their original inventory hashes.

## Verification and preservation

The merge verified **25,920 of 25,920 expected episodes**, 1,440 per arm,
with zero missing episodes, runtime-flagged episodes, or failed acquisition
jobs. The observed Slurm partitions were `a30` for shards `00–07` and `l40s`
for shards `08–11`. All arms in each paired block ran within the same shard.
The launch manifest declares the requested partition. The observed placement
comes from the merge record joined to the completed shard receipts.

The full merged packet is preserved in the versioned W&B artifact
`ll7/robot_sf/paper-matrix-v2-guard-escape-eval-0.1.2:v0`, with W&B digest
`3de20dc11fb1cd00e87c5b66a808fa6c`. Read access to the project is required.
The following SHA-256 identifiers come from the campaign verification and
preservation receipts.

| Record | SHA-256 |
| --- | --- |
| Merged `SHA256SUMS` | `b2e34be3cb34890b50ac0a76378dfd51f7eb87d8ce49292c2cb39489a14abe5c` |
| `verification.json` | `fc1f42a180370ba161655b8d093df8b822dcf1e1261eecd0b145856c5f3c4e2d` |
| `effects.json` | `cc5103338dea3dd36441e1ebb1ae00b6fd4ee454feac28ff45528fa497988e03` |
| Merge record | `6edcf91e236f7c5ce2c613c6e923a21b41a425ac891c5f46570d2b69600c6872` |
| W&B independent readback receipt | `0462e5158fce272b3ed029b293850929957a5028a136e2099d1e30b300f8be9b` |

[g19]: https://github.com/ll7/robot_sf_ll7/issues/10534
[g16]: https://github.com/ll7/robot_sf_ll7/issues/10535
[treatment]: https://github.com/ll7/robot_sf_ll7/pull/10548
[guard-ablation.patch.gz]: guard-ablation.patch.gz
[SHA256SUMS]: package.SHA256SUMS
[manifest.json.txt]: manifest.json.txt
[PREREGISTRATION.md]: PREREGISTRATION.md
[groups.yaml]: groups.yaml
[campaign.py.txt]: campaign.py.txt
[merge_verify.py.txt]: merge_verify.py.txt
[analysis.py.txt]: analysis.py.txt
[upload_wandb.py.txt]: upload_wandb.py.txt
