# Pedestrian prediction data and model card · 2026-12-17

**Historical development evidence.** For the 17 campaigns use [v3](predictor_v0_2_0_world_v3_h20.md).
At this revision Prediction Planner and Predictive CEM used the same
two-second checkpoint. The [dated protocol](../../benchmarks/campaign_v0_2_0_analysis.md#corrected-world-predictor-protocol-2026-12-17)
records the earlier failed eight-step gate and the subsequent choice of collection method.
This build does not provide a navigation ranking.

## Identity

| Input or output | Pin |
|---|---|
| Model | `predictive_v0_2_0_world_v2_h20` |
| Checkpoint bytes | 5,014,905 |
| Checkpoint SHA-256 | `35243d4f18e2835de12c58e8d30cd8dbea52e0539abf7d84f09a04bf77d6b63a` |
| Training source | `48de0c93b7576398ff8cd0c46cc68f725a7dd974` |
| Corrected world commit | `7a6d98b022cfa3385935ab341604abf05c57a424` |
| Resolved world SHA-256 | `186a2fbcf0113d1c9922c00babecc4274a3bf8178db0cb7d501ca044de056782` |
| [Recipe](predictor_v0_2_0_world_v2_h20.yaml) SHA-256 | `143255aa0103047f0635c38ef6ef4d2e4297241695d5a39c8546cc80815c046c` |
| uv.lock SHA-256 | `804df1edee1a27774ff5040b34f88d3de1fc84c11d42e6b4de4771dc62a021fe` |
| Private split checksum manifest SHA-256 | `3faab3ff96aa4d9015890c78a9c3d392d31b8f10fdacc9a3a7c72d17f4e2a903` |

The [model registry](../../../model/registry.yaml) links to the checkpoint. Resolve it through
`resolve_model_path` and check its size and digest before use. Both planners loaded
the pinned bytes and consumed twenty steps. The residual head uses a 0.1 s grid.
Validation loss selected epoch 47. Training stopped at epoch 67 after twenty
epochs without improvement.

## Collection and limitations

The comparison inventory supplies 57 main and 68 wave-2 scenes. Each scene appears
in every role. Wave 2 is held out by seed only. Norm scenes are excluded. The real
episode runner uses the campaign's ORCA preset, gap response and native command
conversion. A single logged training master assigns disjoint training, validation and
test starts. Development uses 1151–1200. Each scene and split contains equal counts
of Goal and ORCA episodes. The journal check compares every episode identity and
driver with the private manifests. Only counts and hashes are published here.

At each step the four inputs per perceived pedestrian are relative position and velocity
in robot coordinates. Range is 10 m with static and dynamic occlusion. Collection has
no lost-track memory. Evaluation retains the configured 0.5 s memory. The collector
has 24 slots and the deployed profiles use 16. Future simulator positions for the
same identity, including later occlusions, supply masked labels only. No robot motion
fields enter the network. The labels depend on simulated behaviour and the two
collection policies.

Each cell below gives episodes / valid windows / windows with a valid endpoint.
A window counts for ADE if any future target is valid. FDE needs a target at 2.0 s.
Both methods use identical masks.

| Split | Main Goal | Main ORCA | Wave 2 Goal | Wave 2 ORCA | Total |
|---|---:|---:|---:|---:|---:|
| Train | 1,425 / 143,902 / 142,185 | 1,425 / 181,398 / 179,618 | 1,700 / 83,718 / 83,718 | 1,700 / 189,749 / 189,749 | 6,250 / 598,767 / 595,270 |
| Validation | 228 / 22,658 / 22,413 | 228 / 29,389 / 29,074 | 272 / 13,950 / 13,950 | 272 / 30,118 / 30,118 | 1,000 / 96,115 / 95,555 |
| Test | 570 / 59,894 / 59,154 | 570 / 73,709 / 73,010 | 680 / 33,517 / 33,517 | 680 / 83,010 / 83,010 | 2,500 / 250,130 / 248,691 |
| Development | 1,425 / 142,680 / 140,826 | 1,425 / 180,031 / 178,033 | 1,700 / 85,087 / 85,087 | 1,700 / 196,624 / 196,624 | 6,250 / 604,422 / 600,570 |

## Robot speed

Each `robot_motion` row contains pre-step x, y and heading, post-step x and y, the
signed forward command and executed speed. Divide the Euclidean displacement in
metres by 0.1 s for every step, including the last. Percentiles weight steps equally
across the four splits. The runner binds both drivers to the reset plant. Its forward
limit is 1.67 m/s except for `francis2023_pedestrian_overtaking` at 0.70 m/s.

| Source or driver | Steps | 5th (m/s) | Median (m/s) | 95th (m/s) |
|---|---:|---:|---:|---:|
| Goal | 1,036,171 | 0.550000 | 1.669625 | 1.670000 |
| ORCA | 1,460,737 | 0.036933 | 1.652052 | 1.670000 |
| Main | 1,280,988 | 0.350000 | 1.664579 | 1.670000 |
| Wave 2 | 1,215,920 | 0.096246 | 1.668239 | 1.670000 |
| Main / Goal | 575,975 | 0.695345 | 1.664974 | 1.670000 |
| Main / ORCA | 705,013 | 0.110651 | 1.664175 | 1.670000 |
| Wave 2 / Goal | 460,196 | 0.450000 | 1.669973 | 1.670000 |
| Wave 2 / ORCA | 755,724 | 0.000000 | 1.506904 | 1.670000 |

## Paired errors

ADE averages Euclidean error over all valid target points, FDE over valid endpoints.
All errors are in metres, lower is better. Δ is model minus constant velocity (CV).
Each group names the corresponding row of the test or development evaluation
stored in the model metadata. Source-by-driver intersections are descriptive.
The five prespecified groups on each set passed both the strict comparison and
the +0.001 m engineering tolerance. The latter establishes no equivalence.
The navigation references at this revision retained eight steps. The subsequent
v3 comparison uses a matched two-second horizon.

| Set / group | Valid windows ADE / FDE | Points ADE / FDE | CV ADE | Model ADE | Δ ADE | CV FDE | Model FDE | Δ FDE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test / overall | 250,130 / 248,691 | 8,323,881 / 412,044 | 0.111395556 | 0.080875162 | -0.030520394 | 0.282737611 | 0.195830281 | -0.086907330 |
| test / source=main | 133,603 / 132,164 | 5,744,861 / 283,093 | 0.110987831 | 0.098676631 | -0.012311200 | 0.283894180 | 0.240313013 | -0.043581167 |
| test / source=wave_2 | 116,527 / 116,527 | 2,579,020 / 128,951 | 0.112303779 | 0.041221740 | -0.071082039 | 0.280198535 | 0.098174971 | -0.182023563 |
| test / driver=goal | 93,411 / 92,671 | 3,068,363 / 151,672 | 0.122161696 | 0.075800053 | -0.046361643 | 0.311307326 | 0.182778174 | -0.128529152 |
| test / driver=orca | 156,719 / 156,020 | 5,255,518 / 260,372 | 0.105109891 | 0.083838196 | -0.021271696 | 0.266095170 | 0.203433400 | -0.062661770 |
| test / source=main,driver=goal | 59,894 / 59,154 | 2,334,643 / 114,986 | 0.106261716 | 0.085455118 | -0.020806599 | 0.273698298 | 0.207910707 | -0.065787591 |
| test / source=main,driver=orca | 73,709 / 73,010 | 3,410,218 / 168,107 | 0.114223340 | 0.107728110 | -0.006495230 | 0.290868212 | 0.262476346 | -0.028391866 |
| test / source=wave_2,driver=goal | 33,517 / 33,517 | 733,720 / 36,686 | 0.172754262 | 0.045078349 | -0.127675914 | 0.429186400 | 0.104004542 | -0.325181857 |
| test / source=wave_2,driver=orca | 83,010 / 83,010 | 1,845,300 / 92,265 | 0.088267726 | 0.039688293 | -0.048579433 | 0.220958641 | 0.095857043 | -0.125101598 |
| dev / overall | 604,422 / 600,570 | 20,525,252 / 1,016,066 | 0.115100157 | 0.083477637 | -0.031622520 | 0.291217506 | 0.201924013 | -0.089293493 |
| dev / source=main | 322,711 / 318,859 | 14,365,352 / 708,071 | 0.113008174 | 0.101284731 | -0.011723442 | 0.287779235 | 0.246209855 | -0.041569380 |
| dev / source=wave_2 | 281,711 / 281,711 | 6,159,900 / 307,995 | 0.119978819 | 0.041950148 | -0.078028671 | 0.299121984 | 0.100112228 | -0.199009756 |
| dev / driver=goal | 227,767 / 225,913 | 7,493,583 / 370,199 | 0.125152319 | 0.075730514 | -0.049421805 | 0.318513908 | 0.182348492 | -0.136165416 |
| dev / driver=orca | 376,655 / 374,657 | 13,031,669 / 645,867 | 0.109319875 | 0.087932454 | -0.021387421 | 0.275571714 | 0.213144339 | -0.062427375 |
| dev / source=main,driver=goal | 142,680 / 140,826 | 5,637,063 / 277,373 | 0.109721211 | 0.086989365 | -0.022731846 | 0.281777848 | 0.210939926 | -0.070837921 |
| dev / source=main,driver=orca | 180,031 / 178,033 | 8,728,289 / 430,698 | 0.115131020 | 0.110517226 | -0.004613795 | 0.291644177 | 0.268923975 | -0.022720202 |
| dev / source=wave_2,driver=goal | 85,087 / 85,087 | 1,856,520 / 92,826 | 0.172006716 | 0.041544589 | -0.130462127 | 0.428284782 | 0.096914541 | -0.331370240 |
| dev / source=wave_2,driver=orca | 196,624 / 196,624 | 4,303,380 / 215,169 | 0.097533477 | 0.042125109 | -0.055408368 | 0.243399897 | 0.101491741 | -0.141908156 |

## Reproduction

Use `scripts/training/predictor_v0_2_0_retrain.py` at the training source with
the recipe and locked dependencies above. The private run journal binds the
`split` and `dev-split` manifests, individual `collect` shards and one `merge`
per split. Use `train` once with its separate validation file, then `evaluate`
on test and development against CV. Check the original `gate` and the distinct
`release_check` on both sets. The private journals are required for an exact
replay of the episode assignments.
