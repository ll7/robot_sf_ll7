# Pedestrian forecast of the final 0.2.0 world · 2026-12-23

Prediction Planner and Predictive CEM use this two-second checkpoint. It repeats the training of
[predictive_v0_2_0_world_v2_h20](predictor_v0_2_0_world_v2_h20.md) with the same recipe, because the people, some scenes, the
goals and ORCA's drive changed afterward. That card describes inputs, labels and limits, which stay the same.

## Identity

| Input or output | Pin |
|---|---|
| Model | `predictive_v0_2_0_world_v3_h20` |
| Checkpoint bytes | 5,014,969 |
| Checkpoint SHA-256 | `dab201de9dec63e5fe8a20ee95a78b16bd878bd9787c365b7d9f3159f9f0db7e` |
| Training source | `1b5f074ecd1362c99d6c15e5599e76af46a75e25` |
| [Recipe](predictor_v0_2_0_world_v3_h20.yaml) SHA-256 | `49db9c6618d76dff8ac83814d6d3d44dd241b6e2d6fba5dcf72e059d1bea441a` |

## Collection

57 main and 68 footway scenes, each in every role: 6,250 episodes for training, 1,000 for validation,
2,500 for the test and 6,250 development episodes on starts 1151 to 1200. Goal seeking drives one half,
ORCA with the campaign's profile the other. ORCA may drive backward here, as in the comparison.
One logged master seed assigns disjoint starts to training, validation and test.

## Errors against constant velocity

Average (ADE) and final (FDE) displacement error in meters over two seconds, lower is better. A group
passes if the model is at most 0.001 m worse in both. All ten groups pass.

| Set / group | ADE, constant | ADE, model | Difference | FDE, constant | FDE, model | Difference |
|---|---:|---:|---:|---:|---:|---:|
| test / overall | 0.1141 | 0.0862 | -0.0279 | 0.2908 | 0.2086 | -0.0822 |
| test / source=main | 0.1114 | 0.0993 | -0.0121 | 0.2839 | 0.2406 | -0.0434 |
| test / source=wave_2 | 0.1217 | 0.0501 | -0.0716 | 0.3096 | 0.1216 | -0.1880 |
| test / driver=goal | 0.1157 | 0.0767 | -0.0390 | 0.2976 | 0.1859 | -0.1117 |
| test / driver=orca | 0.1131 | 0.0921 | -0.0210 | 0.2866 | 0.2225 | -0.0641 |
| dev / overall | 0.1152 | 0.0894 | -0.0258 | 0.2932 | 0.2160 | -0.0772 |
| dev / source=main | 0.1137 | 0.1037 | -0.0100 | 0.2896 | 0.2509 | -0.0387 |
| dev / source=wave_2 | 0.1193 | 0.0486 | -0.0707 | 0.3032 | 0.1183 | -0.1849 |
| dev / driver=goal | 0.1164 | 0.0772 | -0.0393 | 0.2990 | 0.1868 | -0.1122 |
| dev / driver=orca | 0.1144 | 0.0966 | -0.0178 | 0.2897 | 0.2332 | -0.0565 |

## Using the checkpoint

The [model registry](../../../model/registry.yaml) names the
[weights](https://github.com/ll7/robot_sf_ll7/releases/download/models-predictor-v0-2-0-world-v3-h20-2026-12-23/predictive_v0_2_0_world_v3_h20-predictive_model.pt) and companion `predictive_v0_2_0_world_v3_h20-metadata.json`.
Once the model release is available, the [campaign preflight](../../../docs/release/0.2.0/release_notes.md#running-and-reading-a-comparison)
can fetch and verify the weights. A registry entry alone does not establish availability.

For offline use, copy the exact file into the cache from the repository root.
Set `WEIGHTS` to the path of your copy. Stop if verification fails.

```bash
set -e
file=output/model_cache/predictive_v0_2_0_world_v3_h20/predictive_v0_2_0_world_v3_h20-predictive_model.pt
mkdir -p "$(dirname "$file")"
cp "$WEIGHTS" "$file"
test "$(wc -c < "$file")" -eq 5014969
echo "dab201de9dec63e5fe8a20ee95a78b16bd878bd9787c365b7d9f3159f9f0db7e  $file" | sha256sum -c -
export ROBOT_SF_DISABLE_MODEL_DOWNLOADS=1
```

Both learned profiles use these bytes. The paired `main_cvref` and `wave_2_cvref`
profiles require no checkpoint and keep the same 20 steps of 0.1 s.
The errors above measure pedestrian forecasts. They do not measure navigation success.
