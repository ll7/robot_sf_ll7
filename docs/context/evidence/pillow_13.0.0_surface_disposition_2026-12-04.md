# Pillow 13.0.0 surface-specific disposition evidence

The maintainer approved the exact Pillow 13.0.0 upgrade for the frozen `fast-pysf`
profile in PR #10499. The lockfile uses the PyPI index and the inventory target is
Linux x86_64 with CPython 3.13. [Maintainer ruling](https://github.com/ll7/robot_sf_ll7/pull/10499#issuecomment-7427558794)

The release metadata and both reviewed archives report `MIT-CMU` and
`Requires-Python: >=3.11`. The archive bytes match the SHA-256 values in
`fast-pysf/uv.lock` and the PyPI release record. [PyPI release metadata](https://pypi.org/pypi/Pillow/13.0.0/json)

| Reviewed archive | SHA-256 |
| --- | --- |
| `pillow-13.0.0.tar.gz` | `cdcd1ba258178f7356d74170c9a81ba4eab6a5d55748bc402a5a2a6fe6be3510` |
| `pillow-13.0.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `5f56499c1a74d2b862beb0c33b8016f99d095858455df9d21583bbbc1c15b582` |

The sdist `LICENSE` matches the upstream notice at the commit tagged `13.0.0`.
The wheel's `pillow-13.0.0.dist-info/licenses/LICENSE` includes that notice and
additional notices, including the pinned libjpeg notice. [Pillow notice](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/LICENSE) · [libjpeg notice](https://github.com/python-pillow/Pillow/blob/293218ad059d994baf1777d882911bed6a49704a/wheels/dependency_licenses/LIBJPEG.txt)

The row permits `user_installed` and `not_distributed`. Bundled source, built
companions, mirroring, vendoring, container bundling, and unknown, unavailable,
or conflicting surfaces remain blocked. Changes to package version, expression,
index, reviewed artifacts, target, profile, or distribution surface require a new
disposition.
