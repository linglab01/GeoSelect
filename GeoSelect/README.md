# GeoSelect

GeoSelect refines few-shot 3D point cloud segmentation predictions with hierarchical geometry-guided reasoning (HGGR) and uncertainty-guided semantic repair (GUSR). The experimental implementation uses a frozen TaylorSeg base predictor and an MM-FSS semantic expert.

## Repository contents

| Directory | Contents |
| --- | --- |
| `models/` | Point-level, regional and higher-order geometric refinement, plus the frozen GUSR decision and semantic adapter. |
| `tools/` | Evaluation, episode-bank construction and runtime helpers from the server source archive. |
| `configs/` | S3DIS and ScanNet v2 protocol reference files, environment metadata and recovered frozen HGGR configuration. |
| `reproduction/s3dis_historical/` | Archived paired-experiment runner and historical modules that differ from the server copies. Use the recorded hashes to select the appropriate source version. |
| `benchmarks/` | Archived efficiency and qualitative plotting scripts and the benchmark episode selection. The scripts expect the original run layout and separately prepared inputs. |

`SOURCE_SHA256.txt` records the checksums of the copied source files and the recovered HGGR configuration.

## Dependencies and data

1. Set up [TaylorSeg](https://github.com/changshuowang/TaylorSeg) and [MM-FSS](https://github.com/ZhaochongAn/Multimodality-3D-Few-Shot) using their upstream instructions. Install their point cloud operators and obtain the frozen checkpoints for the requested dataset and fold.
2. Obtain [S3DIS](https://cvg-data.inf.ethz.ch/s3dis/) and [ScanNet v2](https://github.com/ScanNet/ScanNet#scannet-data) through their dataset providers. Follow the upstream data-preparation instructions. The repository contains experiment definitions and source code. Data, processed point clouds, model weights and binary extensions are obtained separately under their respective terms.
3. The recorded S3DIS environment used Python 3.8.20, PyTorch 1.13.1+cu117, CUDA 11.7 and NumPy 1.24.4. Install PyTorch for the target CUDA environment and use `pip install -r requirements.txt` for the Python packages used directly by the copied GeoSelect code.
4. Use a local TaylorSeg working copy for full experiments. Merge the GeoSelect `models/` and `tools/` directories into that working copy so the runners can import TaylorSeg's `models`, `dataloaders`, `runs` and `utils` modules. Use MM-FSS from its own working copy.

## Experiment sources

| Setting | Source or reference |
| --- | --- |
| S3DIS 2-way 1-shot | `configs/s3dis_2way_1shot.json` and the historical HGGR/GUSR source. Exact replay also needs `run_official_paired_a2_a3_v1.py`, whose SHA-256 is in the protocol file. |
| S3DIS 2-way 5-shot | `reproduction/s3dis_historical/run_5shot_paired_confirmatory_v1.py` records the paired evaluation. It also needs the historical `build_5shot_official_style_v1.py` helper. The separate server path `tools/run_s3dis_2w5s_formal_v1.py` uses its own episode bank and protocol. |
| ScanNet v2 2-way 1-shot | `tools/run_scannet_hierarchical_formal9000_v1.py` for HGGR and `tools/run_scannet_a3_formal9000_v1.py` for GUSR. The runner expects the matching episode bank, checkpoints and prior-stage reference artifacts. |
| ScanNet v2 2-way 5-shot | `tools/build_scannet_2w5s_episode_bank_v1.py` and `tools/run_scannet_2w5s_formal_v1.py`. Use `configs/scannet_2way_5shot.json` to check the fold and configuration identities. |

The `s3dis_2way_*.json` and `scannet_2way_*.json` files summarize the archived protocols. Supply them as references when preparing inputs. The recovered `configs/frozen_multiscale_config.json` passes the canonical configuration hash check. Its serialized file hash differs from the original, so an exact-byte provenance check needs the original file. See `configs/frozen_config_provenance.json`.

Several archived runners use the original Linux server layout. Point their runtime arguments or path constants to local assets and retain the original version and protocol when comparing manuscript scores. Full dataset evaluations were not rerun while preparing this source snapshot.

## GUSR smoke test

From this repository root, with NumPy installed:

```python
from models.mmse_gusr import apply_frozen_gusr, frozen_gusr_gate

geometry = [0, 0, 0]
semantic = [1, 0, 1]
probabilities = [[0.34, 0.33, 0.33], [0.34, 0.33, 0.33], [0.99, 0.005, 0.005]]
logits = [[-8, 8, -8], [8, -8, -8], [-8, 8, -8]]
gate, _ = frozen_gusr_gate(geometry, semantic, probabilities, logits)
assert gate.tolist() == [True, False, False]
assert apply_frozen_gusr(geometry, semantic, gate).tolist() == [1, 0, 0]
```

## Attribution

GeoSelect uses [TaylorSeg](https://github.com/changshuowang/TaylorSeg) and [MM-FSS](https://github.com/ZhaochongAn/Multimodality-3D-Few-Shot) as external dependencies. See their repositories for citation information and applicable terms.
