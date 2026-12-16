<p align="center"> <img src="https://www.inf.ufpr.br/adsouza/assets/mosaico_UFPR_blur-anonimizado.jpg" alt="UFPR-PEs mosaic" width="100%"> </p>

# UFPR-PEs Dataset

**A Brazilian face recognition benchmark for demographic bias evaluation.**

UFPR-PEs is a face recognition benchmark built to evaluate demographic bias on the Brazilian population. Identities come from Brazilian elected politicians, with race/color and gender labels self-declared in official Tribunal Superior Eleitoral (TSE) registration records and organized according to Instituto Brasileiro de Geografia e Estatística (IBGE) categories. Query images are frames extracted from public video, so evaluation happens under uncontrolled capture conditions rather than on curated images. It has been introduced in our SIBGRAPI paper  [**PDF**](#).

The benchmark is the first to include the _parda_ category, which has no equivalent in international taxonomies despite covering roughly 45% of the Brazilian population.

> **Status:** under construction. The current version is described below; collection and processing of the remaining identities is ongoing.

## Highlights

- **Self-declared labels** from official electoral records, instead of automatic classifiers or third-party annotation.
- **First Brazilian population** represented in a face recognition bias benchmark.
- **Uncontrolled conditions**: 360p–720p video frames with H.264 compression.

## Current version

|||
|---|---|
|Query identities|5,103|
|Query images|547,519|
|Gallery images|70,861|
|Race/color labels|White, Black, Parda, Yellow, Indigenous|

Projected final scale: 20,000+ identities.

## Samples

Here are some examples from the dataset:

<p align="center">
  <img src="https://www.inf.ufpr.br/adsouza/assets/grid-politicians-full.png" alt="Grid mosaic" width="80%">
</p>

## Repository structure

This repository holds the code used to build and evaluate UFPR-PEs. Images, videos and frames are not stored here. They live in a separate dataset root (`BASE_V3` in `construction/common.py`).

```
construction/          dataset construction
  common.py            shared paths, thresholds and checkpoint helpers
  pipeline_v2.py       entry point: gallery, download, verify, orchestrate, report
  search_videos.py     phase 1, round 1: YouTube search per politician
  search_videos_v2.py  phase 1, round 2: politicians without videos and the 2020 catalog
  download.py          phase 2: 30 s video windows through the proxy pool
  verify.py            phase 3: face verification against the TSE portrait (ArcFace R100)
  build_catalog_2020.py, extract_photos_2020.py, fill_urls_2020.py
                       extension of the catalog with candidates elected in 2020
  create_v1.py, trim_v1_frames.py, gallery_v1.py, build_v1full_manifest.py, add_v2_landmarks.py
                       assembly of the v1 release (manifests, frame budget, gallery)
  blur_faces.py, blur_faces_v2.py, qr_pass.py
                       anonymization: blur of non-target faces, on-screen text and QR codes
  frame_validator/     web tool for the manual validation of frames
  auxiliary/           v1 manifests (dataset_v1_manifest*.csv) read by the scripts above
analysis/v1_evaluate/  query lists and crops for the benchmark
model-benchmark/       embedding extraction (embed.py), bias evaluation (evaluate.py),
                       one wrapper per face recognition model, group difference analysis
attributes/            per-image attributes: CLIB-FIQA quality (FIQA/) and skin tone ITA (ITA/)
anonymization/         politician metadata without direct identifiers, and data dictionary
release/, hf_export/   packaging of the release and upload to Hugging Face
mosaic/                scripts for the sample mosaic shown above
face_detection/, face_selection/, face_blurring/
                       third-party detection, recognition and blur tools used by the pipeline
infra/                 proxy and VPN pool setup (credentials are not versioned)
docs/                  run commands
```

Run state is not versioned: `checkpoints/` (progress of each phase), `embeddings/` (gallery embeddings) and `legacy/` (state from the first collection).

## How to obtain the Dataset

The UFPR-PEs dataset is released for academic research only and is free to researchers from educational or research institutes for **non-commercial purposes**.

Please click [**Here**](https://github.com/UFPR-IPASP-PR/UFPR-PEs/blob/main/license-agreement.md) for more info about obtaining the dataset.

## Citation

If you use the UFPR-PEs dataset in your research, please cite our paper:

```bibtex
@INPROCEEDINGS{11799112,
  author={Diano, Alexandre and Biesseck, Bernardo and Polo, Gabriel and Gregorio, Vinicius and Lopes, Laura and Addan, Diego and Menotti, David},
  booktitle={2026 39th SIBGRAPI Conference on Graphics, Patterns and Images (SIBGRAPI)}, 
  title={UFPR-PEs: A Brazilian Face Recognition Benchmark with Self-Declared Race/Color Labels}, 
  year={2026},
  volume={},
  number={},
  pages={1-6},
  keywords={Faces;Modeling;Videos;Labeling;Face recognition;Color;Printing;Visualization;Conferences;Ranking (statistics)},
  doi={10.1109/SIBGRAPI72550.2026.11799112}}
```

Additionally, consider showing your support by starring this repository.

## Contact

Please contact Prof. David Menotti ([menotti@inf.ufpr.br](mailto:menotti@inf.ufpr.br)) or Alexandre Diano ([adsouza@inf.ufpr.br](mailto:adsouza@inf.ufpr.br)) with questions or comments.
