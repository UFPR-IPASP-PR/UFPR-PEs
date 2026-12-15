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
