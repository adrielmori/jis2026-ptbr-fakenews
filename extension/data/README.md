# Corpus metadata and sources

`corpus_metadata.parquet` contains item IDs, corpus names, labels and counts of whitespace-delimited tokens in the URL-free texts. `splits/` contains the item IDs, corpus names and labels for the original train, validation and test splits. The precomputed embeddings and encoder metadata are in `codes/results/embeddings/` and use the same IDs. The JIS reproduction scripts use these inputs directly.

For retrieval of the original texts, the source references below follow Section 3.2 and the bibliography of the manuscript. The [dataset construction notebook](../../codes/00-dataset-create.ipynb) documents the formats and label mappings used by the original benchmark. It expects locally acquired and prepared inputs. The [original benchmark](https://github.com/adrielmori/wics-csbd2026) provides provenance for that first-stage workflow.

| Corpus | Original source |
| --- | --- |
| BOATOSBR | Cantarino (2024), *Criação de um corpus português para auxiliar a identificação de notícias verdadeiras e falsas*, Universidade Federal de Uberlândia |
| CENTRALFATOS | Marques et al. (2022), [A Comprehensive Dataset of Brazilian Fact-Checking Stories](https://doi.org/10.5753/jidm.2022.2354) |
| COVID19BR | Martins et al. (2021), [Covid19.Br: A Dataset of Misinformation About COVID-19 in Brazilian Portuguese WhatsApp Messages](https://doi.org/10.5753/dsw.2021.17422) |
| FACTCKBR | Moreno and Bressan (2019), [FACTCK.BR: A New Dataset to Study Fake News](https://doi.org/10.1145/3323503.3361698) |
| FAKEBR | Monteiro et al. (2018), *Contributions to the Study of Fake News in Portuguese: New Corpus and Automatic Detection Results* |
| FAKETRUEBR | Chavarro et al. (2023), [FakeTrueBr: um corpus brasileiro de notícias falsas](https://doi.org/10.5753/erbd.2023.229495) |
| FCN | Santos (2022), *Detecção automática de notícias falsas em português*, Universidade de São Paulo |
| FNEWSSET | da Silva et al. (2020), *FakeNewsSetGen: A Process to Build Datasets That Support Comparison Among Fake News Detection Methods* |
| FRECOGNA | Garcia, Afonso and Papa (2022), *FakeRecogna: A New Brazilian Corpus for Fake News Detection* |
| MUMINPT | Nielsen and McConville (2022), [MuMiN: A Large-Scale Multilingual Multimodal Fact-Checked Misinformation Social Network Dataset](https://doi.org/10.1145/3477495.3531744) |
| TRE300 | Gôlo et al. (2024), [On the Use of Large Language Models to Detect Brazilian Politics Fake News](https://doi.org/10.5753/eniac.2024.245119) |
