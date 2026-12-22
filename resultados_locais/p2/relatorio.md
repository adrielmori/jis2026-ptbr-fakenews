# Revisão do P2 — revisores D e E

**Concluída.** 320 de 320 combinações pipeline × corpus concluídas.

## Protocolo

O P2 original retreinou os modelos nas nove fontes, com hiperparâmetros escolhidos em P1. Em P1, o corpus posteriormente reservado em P2 tinha exemplos nas partições usadas para seleção. No P2 revisado, cada corpus inteiro fica reservado desde o início. Nas nove fontes, GroupKFold com três divisões mantém cada corpus inteiro em treino ou validação em cada divisão interna. A seleção maximiza a média do macro-F1 das três validações. Empates seguem a ordem de ParameterGrid. O pipeline selecionado é reajustado nas nove fontes completas e aplicado uma vez ao corpus-alvo.

A revisão usa os mesmos dez corpora, 41.873 itens, quatro encoders, oito classificadores e grades do notebook `codes/01-ml-approach.ipynb`. O StandardScaler é reajustado somente com os dados de treino de cada divisão em que o pipeline original o usa. Os embeddings são congelados. O seed dos estimadores é 42. O GroupKFold é determinístico e usa grupos sem embaralhamento. A diferença de protocolo inclui a validação por corpus no lugar da validação estratificada por itens de P1.

GradientBoosting reaproveita os estágios 100 e 200 da mesma trajetória. Para RandomForest, cada profundidade usa os mesmos 200 primeiros estimadores ao expandir para 500. O RBF-SVM usa libsvm com o kernel calculado em float64 na GPU e armazena a matriz temporariamente em disco quando falta memória física. A fórmula corresponde ao P2 original. Diferenças numéricas próximas à fronteira podem afetar predições individuais.

## Execução e auditoria

Comandos executados a partir da raiz, usando Python 3.12 e as dependências de `extension/requirements.txt`.

```powershell
python resultados_locais/p2/iniciar_p2.py --mode cpu --jobs 8 --svc-backend gpu
python resultados_locais/p2/iniciar_p2.py --mode svc --svc-backend gpu
python resultados_locais/p2/consolidar.py --cache 1af8a2263ef9e680
```

Os dois primeiros comandos podem rodar em paralelo, trabalham em conjuntos disjuntos e retomam os checkpoints da versão identificada no diretório `cache/`. Os manifestos registram as versões, configurações e hashes dos scripts e das entradas. `divisoes.csv` lista cada grupo e tamanho. `busca_interna.csv` contém a pontuação de cada candidato e divisão concluída. `predicoes_revisadas.parquet` permite conferir as métricas. Os IDs, partições, rótulos e contagens dos testes são confrontados com as predições originais.

## Sobreposição entre fontes

| checagem            |   itens |   itens_em_grupo_compartilhado |   grupos_compartilhados |   grupos_com_rotulos_distintos |
|:--------------------|--------:|-------------------------------:|------------------------:|-------------------------------:|
| bertimbau_base      |   41873 |                             32 |                      16 |                             15 |
| bertimbau_large     |   41873 |                             32 |                      16 |                             15 |
| albertina_ptbr_100m |   41873 |                             32 |                      16 |                             15 |
| albertina_ptbr_900m |   41873 |                             32 |                      16 |                             15 |
| id_completo         |   41873 |                              0 |                       0 |                              0 |

A comparação de IDs completos cobre todos os itens embutidos. A maioria dos IDs é identificada pelo corpus de origem, portanto a ausência de IDs compartilhados não exclui duplicatas de conteúdo. A comparação dos vetores usa igualdade bit a bit. Vetores idênticos podem resultar de entradas iguais ou do mesmo prefixo tokenizado e truncado. A ausência de igualdade não exclui textos semelhantes, republicações ou versões com diferenças de pré-processamento. Os resultados por par e os IDs envolvidos estão em `sobreposicao_pares.csv` e `sobreposicao_itens.csv`. A revisão preserva os itens originais para manter a comparação pareada.

A cópia de trabalho disponibiliza metadados e embeddings. A checagem por texto integral fica em aberto. Se o Parquet original estiver disponível, a opção `--text-parquet` verifica igualdade textual normalizada com a cobertura registrada por corpus.

## Comparação

Δ = revisado − original. As métricas são as do P2 original. Cada coluna mostra original, revisado e Δ. A média por corpus atribui o mesmo peso a cada pipeline. O agregado atribui o mesmo peso a cada combinação corpus × pipeline. No relatório parcial, ambos os lados são restritos aos mesmos pares concluídos. As contagens de suporte são descritivas e aparecem nos CSVs junto com os tamanhos de treino e teste.

| held_out_dataset   |   Combinações | macro_f1                  | accuracy                  |
|:-------------------|--------------:|:--------------------------|:--------------------------|
| CENTRALFATOS       |            32 | 0.4508 / 0.4501 / -0.0007 | 0.8092 / 0.8077 / -0.0016 |
| COVID19BR          |            32 | 0.4044 / 0.4033 / -0.0011 | 0.4391 / 0.4394 / 0.0003  |
| FACTCKBR           |            32 | 0.5435 / 0.5410 / -0.0025 | 0.7945 / 0.7832 / -0.0113 |
| FAKEBR             |            32 | 0.5231 / 0.5253 / 0.0022  | 0.5707 / 0.5735 / 0.0029  |
| FAKETRUEBR         |            32 | 0.3138 / 0.3131 / -0.0007 | 0.3535 / 0.3552 / 0.0017  |
| FCN                |            32 | 0.7253 / 0.7234 / -0.0019 | 0.7520 / 0.7493 / -0.0027 |
| FNEWSSET           |            32 | 0.2527 / 0.2595 / 0.0068  | 0.2727 / 0.2767 / 0.0040  |
| FRECOGNA           |            32 | 0.3698 / 0.3743 / 0.0044  | 0.4548 / 0.4559 / 0.0011  |
| MUMINPT            |            32 | 0.3535 / 0.3497 / -0.0038 | 0.4740 / 0.4652 / -0.0088 |
| TRE300             |            32 | 0.5444 / 0.5447 / 0.0003  | 0.5606 / 0.5598 / -0.0008 |
| AGREGADO           |           320 | 0.4481 / 0.4484 / 0.0003  | 0.5481 / 0.5466 / -0.0015 |

| held_out_dataset   |   Combinações | precision_fake            | recall_fake               | f1_fake                   |
|:-------------------|--------------:|:--------------------------|:--------------------------|:--------------------------|
| CENTRALFATOS       |            32 | 0.9971 / 0.9970 / -0.0000 | 0.8110 / 0.8095 / -0.0015 | 0.8917 / 0.8906 / -0.0011 |
| COVID19BR          |            32 | 0.3921 / 0.3920 / -0.0001 | 0.8833 / 0.8802 / -0.0031 | 0.5424 / 0.5413 / -0.0011 |
| FACTCKBR           |            32 | 0.8943 / 0.8945 / 0.0003  | 0.8689 / 0.8542 / -0.0148 | 0.8774 / 0.8692 / -0.0082 |
| FAKEBR             |            32 | 0.5478 / 0.5491 / 0.0013  | 0.8490 / 0.8576 / 0.0086  | 0.6630 / 0.6670 / 0.0040  |
| FAKETRUEBR         |            32 | 0.3882 / 0.3931 / 0.0048  | 0.5648 / 0.5816 / 0.0167  | 0.4573 / 0.4670 / 0.0097  |
| FCN                |            32 | 0.7074 / 0.7055 / -0.0020 | 0.9294 / 0.9223 / -0.0071 | 0.7965 / 0.7930 / -0.0036 |
| FNEWSSET           |            32 | 0.2937 / 0.2980 / 0.0043  | 0.3799 / 0.3739 / -0.0060 | 0.3276 / 0.3283 / 0.0006  |
| FRECOGNA           |            32 | 0.4912 / 0.4915 / 0.0003  | 0.6350 / 0.6229 / -0.0121 | 0.4816 / 0.4776 / -0.0041 |
| MUMINPT            |            32 | 0.9632 / 0.9634 / 0.0002  | 0.4675 / 0.4576 / -0.0099 | 0.6085 / 0.5999 / -0.0086 |
| TRE300             |            32 | 0.5492 / 0.5478 / -0.0014 | 0.7156 / 0.7122 / -0.0034 | 0.6161 / 0.6150 / -0.0012 |
| AGREGADO           |           320 | 0.6224 / 0.6232 / 0.0008  | 0.7105 / 0.7072 / -0.0033 | 0.6262 / 0.6249 / -0.0013 |

| held_out_dataset   |   Combinações | precision_real            | recall_real               | f1_real                   |
|:-------------------|--------------:|:--------------------------|:--------------------------|:--------------------------|
| CENTRALFATOS       |            32 | 0.0051 / 0.0049 / -0.0002 | 0.2748 / 0.2665 / -0.0083 | 0.0099 / 0.0095 / -0.0004 |
| COVID19BR          |            32 | 0.7420 / 0.7425 / 0.0005  | 0.1700 / 0.1724 / 0.0024  | 0.2664 / 0.2654 / -0.0011 |
| FACTCKBR           |            32 | 0.2408 / 0.2349 / -0.0059 | 0.2159 / 0.2315 / 0.0156  | 0.2096 / 0.2128 / 0.0032  |
| FAKEBR             |            32 | 0.6699 / 0.6789 / 0.0090  | 0.2923 / 0.2895 / -0.0029 | 0.3832 / 0.3835 / 0.0003  |
| FAKETRUEBR         |            32 | 0.2332 / 0.2262 / -0.0071 | 0.1422 / 0.1289 / -0.0133 | 0.1704 / 0.1592 / -0.0112 |
| FCN                |            32 | 0.8493 / 0.8415 / -0.0078 | 0.5704 / 0.5723 / 0.0019  | 0.6540 / 0.6538 / -0.0002 |
| FNEWSSET           |            32 | 0.2042 / 0.2114 / 0.0072  | 0.1655 / 0.1796 / 0.0141  | 0.1778 / 0.1908 / 0.0130  |
| FRECOGNA           |            32 | 0.3777 / 0.3811 / 0.0035  | 0.2745 / 0.2888 / 0.0143  | 0.2580 / 0.2710 / 0.0129  |
| MUMINPT            |            32 | 0.0558 / 0.0571 / 0.0013  | 0.6072 / 0.6216 / 0.0144  | 0.0985 / 0.0995 / 0.0010  |
| TRE300             |            32 | 0.5912 / 0.5910 / -0.0002 | 0.4097 / 0.4114 / 0.0016  | 0.4727 / 0.4745 / 0.0019  |
| AGREGADO           |           320 | 0.3969 / 0.3969 / 0.0000  | 0.3123 / 0.3162 / 0.0040  | 0.2701 / 0.2720 / 0.0019  |

[Macro-F1 por corpus](figuras/macro_f1_por_corpus.pdf) · [Acurácia por corpus](figuras/accuracy_por_corpus.pdf) · [Diferença por pipeline e corpus](figuras/delta_macro_f1_por_pipeline.pdf)

## Conclusões e limitações

- **Queda em transferência.** A média por corpus e pipeline de P1 foi 0.6725. O P2 original chegou a 0.4481 e o revisado a 0.4484. A queda P1–P2 persiste com a seleção agrupada, com diferença de +0.2240 pontos na escala 0–1. Os maiores desvios entre versões do P2 ocorreram em MUMINPT (-0.0038) e FNEWSSET (+0.0068).
- **Referências de desempenho.** O número de combinações abaixo de 0,50 foi 207 no P2 original e 208 no revisado. Esse valor é apenas descritivo. Abaixo da regra constante da classe majoritária do corpus ficaram 130 e 132 combinações, respectivamente.
- **Ranking.** O melhor pipeline por média de macro-F1 permaneceu albertina_ptbr_100m + knn (0.5099) para albertina_ptbr_100m + knn (0.5143). A seleção alterou os hiperparâmetros em 209/320 combinações.
- **Ordenação dos encoders e relação com P1.** No P2 original, a média dos encoders variou de 0.4439 a 0.4536. No revisado, variou de 0.4411 a 0.4553, com a ordem albertina_ptbr_100m, bertimbau_large, bertimbau_base, albertina_ptbr_900m. A correlação de postos dos pipelines com P1 foi 0.136 no P2 original e 0.112 no revisado.

Testes de Friedman com o corpus como unidade, acompanhados dos testes pós-hoc de Wilcoxon com correção de Holm nos CSVs `estatistica_*`.

| scenario      |   n_models |   n_units |   alpha |   statistic |   p_value |   kendall_w | significant   |
|:--------------|-----------:|----------:|--------:|------------:|----------:|------------:|:--------------|
| lodo_original |         32 |        10 |    0.05 |     31.6864 |  0.432044 |   0.102214  | False         |
| lodo_revisado |         32 |        10 |    0.05 |     30.9409 |  0.469193 |   0.0998094 | False         |

A inferência usa dez corpora de teste. O desempenho pode refletir mudanças de domínio, rótulos e prevalências, além da seleção de hiperparâmetros. Esta revisão cobre P2 com as fontes de treino completas. O P2 balanceado por volume, a calibração, a triagem e os erros de alta confiança dependem de experimentos adicionais com o novo protocolo. As conclusões específicas desses experimentos ficam em aberto.
