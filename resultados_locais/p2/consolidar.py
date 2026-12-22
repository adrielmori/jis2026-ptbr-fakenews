"""Rebuild the local audit and comparison from completed nested P2 checkpoints."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time
import unicodedata

from executar_p2 import HERE, ROOT, embeddings, published_grids, splits, write_parquet

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import ParameterGrid

from common import binary_metrics, friedman_wilcoxon_holm, load_best_params, load_config, rpath

KEY = ["encoder", "classifier", "held_out_dataset"]
METRICS = ["macro_f1", "accuracy", "precision_fake", "recall_fake", "f1_fake",
           "precision_real", "recall_real", "f1_real", "support_fake", "support_real"]
FIG = HERE / "figuras"


def cross_corpus(frame, key, check):
    collisions = frame[frame.groupby(key).dataset_id.transform("nunique") > 1]
    pairs = []
    for left, right in combinations(sorted(frame.dataset_id.unique()), 2):
        a = frame.loc[frame.dataset_id == left, key]
        b = frame.loc[frame.dataset_id == right, key]
        shared = set(a) & set(b)
        pairs.append({"checagem": check, "corpus_a": left, "corpus_b": right,
                      "chaves_em_comum": len(shared), "itens_a": a.isin(shared).sum(),
                      "itens_b": b.isin(shared).sum()})
    return pd.DataFrame(pairs), collisions.assign(checagem=check).rename(columns={key: "chave"})


def audit_inputs(cfg, text_path):
    reference = None
    pairs, collisions, fold_rows, counts = [], [], [], []
    for encoder in cfg["encoders"]:
        data = embeddings(encoder)
        meta = data.meta
        if reference is None:
            reference = meta.copy()
            if meta.duplicated(["dataset_id", "idx"]).any():
                raise ValueError("Repeated ID within corpus")
            ids = meta[["dataset_id", "idx"]].assign(chave=meta.idx.astype(str))
            checks, entries = cross_corpus(ids, "chave", "id_completo")
            pairs.append(checks)
            collisions.append(entries)
            for target in cfg["datasets"]:
                train, test, inner = splits(data, cfg["datasets"], target)
                seen_validation = []
                for fold, (fit, valid) in enumerate(inner, 1):
                    assert len(np.intersect1d(fit, valid)) == 0
                    assert len(np.intersect1d(np.r_[fit, valid], test)) == 0
                    assert np.array_equal(np.sort(np.r_[fit, valid]), train)
                    seen_validation.extend(valid)
                    for role, indexes in [("treino_interno", fit), ("validacao_interna", valid),
                                          ("teste_externo", test)]:
                        for corpus, n in meta.iloc[indexes].dataset_id.value_counts().items():
                            fold_rows.append({"alvo": target, "fold": fold, "papel": role,
                                              "corpus": corpus, "n": n})
                assert np.array_equal(np.sort(seen_validation), train)
        else:
            pd.testing.assert_frame_equal(reference, meta)
        # Bit-exact equality checks the published representation, including truncation.
        keys = [sha256(row).hexdigest() for row in data.X]
        checks, entries = cross_corpus(meta[["dataset_id", "idx"]].assign(chave=keys), "chave", encoder)
        pairs.append(checks)
        collisions.append(entries)
        counts.append({"checagem": encoder, "itens": len(meta), "itens_em_grupo_compartilhado": len(entries),
                       "grupos_compartilhados": entries.chave.nunique()})
    counts.append({"checagem": "id_completo", "itens": len(reference),
                   "itens_em_grupo_compartilhado": len(collisions[0]),
                   "grupos_compartilhados": collisions[0].chave.nunique()})
    if text_path:
        text = pd.read_parquet(text_path, columns=["idx", "dataset_id", "text_no_url"])
        available = reference[["dataset_id", "idx"]].merge(
            text, on=["dataset_id", "idx"], validate="one_to_one"
        ).dropna(subset=["text_no_url"])
        norm = available.pop("text_no_url").map(
            lambda value: " ".join(unicodedata.normalize("NFKC", value).casefold().split()))
        available["chave"] = norm.map(lambda value: sha256(value.encode("utf-8")).hexdigest() if value else None)
        available = available.dropna(subset=["chave"])
        pd.concat([reference.dataset_id.value_counts().rename("total"),
                   available.dataset_id.value_counts().rename("com_texto")], axis=1).fillna(0).to_csv(
                       HERE / "cobertura_textos.csv")
        checks, entries = cross_corpus(available, "chave", "texto_normalizado")
        pairs.append(checks)
        collisions.append(entries)
        counts.append({"checagem": "texto_normalizado", "itens": len(available),
                       "itens_em_grupo_compartilhado": len(entries),
                       "grupos_compartilhados": entries.chave.nunique()})
    pd.concat(pairs, ignore_index=True).to_csv(HERE / "sobreposicao_pares.csv", index=False)
    items = pd.concat(collisions, ignore_index=True)
    items.to_csv(HERE / "sobreposicao_itens.csv", index=False)
    labeled = items.merge(reference[["idx", "dataset_id", "label_id"]], on=["idx", "dataset_id"],
                          how="left", validate="many_to_one")
    labeled.to_csv(HERE / "sobreposicao_rotulos.csv", index=False)
    conflicts = labeled.groupby(["checagem", "chave"]).label_id.nunique().gt(1).groupby(level=0).sum()
    for row in counts:
        row["grupos_com_rotulos_distintos"] = int(conflicts.get(row["checagem"], 0))
    pd.DataFrame(counts).to_csv(HERE / "sobreposicao_resumo.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(HERE / "divisoes.csv", index=False)
    embeddings.cache_clear()


def consolidate(cfg, cache):
    original = pd.read_csv(rpath(cfg, "out_results") / "lodo/lodo_raw.csv")
    assert len(original) == len(cfg["encoders"]) * len(cfg["classifiers"]) * len(cfg["datasets"])
    assert not original.duplicated(KEY).any()
    files = sorted(cache.glob("*__pred.parquet"))
    if not files:
        report(cfg, original, pd.DataFrame(), pd.DataFrame(), cache)
        return 0
    revised_pred = pd.concat((pd.read_parquet(file) for file in files), ignore_index=True)
    original_pred = pd.read_parquet(rpath(cfg, "out_results") / "predictions/lodo_predictions.parquet",
                                    columns=KEY + ["idx", "split", "true_label_id"])
    index_keys = KEY + ["idx"]
    if revised_pred.duplicated(index_keys).any():
        raise ValueError("Duplicate predictions in revised P2")
    match = revised_pred[index_keys + ["true_label_id", "split"]].merge(
        original_pred, on=index_keys, how="left", validate="one_to_one", suffixes=("", "_original")
    )
    assert match.true_label_id.eq(match.true_label_id_original).all()
    assert match.split.eq(match.split_original).all()
    bp = load_best_params(cfg)
    cv_records, selected = [], []
    grids = published_grids()
    for identity, rows in revised_pred.groupby(KEY):
        encoder, classifier, target = identity
        key = "__".join(identity)
        candidates = list(ParameterGrid(grids[classifier]))
        all_scores = pd.concat([pd.read_parquet(cache / f"{key}__cv{i}.parquet") for i in (1, 2, 3)])
        assert len(all_scores) == 3 * len(candidates) and not all_scores.duplicated(["fold", "candidate"]).any()
        mean = all_scores.groupby("candidate").macro_f1.mean()
        winner = int(mean.idxmax())
        assert rows.candidate.eq(winner).all() and rows.params.eq(json.dumps(candidates[winner], sort_keys=True)).all()
        all_scores["params"] = all_scores.candidate.map(lambda i: json.dumps(candidates[i], sort_keys=True))
        for column, value in zip(KEY, identity):
            all_scores[column] = value
        cv_records.append(all_scores)
        selected.append(dict(zip(KEY, identity)) | binary_metrics(rows.true_label_id, rows.pred_label_id) | {
            "n_train": int(rows.n_train.iloc[0]), "n_test": len(rows),
            "cv_macro_f1": mean.loc[winner], "params": rows.params.iloc[0],
            "params_originais": json.dumps(bp[encoder, classifier], sort_keys=True),
            "backend": rows.backend.iloc[0],
        })
    write_parquet(revised_pred, HERE / "predicoes_revisadas.parquet")
    pd.concat(cv_records, ignore_index=True).to_csv(HERE / "busca_interna.csv", index=False)
    revised = pd.DataFrame(selected)
    revised.to_csv(HERE / "metricas_revisadas.csv", index=False)
    paired = original[KEY + METRICS + ["n_train", "n_test"]].merge(
        revised, on=KEY, validate="one_to_one", suffixes=("_original", "_revisado")
    )
    for name in ["n_train", "n_test", "support_fake", "support_real"]:
        assert paired[f"{name}_original"].eq(paired[f"{name}_revisado"]).all()
    columns = []
    for metric in METRICS:
        paired[f"{metric}_delta"] = paired[f"{metric}_revisado"] - paired[f"{metric}_original"]
        columns += [f"{metric}_{variant}" for variant in ("original", "revisado", "delta")]
    paired.to_csv(HERE / "comparacao_por_pipeline_e_corpus.csv", index=False)
    corpora = paired.groupby("held_out_dataset")[columns].mean()
    corpora["n_pipelines"] = paired.groupby("held_out_dataset").size()
    corpora["n_test"] = paired.groupby("held_out_dataset").n_test_original.first()
    corpora.loc["AGREGADO"] = paired[columns].mean()
    corpora.loc["AGREGADO", "n_pipelines"] = len(paired)
    corpus_counts = original.groupby("held_out_dataset").n_test.first()
    corpora.loc["AGREGADO", "n_test"] = corpus_counts.loc[paired.held_out_dataset.unique()].sum()
    corpora.to_csv(HERE / "comparacao_por_corpus.csv")
    paired.groupby(["encoder", "classifier"])[columns].mean().to_csv(HERE / "comparacao_por_pipeline.csv")
    plot(paired, corpora)
    report(cfg, original, paired, corpora, cache)
    return len(paired)


def plot(paired, corpora):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    values = corpora.drop(index="AGREGADO").sort_values("macro_f1_original")
    for metric, label in [("macro_f1", "Macro-F1"), ("accuracy", "Acurácia")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        y = np.arange(len(values))
        ax.hlines(y, values[f"{metric}_original"], values[f"{metric}_revisado"], color="#aab8c2")
        ax.scatter(values[f"{metric}_original"], y, color="#325882", label="P2 original")
        ax.scatter(values[f"{metric}_revisado"], y, marker="D", color="#bd521e", label="P2 revisado")
        ax.set(yticks=y, yticklabels=values.index, xlabel=label, xlim=(0, 1))
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / f"{metric}_por_corpus.pdf")
        plt.close(fig)
    delta = paired.pivot(index=["encoder", "classifier"], columns="held_out_dataset", values="macro_f1_delta")
    maximum = max(.01, float(delta.abs().max().max()))
    fig, ax = plt.subplots(figsize=(10, max(4, .26 * len(delta) + 1.6)))
    ink = ax.imshow(delta, aspect="auto", cmap="RdBu", vmin=-maximum, vmax=maximum)
    ax.set_xticks(range(len(delta.columns)), delta.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(delta.index)), [" + ".join(row) for row in delta.index])
    fig.colorbar(ink, ax=ax, label="Δ macro-F1 (revisado − original)")
    fig.tight_layout()
    fig.savefig(FIG / "delta_macro_f1_por_pipeline.pdf")
    plt.close(fig)


def report(cfg, original, paired, corpora, cache):
    complete = len(paired) == len(original)
    state = "Concluída" if complete else "Em execução — os valores parciais ainda não respondem aos revisores"
    lines = [
        "# Revisão do P2 — revisores D e E", "",
        f"**{state}.** {len(paired)} de {len(original)} combinações pipeline × corpus concluídas.", "",
        "## Protocolo", "",
        "O P2 original retreinou os modelos nas nove fontes, com hiperparâmetros escolhidos em P1. "
        "Em P1, o corpus posteriormente reservado em P2 tinha exemplos nas partições usadas para seleção. "
        "No P2 revisado, cada corpus inteiro fica reservado desde o início. Nas nove fontes, "
        "GroupKFold com três divisões mantém cada corpus inteiro em treino ou validação em cada divisão interna. "
        "A seleção maximiza a média do macro-F1 das três validações. Empates seguem a ordem de ParameterGrid. "
        "O pipeline selecionado é reajustado nas nove fontes completas e aplicado uma vez ao corpus-alvo.", "",
        "A revisão usa os mesmos dez corpora, 41.873 itens, quatro encoders, oito classificadores e grades do notebook "
        "`codes/01-ml-approach.ipynb`. O StandardScaler é reajustado somente com os dados de treino de cada divisão "
        "em que o pipeline original o usa. Os embeddings são congelados. O seed dos estimadores é 42. "
        "O GroupKFold é determinístico e usa grupos sem embaralhamento. "
        "A diferença de protocolo inclui a validação por corpus no lugar da validação estratificada por itens de P1.", "",
        "GradientBoosting reaproveita os estágios 100 e 200 da mesma trajetória. Para RandomForest, cada profundidade "
        "usa os mesmos 200 primeiros estimadores ao expandir para 500. O RBF-SVM usa libsvm com o kernel calculado em "
        "float64 na GPU e armazena a matriz temporariamente em disco quando falta memória física. "
        "A fórmula corresponde ao P2 original. Diferenças numéricas próximas à fronteira podem afetar predições individuais.", "",
        "## Execução e auditoria", "",
        "Comandos executados a partir da raiz, usando Python 3.12 e as dependências de `extension/requirements.txt`.", "",
        "```powershell",
        "python resultados_locais/p2/iniciar_p2.py --mode cpu --jobs 8 --svc-backend gpu",
        "python resultados_locais/p2/iniciar_p2.py --mode svc --svc-backend gpu",
        f"python resultados_locais/p2/consolidar.py --cache {cache.name}",
        "```", "",
        "Os dois primeiros comandos podem rodar em paralelo, trabalham em conjuntos disjuntos e retomam os checkpoints "
        "da versão identificada no diretório `cache/`. Os manifestos registram as versões, configurações e hashes "
        "dos scripts e das entradas. `comparador_original.json` registra o commit e os hashes do P2 publicado. "
        "`divisoes.csv` lista cada grupo e tamanho. "
        "`busca_interna.csv` contém a pontuação de cada candidato e divisão concluída. "
        "`predicoes_revisadas.parquet` permite conferir as métricas. "
        "Os IDs, partições, rótulos e contagens dos testes são confrontados com as predições originais.", "",
        "## Sobreposição entre fontes", "",
    ]
    overlap = pd.read_csv(HERE / "sobreposicao_resumo.csv")
    lines += [overlap.to_markdown(index=False), "",
              "A comparação de IDs completos cobre todos os itens embutidos. A maioria dos IDs é identificada "
              "pelo corpus de origem, portanto a ausência de IDs compartilhados não exclui duplicatas de conteúdo. "
              "A comparação dos vetores usa igualdade bit a bit. Vetores idênticos podem resultar de entradas iguais "
              "ou do mesmo prefixo tokenizado e truncado. A ausência de igualdade não exclui textos semelhantes, "
              "republicações ou versões com diferenças de pré-processamento. "
              "Os resultados por par e os IDs envolvidos estão em `sobreposicao_pares.csv` e `sobreposicao_itens.csv`. "
              "`sobreposicao_rotulos.csv` registra os rótulos dos itens com vetores compartilhados. "
              "A revisão preserva os itens originais para manter a comparação pareada.", ""]
    if "texto_normalizado" in set(overlap.checagem):
        lines += ["A checagem textual usou os textos disponíveis no Parquet informado, ligados por corpus e ID. "
                  "A normalização aplica NFKC, casefold e colapso de espaços. O alcance por corpus está em "
                  "`cobertura_textos.csv`.", ""]
    else:
        lines += ["A cópia de trabalho disponibiliza metadados e embeddings. A checagem por texto integral "
                  "fica em aberto. Se o Parquet original estiver disponível, a opção `--text-parquet` verifica "
                  "igualdade textual normalizada com a cobertura registrada por corpus.", ""]
    lines += ["## Comparação", "",
              "Δ = revisado − original. As métricas são as do P2 original. Cada coluna mostra original, revisado e Δ. "
              "A média por corpus atribui o mesmo peso a cada pipeline. O agregado atribui o mesmo peso a cada "
              "combinação corpus × pipeline. No relatório parcial, ambos os lados são restritos aos mesmos pares "
              "concluídos. As contagens de suporte são descritivas e aparecem nos CSVs junto com os tamanhos de treino e teste.", ""]
    if len(paired):
        for metrics in [METRICS[:2], METRICS[2:5], METRICS[5:8]]:
            table = pd.DataFrame(index=corpora.index)
            for metric in metrics:
                table[metric] = corpora.apply(lambda row: " / ".join(
                    f"{row[f'{metric}_{variant}']:.4f}" for variant in ("original", "revisado", "delta")), axis=1)
            table.insert(0, "Combinações", corpora.n_pipelines.astype(int))
            lines += [table.to_markdown(), ""]
        lines += ["[Macro-F1 por corpus](figuras/macro_f1_por_corpus.pdf) · "
                  "[Acurácia por corpus](figuras/accuracy_por_corpus.pdf) · "
                  "[Diferença por pipeline e corpus](figuras/delta_macro_f1_por_pipeline.pdf)", ""]
    lines += ["## Conclusões e limitações", ""]
    if complete:
        p1 = pd.read_csv(rpath(cfg, "out_results") / "lodo/lodo_vs_indist.csv")
        p1 = p1[p1.scope == "pipeline_mean_over_corpora"].copy()
        p1_mean = p1.indist_macro_f1.mean()
        old_mean, new_mean = paired.macro_f1_original.mean(), paired.macro_f1_revisado.mean()
        pipe = paired.groupby(["encoder", "classifier"])[["macro_f1_original", "macro_f1_revisado"]].mean()
        orig_best = pipe.macro_f1_original.idxmax()
        new_best = pipe.macro_f1_revisado.idxmax()
        moved = paired.params.ne(paired.params_originais).sum()
        below = (paired[["macro_f1_original", "macro_f1_revisado"]] < .5).sum()
        paired["majority_macro_f1"] = np.maximum(paired.support_fake_original, paired.support_real_original) / (
            paired.n_test_original + np.maximum(paired.support_fake_original, paired.support_real_original))
        majority = paired[["macro_f1_original", "macro_f1_revisado"]].lt(paired.majority_macro_f1, axis=0).sum()
        minimum_delta = corpora.drop(index="AGREGADO").macro_f1_delta.idxmin()
        maximum_delta = corpora.drop(index="AGREGADO").macro_f1_delta.idxmax()
        lines += [
            f"- **Queda em transferência.** A média por corpus e pipeline de P1 foi {p1_mean:.4f}. "
            f"O P2 original chegou a {old_mean:.4f} e o revisado a {new_mean:.4f}. "
            f"A queda P1–P2 {'persiste' if new_mean < p1_mean else 'deixa de aparecer na média'} "
            f"com a seleção agrupada, com diferença de {p1_mean-new_mean:+.4f} pontos na escala 0–1. "
            f"Os maiores desvios entre versões do P2 ocorreram em {minimum_delta} "
            f"({corpora.loc[minimum_delta, 'macro_f1_delta']:+.4f}) e {maximum_delta} "
            f"({corpora.loc[maximum_delta, 'macro_f1_delta']:+.4f}).",
            f"- **Referências de desempenho.** O número de combinações abaixo de 0,50 foi "
            f"{below.iloc[0]} no P2 original e {below.iloc[1]} no revisado. Esse valor é apenas descritivo. "
            f"Abaixo da regra constante da classe majoritária do corpus ficaram "
            f"{majority.iloc[0]} e {majority.iloc[1]} combinações, respectivamente.",
            f"- **Ranking.** A maior média de macro-F1 foi de {pipe.loc[orig_best, 'macro_f1_original']:.4f} "
            f"no original ({' + '.join(orig_best)}) e de {pipe.loc[new_best, 'macro_f1_revisado']:.4f} "
            f"no revisado ({' + '.join(new_best)}). "
            f"A seleção alterou os hiperparâmetros em {moved}/{len(paired)} combinações.",
        ]
        p1["pipe"] = p1.encoder + " + " + p1.classifier
        revised_ranking = pipe.reset_index()
        revised_ranking["pipe"] = revised_ranking.encoder + " + " + revised_ranking.classifier
        comparison = p1.merge(revised_ranking, on="pipe", validate="one_to_one")
        rho = spearmanr(comparison.indist_macro_f1, comparison.macro_f1_revisado).statistic
        old_rho = spearmanr(comparison.indist_macro_f1, comparison.macro_f1_original).statistic
        old_by_encoder = pipe.groupby("encoder").macro_f1_original.mean().sort_values(ascending=False)
        new_by_encoder = pipe.groupby("encoder").macro_f1_revisado.mean().sort_values(ascending=False)
        lines += [f"- **Ordenação dos encoders e relação com P1.** No P2 original, a média dos encoders variou de "
                  f"{old_by_encoder.min():.4f} a {old_by_encoder.max():.4f}. No revisado, variou de "
                  f"{new_by_encoder.min():.4f} a {new_by_encoder.max():.4f}, com a ordem "
                  f"{', '.join(new_by_encoder.index)}. A correlação de postos dos pipelines com P1 "
                  f"foi {old_rho:.3f} no P2 original e {rho:.3f} no revisado."]
        comparison_stats = []
        for variant in ["original", "revisado"]:
            matrix = paired.assign(model_id=paired.encoder + " + " + paired.classifier).pivot(
                index="held_out_dataset", columns="model_id", values=f"macro_f1_{variant}")
            stats = friedman_wilcoxon_holm(matrix, scenario=f"lodo_{variant}")
            for name, frame in stats.items():
                frame.to_csv(HERE / f"estatistica_{variant}_{name}.csv", index=False)
            comparison_stats.append(stats["friedman"])
        stats = pd.concat(comparison_stats, ignore_index=True)
        lines += ["", "Testes de Friedman com o corpus como unidade, acompanhados dos testes pós-hoc "
                  "de Wilcoxon com correção de Holm nos CSVs `estatistica_*`.", "",
                  stats.to_markdown(index=False), ""]
    else:
        lines += ["O resultado agregado do P2 original é verificável desde já. "
                  f"Macro-F1 de {original.macro_f1.mean():.4f} e acurácia de {original.accuracy.mean():.4f} "
                  "na média das 320 combinações. As conclusões comparativas serão avaliadas quando todas as combinações terminarem.", ""]
    lines += ["A inferência usa dez corpora de teste. O desempenho pode refletir mudanças de domínio, rótulos e prevalências, "
              "além da seleção de hiperparâmetros. Esta revisão cobre P2 com as fontes de treino completas. "
              "O P2 balanceado por volume, a calibração, a triagem e os erros de alta confiança dependem de "
              "experimentos adicionais com o novo protocolo. As conclusões específicas desses experimentos ficam em aberto.", ""]
    temporary = HERE / "relatorio.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(HERE / "relatorio.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--text-parquet", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    cache = HERE / "cache" / args.cache
    if not list(cache.glob("manifesto_*.json")):
        parser.error("Cache without an experiment manifest")
    FIG.mkdir(exist_ok=True)
    audit_inputs(cfg, args.text_parquet)
    previous = -1
    expected = len(cfg["encoders"]) * len(cfg["classifiers"]) * len(cfg["datasets"])
    while True:
        count = len(list(cache.glob("*__pred.parquet")))
        if count != previous:
            previous = consolidate(cfg, cache)
            print(f"Relatório atualizado: {previous}/{expected}", flush=True)
        if not args.watch or previous == expected:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
