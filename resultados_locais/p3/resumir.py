"""Fixed-threshold evaluation, historical comparison and diagnostic plots."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"extension"))
from run_calibration import calibration_metrics,reliability_bins,SelectiveEvaluator

GRID=np.round(np.arange(.5,1,.01),2)
KEY=["scenario","pipeline","condition","outer"]
TARGETS=[.90,.95]


def counts(g, accepted):
    y=g.true_label_id.to_numpy()
    p=(g.prob_real.to_numpy()>=.5).astype(int)
    return np.bincount(np.where(accepted,2*y+p,4),minlength=5)


def values(c):
    tn,fp,fn,tp,rejected=np.moveaxis(np.asarray(c),-1,0)
    n=tn+fp+fn+tp
    with np.errstate(divide="ignore",invalid="ignore"):
        f1=(2*tn/(2*tn+fp+fn)+2*tp/(2*tp+fp+fn))/2
        f1=np.where((tn+fp>0)&(fn+tp>0),f1,np.nan)
        acc=(tn+tp)/n
        cov=n/(n+rejected)
    return cov,f1,acc


def accepted(g,t):
    p=g.prob_real.to_numpy()
    return np.maximum(p,1-p)>=t if np.isfinite(t) else np.zeros(len(g),dtype=bool)


def select(g,target):
    for t in GRID:
        c=counts(g,accepted(g,t))
        _,f1,_=values(c)
        if c[:4].sum()>=30 and f1>=target-1e-12:
            return float(t),c
    return np.nan,counts(g,np.zeros(len(g),dtype=bool))


def describe(c,target,validation_reached,n_folds=1,n_reached=1):
    c=np.asarray(c)
    cov,f1,acc=values(c)
    n=int(c[:4].sum())
    if not validation_reached: status="validation_not_reached"
    elif n==0: status="test_no_accepted"
    elif not np.isfinite(f1): status="test_single_class"
    elif f1<target-1e-12: status="test_target_not_maintained"
    elif n<30: status="test_support_below_30"
    else: status="test_target_maintained"
    # Multinomial cell resampling is exactly the iid item bootstrap for these statistics.
    boot=np.random.default_rng(42).multinomial(int(c.sum()),c/c.sum(),size=1000)
    bc,bf,_=values(boot)
    ci=np.percentile(bc,[2.5,97.5])
    finite=bf[np.isfinite(bf)]
    fi=np.percentile(finite,[2.5,97.5]) if len(finite) else [np.nan,np.nan]
    return dict(status=status,n_items=int(c.sum()),n_accepted=n,coverage=float(cov),macro_f1=float(f1),
        accuracy=float(acc),n_review=int(c[4]),fraction_review=float(1-cov),
        support_fake=int(c[0]+c[1]),support_real=int(c[2]+c[3]),
        fake_to_real=int(c[1]),real_to_fake=int(c[2]),coverage_ci_low=ci[0],coverage_ci_high=ci[1],
        f1_ci_low=fi[0],f1_ci_high=fi[1],bootstrap_valid_f1=len(finite),
        n_folds=n_folds,n_folds_validation_reached=n_reached)


def consolidate(cache):
    scores=pd.concat([pd.read_parquet(p) for p in sorted(cache.glob("*__scores.parquet"))],ignore_index=True)
    scores.to_parquet(HERE/"escores.parquet",index=False)
    pd.concat([pd.read_parquet(p) for p in sorted(cache.glob("*__partitions.parquet"))]).to_parquet(HERE/"particoes.parquet",index=False)
    cv=list(cache.glob("*__cv_ids.parquet"))
    if cv:
        pd.concat([pd.read_parquet(p) for p in cv]).to_parquet(HERE/"cv_ids.parquet",index=False)
    cvfiles=list(cache.glob("*__cv.csv"))
    if cvfiles:
        pd.concat([pd.read_csv(p).assign(task=p.stem) for p in cvfiles]).to_csv(HERE/"busca_interna.csv",index=False)
    val=scores[scores.partition=="threshold_validation"]
    chosen=[]
    for key,g in val.groupby(KEY):
        for target in TARGETS:
            t,c=select(g,target)
            vc,vf,_=values(c)
            chosen.append(dict(zip(KEY,key))|dict(target_macro_f1=target,threshold=t,
                validation_reached=bool(np.isfinite(t)),validation_coverage=vc,validation_macro_f1=vf,
                validation_n_accepted=int(c[:4].sum()),validation_support_fake=int(c[0]+c[1]),validation_support_real=int(c[2]+c[3])))
    frozen=pd.DataFrame(chosen)
    # The persisted choices are exclusively computed from threshold-validation rows.
    frozen.to_csv(HERE/"limiares_congelados.csv",index=False)
    test=scores[scores.partition=="test"].copy()
    triage, retro, decisions=[],[],[]
    for row in frozen.itertuples(index=False):
        g=test
        for k in KEY:g=g[g[k]==getattr(row,k)]
        mask=accepted(g,row.threshold)
        g=g.assign(accepted=mask,target_macro_f1=row.target_macro_f1,threshold=row.threshold)
        decisions.append(g)
        for corpus,h in [("ALL",g),*g.groupby("corpus")]:
            rec=dict(zip(KEY,[getattr(row,k) for k in KEY]))|dict(corpus=corpus,target_macro_f1=row.target_macro_f1,threshold=row.threshold)
            triage.append(rec|describe(counts(h,h.accepted.to_numpy()),row.target_macro_f1,row.validation_reached,1,int(row.validation_reached)))
    applied=pd.concat(decisions,ignore_index=True)
    applied.to_parquet(HERE/"decisoes_teste.parquet",index=False)
    base=["scenario","pipeline","condition","target_macro_f1"]
    for key,g in applied.groupby(base):
        if key[0]=="indist":continue
        reached=int(g.groupby("outer").threshold.first().notna().sum())
        triage.append(dict(zip(base,key))|dict(outer="POOLED",corpus="ALL",threshold=np.nan)|
            describe(counts(g,g.accepted.to_numpy()),key[-1],reached>0,g.outer.nunique(),reached))
    tr=pd.DataFrame(triage)
    tr.to_csv(HERE/"triagem.csv",index=False)
    # Retrospective diagnostics use the same new scores and strict eligibility, never determine deployment.
    cal,rel,curves=[],[],[]
    for key,g in test.groupby(["scenario","pipeline","condition"]):
        for corpus,h in [("ALL",g),*g.groupby("corpus")]:
            rec=dict(zip(["scenario","pipeline","condition"],key))|dict(corpus=corpus)
            y=h.true_label_id.to_numpy(); p=h.prob_real.to_numpy()
            cal.append(rec|calibration_metrics(y,p,15))
            rel.append(reliability_bins(y,p,15).assign(**rec))
            curves.append(SelectiveEvaluator(y,p,GRID).curves().assign(**rec,diagnostic=True))
            for target in TARGETS:
                t,c=select(h,target)
                retro.append(rec|dict(target_macro_f1=target,threshold=t)|describe(c,target,np.isfinite(t)))
    cm=pd.DataFrame(cal); rb=pd.concat(rel); cu=pd.concat(curves)
    cm.to_csv(HERE/"calibracao.csv",index=False);rb.to_csv(HERE/"confiabilidade.csv",index=False)
    cu.to_csv(HERE/"curvas_diagnosticas.csv",index=False)
    pd.DataFrame(retro).to_csv(HERE/"retrospectivo_revisado.csv",index=False)
    original=pd.read_csv(ROOT/"extension/results/calibration/calibration_metrics.csv")
    k=["scenario","pipeline","condition","corpus"]
    cmp=original.merge(cm,on=k,suffixes=("_original","_revised"))
    for m in ["ece","ece_adaptive","mce","brier","log_loss","accuracy","macro_f1"]:
        cmp[m+"_delta"]=cmp[m+"_revised"]-cmp[m+"_original"]
    cmp.to_csv(HERE/"comparacao_calibracao.csv",index=False)
    conditions=cm.merge(cm[cm.condition=="raw"].drop(columns="condition"),on=["scenario","pipeline","corpus"],suffixes=("","_raw"))
    for m in ["ece","ece_adaptive","mce","brier","log_loss","accuracy","macro_f1"]:
        conditions[m+"_delta_raw"]=conditions[m]-conditions[m+"_raw"]
    conditions.to_csv(HERE/"efeito_calibracao.csv",index=False)
    agg=tr[(tr.corpus=="ALL") & (tr.outer.isin(["P1","POOLED"]))]
    old=pd.read_csv(ROOT/"extension/results/calibration/triage_summary.csv").query("corpus == 'ALL'")
    compared=old.merge(agg,on=["scenario","pipeline","condition","corpus","target_macro_f1"],suffixes=("_original","_revised"))
    compared["coverage_delta"]=compared.coverage_revised-compared.coverage_original
    compared["macro_f1_delta"]=compared.macro_f1-compared.macro_f1_at_threshold
    compared.to_csv(HERE/"comparacao_triagem.csv",index=False)
    by_corpus=tr[tr.corpus!="ALL"]
    historical=pd.read_csv(ROOT/"extension/results/calibration/triage_summary.csv")
    by_cmp=historical.merge(by_corpus,on=["scenario","pipeline","condition","corpus","target_macro_f1"],
                            suffixes=("_original","_revised"))
    by_cmp["coverage_delta"]=by_cmp.coverage_revised-by_cmp.coverage_original
    by_cmp.to_csv(HERE/"comparacao_triagem_por_corpus.csv",index=False)
    plots(rb,cu,tr)
    report(scores,cm,compared)


def plots(rb,cu,tr):
    out=HERE/"figuras"
    out.mkdir(exist_ok=True)
    colors={"raw":"#355c80","sigmoid":"#ce7135","isotonic":"#399178"}
    for (scenario,pipeline),g in rb[rb.corpus=="ALL"].groupby(["scenario","pipeline"]):
        key=scenario+"_"+pipeline.replace(" + ","_")
        fig,ax=plt.subplots(figsize=(5.5,5))
        ax.plot([.5,1],[.5,1],"--",color="gray",label="Perfect calibration")
        for condition,h in g.groupby("condition"):
            h=h[h["count"]>0]
            ax.plot(h.mean_confidence,h.accuracy,"o-",label=condition,color=colors[condition])
        ax.set(xlabel="Mean confidence",ylabel="Accuracy",xlim=(.5,1),ylim=(0,1))
        ax.legend();fig.tight_layout();fig.savefig(out/f"reliability_{key}.pdf");plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5))
        curve=cu[(cu.scenario==scenario)&(cu.pipeline==pipeline)&(cu.corpus=="ALL")]
        points=tr[(tr.scenario==scenario)&(tr.pipeline==pipeline)&(tr.corpus=="ALL")&tr.outer.isin(["P1","POOLED"])]
        for condition,h in curve.groupby("condition"):
            ax.plot(h.coverage,h.selective_risk,label=condition,color=colors[condition])
            for row in points[(points.condition==condition)&(points.n_accepted>0)].itertuples():
                ax.scatter(row.coverage,1-row.accuracy,color=colors[condition],marker="D" if row.target_macro_f1==.95 else "o")
        ax.set(xlabel="Coverage",ylabel="Selective risk",title="Test sweep (diagnostic); markers: frozen validation policies")
        ax.legend();fig.tight_layout();fig.savefig(out/f"risk_coverage_{key}.pdf");plt.close(fig)


def report(scores,cm,cmp):
    n=scores[KEY[:2]+["outer"]].drop_duplicates().shape[0]
    cols=["scenario","pipeline","condition","target_macro_f1","threshold_original","coverage_original",
          "macro_f1_at_threshold","threshold_revised","coverage_revised","macro_f1","status_revised","support_fake","support_real"]
    lines=["# P3 prospectivo — revisão D/E","",f"**{n}/44 combinações concluídas.**","",
      "P1 usa parâmetros selecionados por CV no treino P1, treino original integral e metade da validação para calibrar, metade para selecionar limiar. "
      "Cross-corpus repete os dez holdouts P2 e separa 70%/15%/15% das nove fontes por estratos corpus×classe, seed 42. "
      "Busca GroupKFold 3 somente nos 70% de treino, scaler reajustado por fit. Os parâmetros do P2 completo não são reutilizados porque sua busca inclui itens reservados agora. "
      "P1 e cross-corpus ajustam modelos novos; Platt usa o mesmo estimador sigmoidal do scikit-learn 1.5.2 e isotônica com clipping sobre decision_function, como no P3 publicado.",
      "", "Limiar mínimo na grade 0,50–0,99 que alcança meta, 30 aceitos e ambas as classes verdadeiras em validação. "
      "Se não alcançada, todos os itens vão para revisão. Macro-F1 é indefinido quando a cobertura é restrita a uma classe; os casos são marcados no CSV. "
      "P1 usa limiar global e cross-corpus limiares distintos por holdout. O agregado cross-corpus combina as decisões congeladas, sem um limiar único. "
      "IC95% por bootstrap de itens em teste (1.000, seed 42), limiar fixo e modelos condicionados; reamostragens sem ambas as classes não contribuem para IC F1. "
      "Os ICs não representam incerteza de seleção, nem dependência entre corpora.",
      "", "## Comparação com o manuscrito — Tabelas 14–15","",
      "94,54% é a cobertura histórica em teste com limiar retrospectivo 0,65 de Albertina-900M + SVM RBF Platt. "
      "O comparador histórico mantém sua definição de macro-F1 e critério de suporte originais; diferenças também refletem tamanho do treino/calibração e critério de duas classes.",
      "",cmp[cols].round(4).to_markdown(index=False),"",
      "## Tabela 13 — calibração e efeitos por condição","",
      cm[cm.corpus=="ALL"][["scenario","pipeline","condition","ece","ece_adaptive","mce","brier","log_loss","accuracy","macro_f1"]].round(4).to_markdown(index=False),"",
      "As tabelas por corpus, deltas da calibração contra raw e contra o original estão em calibracao.csv, efeito_calibracao.csv e comparacao_calibracao.csv. "
      "Os limiares congelados, ICs, erros direcionais, suporte e encaminhamentos constam de triagem.csv e limiares_congelados.csv. "
      "Na discussão da triagem (§5.3), usar cobertura prospectiva e manutenção de meta, inclusive falhas de seleção. Em §3.8 descrever as partições e critério de seleção acima. "
      "A varredura de teste é diagnóstica; retrospectivo_revisado.csv contém resultados dessa varredura, e os PDFs mostram o ponto da política congelada. "
      "No agregado cross-corpus o ponto pode ficar fora da curva de limiar comum. ECE usa 15 bins de confiança [0,5;1], ECE adaptativo 15 grupos de tamanho próximo; "
      "métricas conforme código original. Os embeddings e rótulos herdados preservam as limitações de semântica e duplicatas documentadas na revisão P2.",
      "", "## Reprodução","", "python resultados_locais/p3/executar.py", "",
      "Manifesto com hashes, grades, ambiente e configuração: manifesto.json. IDs e papéis em particoes.parquet, memberships CV em cv_ids.parquet, "
      "escores em escores.parquet, decisões finais em decisoes_teste.parquet. Seeds 42 para divisões e bootstrap. Checkpoint e logs locais permitem retomar.",
      ""]
    (HERE/"relatorio.md").write_text("\n".join(lines),encoding="utf-8")
