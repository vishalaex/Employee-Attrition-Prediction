"""Render reproducible evidence and diagrams from the archived run."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from model import ROOT

OUT=ROOT/"figures"
OUT.mkdir(exist_ok=True)
m=json.loads((ROOT/"models/metrics.json").read_text())
df=pd.read_csv(ROOT/"data/ibm_attrition.csv")
df["Left"]=(df.Attrition=="Yes").astype(int)
names=list(m["models"])
labels=["Logistic","XGBoost","DNN"]
palette=["#17746b","#bb6b35","#556ba2"]
sns.set_theme(style="whitegrid",palette=palette)


def save(name, fig=None):
    fig=fig or plt.gcf()
    fig.savefig(OUT/f"{name}.png",dpi=155,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plot():
    fig,ax=plt.subplots(2,2,figsize=(9.4,6.4),layout="constrained")
    df["Income quartile"]=pd.qcut(df.MonthlyIncome,4,labels=["Q1 lowest","Q2","Q3","Q4 highest"])
    for a,col in zip(ax.ravel(),["Department","OverTime","JobLevel","Income quartile"]):
        s=df.groupby(col,observed=True).Left.mean()*100
        a.bar(s.index.astype(str),s,color=palette[0])
        a.set(title=col,ylabel="Attrition rate (%)")
        a.tick_params(axis="x",labelrotation=12,labelsize=8)
    save("eda",fig)
    fig,ax=plt.subplots(figsize=(8,5.1),layout="constrained")
    subset=["Left","MonthlyIncome","JobLevel","YearsAtCompany","TotalWorkingYears","StockOptionLevel",
            "YearsSinceLastPromotion","YearsWithCurrManager","JobSatisfaction","WorkLifeBalance"]
    sns.heatmap(df[subset].corr(),vmin=-1,vmax=1,cmap="vlag",annot=True,fmt=".1f",ax=ax,
                annot_kws={"size":7})
    ax.tick_params(axis="x",labelrotation=60,labelsize=8)
    ax.tick_params(axis="y",labelsize=8)
    save("heatmap",fig)
    fig,ax=plt.subplots(1,2,figsize=(9.4,3.9),layout="constrained")
    history=m["history"]
    for a,key in zip(ax,["loss","accuracy"]):
        a.plot(np.arange(1,len(history[key])+1),history[key],label="Training")
        a.plot(np.arange(1,len(history[key])+1),history["val_"+key],label="Validation")
        a.set(xlabel="Epoch",ylabel=key.capitalize())
        a.legend()
    save("training",fig)
    fig,ax=plt.subplots(1,2,figsize=(9.4,3.9),layout="constrained")
    for name in names:
        t=m["models"][name]["test"]
        ax[0].plot(*t["roc"],label=f"{name} ({t['roc_auc']:.3f})")
        ax[1].plot(*t["pr"],label=f"{name} ({t['pr_auc']:.3f})")
    ax[0].plot([0,1],[0,1],ls=":",color="gray")
    ax[1].axhline(m["metadata"]["test_positives"]/m["metadata"]["test_rows"],ls=":",color="gray")
    ax[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC")
    ax[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
    for a in ax:a.legend(fontsize=7)
    save("curves",fig)
    fig,ax=plt.subplots(1,3,figsize=(9.7,3.45),layout="constrained")
    for a,name in zip(ax,names):
        sns.heatmap(m["models"][name]["test"]["confusion"],annot=True,fmt="d",cbar=False,
                    vmin=0,vmax=247,cmap="GnBu",ax=a,xticklabels=["No","Yes"],yticklabels=["No","Yes"])
        a.set(title=name,xlabel="Predicted",ylabel="Actual")
    save("confusion",fig)
    fig,ax=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    table=pd.DataFrame({label:m["models"][name]["test"] for label,name in zip(labels,names)})
    table.loc[["accuracy"]].T.plot.bar(ax=ax[0],legend=False,color=palette[0],rot=0)
    ax[0].axhline(.85,color="gray",linestyle=":",label="Target 0.85")
    ax[0].set(title="Test accuracy",ylim=(0,1))
    ax[0].legend(fontsize=8)
    table.loc[["precision","recall","f1"]].T.plot.bar(ax=ax[1],color=palette,rot=0)
    ax[1].set(title="Positive-class metrics",ylim=(0,1))
    ax[1].legend(fontsize=8)
    save("metrics",fig)
    sh=np.load(ROOT/"models/shap_values.npz")
    shap.summary_plot(sh["values"],features=sh["data"],feature_names=sh["names"],max_display=12,show=False)
    save("shap")
    scores=np.abs(sh["values"]).mean(axis=0)
    top=np.argsort(scores)[-5:]
    fig,ax=plt.subplots(figsize=(7.6,3.55),layout="constrained")
    ax.barh(sh["names"][top],scores[top],color=palette[0])
    ax.set(xlabel="Mean absolute SHAP contribution",title="DNN · Top five encoded inputs")
    save("top5",fig)
    order=sorted(m["permutation"],key=lambda k:m["permutation"][k][0])[-10:]
    fig,ax=plt.subplots(figsize=(7.6,4.3),layout="constrained")
    ax.barh(order,[m["permutation"][k][0] for k in order],xerr=[m["permutation"][k][1] for k in order],color=palette[0])
    ax.set(xlabel="Mean decrease in ROC-AUC ± repeat SD",title="Raw feature permutation")
    save("permutation",fig)
    costs=pd.DataFrame(m["cost"])
    fig,ax=plt.subplots(figsize=(7.7,4),layout="constrained")
    for spend,group in costs.groupby("intervention"):
        ax.plot(group.success*100,group.net,marker="o",label=f"{spend:,.0f} per flag")
    ax.axhline(0,color="gray",linestyle=":")
    ax.set(xlabel="Assumed retention success (%)",ylabel="Estimated net benefit (currency units)")
    ax.legend()
    save("cost",fig)


def diagram(name, nodes, edges):
    fig, ax=plt.subplots(figsize=(8.5,4),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    for origin,dest in edges:
        ax.annotate("",xy=nodes[dest][:2],xytext=nodes[origin][:2],
                    arrowprops={"arrowstyle":"->","lw":1.4,"color":"#58727b","shrinkA":29,"shrinkB":32})
    for x,y,label in nodes:
        ax.text(x,y,label,ha="center",va="center",fontsize=10,
                bbox={"boxstyle":"round,pad=.56","facecolor":"#e7f1ef","edgecolor":"#17746b"})
    save(name,fig)


if __name__=="__main__":
    plot()
    diagram("flow",[(.12,.80,"IBM CSV"),(.48,.80,"Stratified 80/20 split"),(.82,.80,"Locked holdout"),
                    (.22,.43,"5-fold development CV"),(.62,.43,"Select thresholds"),(.48,.10,"Evaluate and export")],
            [(0,1),(1,2),(1,3),(3,4),(4,5),(2,5)])
    diagram("architecture",[(.13,.78,"Static profile"),(.48,.78,"Preprocessing"),(.82,.78,"DNN score"),
                            (.13,.30,"Single form / CSV"),(.48,.30,"Flask inference"),(.82,.30,"Tiers / SHAP / CSV")],
            [(0,1),(1,2),(3,4),(2,4),(4,5)])
