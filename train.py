"""Fit on a stratified development set, then evaluate the untouched test set."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, precision_recall_curve,
                             roc_curve, auc)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from model import ROOT, RAW, NUMS, CATS, preprocessor, network

NAMES = ["Logistic regression", "XGBoost", "DNN"]


def measure(y, p, threshold, curves=False):
    pred = p >= threshold
    pre, rec, _ = precision_recall_curve(y, p)
    out = dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
               recall=recall_score(y,pred), f1=f1_score(y,pred),
               roc_auc=roc_auc_score(y,p), pr_auc=auc(rec,pre), ap=average_precision_score(y,p),
               confusion=confusion_matrix(y,pred,labels=[0,1]).tolist())
    if curves:
        out.update(roc=[a.tolist() for a in roc_curve(y,p)[:2]], pr=[rec.tolist(),pre.tolist()])
    return out


def choose(y, p):
    items = [(float(t), measure(y,p,t)) for t in np.arange(.10,.801,.01)]
    feasible = [v for v in items if v[1]["accuracy"] >= .85 and v[1]["recall"] >= .70]
    recall_ok = [v for v in items if v[1]["recall"] >= .70]
    return max(feasible or recall_ok or items, key=lambda v:(v[1]["f1"], v[1]["accuracy"]))


def cost(y, p, income, threshold, success=.30, intervention=600):
    flagged = p >= threshold
    eligible = flagged & (y == 1)
    gross = float(6 * income[eligible].sum() * success)
    spend = int(flagged.sum()) * intervention
    return dict(threshold=threshold, flagged=int(flagged.sum()), detected=int(eligible.sum()),
                gross=gross, spent=spend, net=gross-spend, roi=(gross-spend)/spend if spend else None,
                success=success, intervention=intervention)


def bundle_fit(x, y, seed):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    pp = preprocessor()
    a = pp.fit_transform(x)
    weights = dict(zip((0,1), compute_class_weight("balanced",classes=np.array([0,1]),y=y)))
    lr = LogisticRegression(max_iter=1800,class_weight=weights).fit(a,y)
    xgb = XGBClassifier(n_estimators=260,max_depth=3,learning_rate=.04,subsample=.85,
                        colsample_bytree=.85,scale_pos_weight=weights[1]/weights[0],
                        eval_metric="logloss",random_state=seed,n_jobs=2).fit(a,y)
    # Independent inner validation selects epoch count. The outer evaluation stays untouched.
    tr, va = train_test_split(np.arange(len(y)),test_size=.18,stratify=y,random_state=seed)
    inner = preprocessor()
    z_tr = inner.fit_transform(x.iloc[tr]).astype("float32")
    z_va = inner.transform(x.iloc[va]).astype("float32")
    inner_w = dict(zip((0,1),compute_class_weight("balanced",classes=np.array([0,1]),y=y[tr])))
    def ds(z, labels, w=None):
        items = (z, labels.astype("float32"))
        if w is not None:
            items += (np.array([w[i] for i in labels],dtype="float32"),)
        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 1
        return tf.data.Dataset.from_tensor_slices(items).batch(48).with_options(opts)
    net = network(z_tr.shape[1])
    hist = net.fit(ds(z_tr,y[tr],inner_w),validation_data=ds(z_va,y[va]),epochs=100,verbose=0,callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_auc",mode="max",patience=10,restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc",mode="max",factor=.5,patience=5),
    ]).history
    # Keep the checkpoint actually selected by the callbacks and its own training-only transformer.
    return pp, lr, xgb, inner, net, hist, weights


def predict(bundle, x):
    pp, lr, xgb, inner, net, _, _ = bundle
    a = pp.transform(x)
    return [lr.predict_proba(a)[:,1], xgb.predict_proba(a)[:,1],
            net(inner.transform(x).astype("float32"),training=False).numpy().ravel()]


def main():
    import shap
    df = pd.read_csv(ROOT/"data/ibm_attrition.csv")
    assert df.shape == (1470,35) and set(df.Attrition)=={"Yes","No"}
    x, y = df[RAW], (df.Attrition=="Yes").to_numpy(dtype=int)
    dev, test = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    x_dev,y_dev=x.iloc[dev],y[dev]
    oof=np.zeros((len(dev),len(NAMES)))
    folds={name:[] for name in NAMES}
    for k,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(x_dev,y_dev)):
        b=bundle_fit(x_dev.iloc[tr],y_dev[tr],42+k)
        for j,(name,p) in enumerate(zip(NAMES,predict(b,x_dev.iloc[va]))):
            oof[va,j]=p
            folds[name].append(roc_auc_score(y_dev[va],p))
        print("fold",k+1,flush=True)
    selections=[choose(y_dev,p) for p in oof.T]
    bundle=bundle_fit(x_dev,y_dev,72)
    out=ROOT/"models"
    pp,lr,xgb,dnn_pp,net,hist,weights=bundle
    joblib.dump({"baseline_pipeline":pp,"dnn_pipeline":dnn_pp,"lr":lr,"xgb":xgb},out/"pipeline.joblib")
    net.save(out/"attrition.keras")
    test_x=x.iloc[test]
    ptests=predict(bundle,test_x)
    evaluations={}
    for name,(threshold,validation),p in zip(NAMES,selections,ptests):
        evaluations[name]=dict(threshold=threshold, validation=validation,test=measure(y[test],p,threshold,True),
                               default=measure(y[test],p,.5), cv=folds[name])
    threshold=selections[-1][0]
    income=df.MonthlyIncome.iloc[test].to_numpy()
    analysis=[cost(y[test],ptests[-1],income,threshold,s,c) for s in (.1,.3,.5) for c in (300,600,1200)]
    rows={"metadata":{"rows":len(df),"columns":df.shape[1],"positives":int(y.sum()),
                      "test_rows":len(test),"test_positives":int(y[test].sum()),"nulls":int(df.isna().sum().sum()),
                      "dnn_features":int(net.input_shape[-1]),"weights":{str(k):v for k,v in weights.items()}},
          "models":evaluations,"history":hist,"cost":analysis,
          "baseline_cost":[cost(y[test],p,income,t) for p,(t,_) in zip(ptests,selections)],
          "tier_counts":[int((ptests[-1]<threshold/2).sum()),int(((ptests[-1]>=threshold/2)&(ptests[-1]<threshold)).sum()),
                        int((ptests[-1]>=threshold).sum())]}
    # SHAP over encoded features, explaining the DNN score in probability-space.
    encoded=dnn_pp.transform(test_x).astype("float32")
    background=dnn_pp.transform(x_dev.sample(24,random_state=42)).astype("float32")
    feature_labels=list(dnn_pp.steps[-1][1].get_feature_names_out())
    def score(z):
        return net(np.asarray(z,dtype="float32"),training=False).numpy().ravel()
    explainer=shap.PermutationExplainer(score, background, feature_names=feature_labels,seed=42)
    explained=explainer(encoded[:48],max_evals=2*len(feature_labels)+1,silent=True)
    np.savez(out/"shap_values.npz", values=explained.values,data=encoded[:48], names=feature_labels,
             background=background)
    # Raw-column permutation reruns feature engineering, preserving dependent feature relationships.
    rng=np.random.default_rng(42)
    base=roc_auc_score(y[test],ptests[-1])
    values={}
    for c in RAW:
        losses=[]
        for _ in range(8):
            sample=test_x.copy()
            sample[c]=rng.permutation(sample[c].to_numpy())
            losses.append(base-roc_auc_score(y[test],score(dnn_pp.transform(sample))))
        values[c]=[float(np.mean(losses)),float(np.std(losses))]
    rows["permutation"]=values
    profile={"defaults":{k:float(df[k].median()) for k in NUMS} | {k:df[k].mode()[0] for k in CATS},
             "limits":{k:[float(df[k].min()),float(df[k].max())] for k in NUMS},
             "categories":{k:sorted(df[k].unique()) for k in CATS}}
    (out/"profile.json").write_text(json.dumps(profile,indent=2))
    (out/"metrics.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print({k:{x:v for x,v in m["test"].items() if x not in ("roc","pr")} for k,m in evaluations.items()},flush=True)


if __name__=="__main__":
    main()
