"""Exact-context CPU last baseline for the shared five-house validation comparison."""
import sys,json,time,hashlib,datetime
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import train
from casas.evaluate import score_predictions,compute_train_device_stats

def main():
    out=ROOT/"analysis/val_common_scale_epoch6_20261004"
    report=json.loads((out/"comparison.json").read_text())
    f=pd.read_csv(out/"current_epoch6_val_predictions.csv")
    cfg=train.prepare_runtime_paths(train.load_config(str(ROOT/"configs/loo_hh103_per_device_train.yml")))
    dm=train.create_data_module(cfg);dm.setup();ds=dm.val_dataset
    assert not ds.per_device_slot_mode
    names=np.array([n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])],dtype=object)
    means=np.array([dm.value_stats_by_sensor.get(n,(dm.value_mean,dm.value_std))[0] for n in names])
    n=len(f);last=np.empty(n);missing=np.empty(n,dtype=bool)
    cursor=0;max_y=0.;max_t=0.;max_h=0.;start=time.time()
    for i,anchor in enumerate(ds.anchor_indices):
        cs,cv,ct,indices=ds._build_context(anchor,return_indices=True)
        qindices=ds._build_queries(anchor)
        targets=ds._build_targets(qindices)
        mask=targets["mask_reg"].astype(bool)
        qindices=qindices[mask]
        ids=ds.sensor_indices[qindices]
        count=len(ids);part=f.iloc[cursor:cursor+count]
        assert len(part)==count
        assert np.array_equal(names[ids],part.device_name.values)
        max_t=max(max_t,float(np.max(np.abs(ds.timestamps[qindices]-part.query_time.values))))
        max_h=max(max_h,float(np.max(np.abs((ds.timestamps[qindices]-ds.timestamps[anchor])-part.horizon_sec.values))))
        max_y=max(max_y,float(np.max(np.abs(ds.raw_values[qindices].reshape(-1)-part.label.values))))
        # Reverse unique selects last occurrence in the model's actual, truncated context.
        unique,reversepos=np.unique(cs[::-1],return_index=True)
        selected=indices[len(cs)-1-reversepos]
        assert np.all(selected<anchor)
        lookup=np.full(len(names),np.nan)
        lookup[unique]=ds.raw_values[selected].reshape(-1)
        values=lookup[ids];fallback=np.isnan(values)
        last[cursor:cursor+count]=np.where(fallback,means[ids],values)
        missing[cursor:cursor+count]=fallback
        cursor+=count
        if (i+1)%5000==0:print("WINDOWS",i+1,"/",len(ds),"SECONDS",round(time.time()-start,1),flush=True)
    assert cursor==n
    assert max_t<1.01e-6 and max_h<1.01e-6 and max_y<1e-4,(max_t,max_h,max_y)
    stats=compute_train_device_stats(report["reference_train"])
    scores={}
    for name,pred in {"last_device_train_mean_fallback":last,
                     "last_source_global_mean_fallback":np.where(missing,dm.value_mean,last)}.items():
        b=f.copy();b["prediction"]=pred;b["error"]=pred-b.label;b["abs_error"]=b.error.abs()
        score=score_predictions(b,stats)
        assert score["query_identity_hash"]==report["scores"]["current_train_per_device_epoch6"]["query_identity_hash"]
        scores[name]=score
        print("METRICS",name,json.dumps({"raw":score["raw"],"normalized":score["normalized"]}),flush=True)
    np.savez_compressed(out/"last_val_predictions.npz",prediction=last,missing_context=missing)
    result={"checked_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split":report["split"],"num_windows":len(ds),"num_queries":n,
        "fallback_queries":int(missing.sum()),"fallback_fraction":float(missing.mean()),
        "source_global_fallback_mean":dm.value_mean,
        "max_label_difference_vs_model_csv":max_y,"max_query_time_difference":max_t,"max_horizon_difference":max_h,
        "reference_train":report["reference_train"],"reference_train_sha256":report["reference_train_sha256"],
        "context_definition":"Exact Dataset._build_context including house filtering, ordering, truncation and anchor exclusion.",
        "scores":scores}
    (out/"last_comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print("DONE",flush=True)

if __name__=="__main__":main()

