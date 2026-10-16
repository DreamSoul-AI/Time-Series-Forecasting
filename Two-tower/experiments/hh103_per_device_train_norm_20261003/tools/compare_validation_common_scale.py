"""Compare frozen current-best validation predictions with prior LOO runs in raw and common train-std units."""
import os, sys, json, hashlib, shutil, time, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train
from casas.evaluate import score_predictions, compute_train_device_stats

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def main():
    torch.set_num_threads(2)
    out=ROOT / "analysis/val_common_scale_epoch6_20261004"
    out.mkdir(parents=True, exist_ok=False)
    source=ROOT / "output/loo_hh103_per_device_train/checkpoints/best_model.pt"
    before=sha(source)
    snap=out / "current_best_snapshot.pt"
    shutil.copy2(source,snap)
    assert sha(snap)==before==sha(source), "Checkpoint changed during copy"
    ckpt=torch.load(snap,map_location="cpu",weights_only=False)
    epoch=int(ckpt["epoch"])
    assert epoch==6, f"Expected reviewed epoch 6, got {epoch}"
    print("SNAPSHOT",epoch,before,flush=True)
    cfg=train.prepare_runtime_paths(train.load_config(str(ROOT/"configs/loo_hh103_per_device_train.yml")))
    train.set_random_seed(int(cfg["control"]["seed"]))
    # Only the separate inference process's CPU loader workers are reduced.
    cfg["dataset"]["num_workers"]=2
    cfg["control"]["num_workers"]=2
    dm=train.create_data_module(cfg)
    dm.setup()
    cfg["model"]["num_sensors"]=len(dm.sensor_vocab)
    names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda p:p[1])]
    cfg["model"]["semantic_device_names"]=names
    device=torch.device("cuda")
    model=train.create_model(cfg,device)
    model.load_state_dict(ckpt["model_state_dict"],strict=True)
    del ckpt
    model.eval()
    print("INFERENCE",len(dm.val_dataset),"windows",flush=True)
    t=time.time()
    preds,labels,meta=train.collect_split_predictions(model,dm.val_dataloader(),device)
    ids=meta["device_ids"]
    kwargs={}
    if "norm_means" in meta: kwargs={"norm_mean":meta["norm_means"],"norm_std":meta["norm_stds"]}
    rawp=dm.inverse_transform_values(preds,ids,**kwargs)
    rawy=dm.inverse_transform_values(labels,ids,**kwargs)
    frame=pd.DataFrame({"index":np.arange(len(preds)), "query_time":meta["query_times"],
        "device_id":ids,"device_name":[names[i] for i in ids],"horizon_sec":meta["horizons"],
        "label":rawy,"prediction":rawp})
    frame["error"]=frame.prediction-frame.label
    frame["abs_error"]=frame.error.abs()
    newcsv=out/"current_epoch6_val_predictions.csv"
    frame.to_csv(newcsv,index=False,float_format="%.6f")
    print("INFERENCE_DONE",len(frame),"points",time.time()-t,"sec",flush=True)
    del model,dm,preds,labels,meta,frame
    torch.cuda.empty_cache()
    ref=Path(cfg["dataset"]["data_dir"])/cfg["dataset"]["train_csv"]
    stats=compute_train_device_stats(ref)
    current=pd.read_csv(newcsv)
    oldroot=Path("/root/serverC_two_tower/output/exp_strict_hh103_tail_ctx_20260924")
    cases={"current_train_per_device_epoch6":newcsv,
           "old_context_per_device_best":oldroot/"loo_hh103_semantic/best_model_val_predictions.csv",
           "old_source_global_best":oldroot/"loo_hh103_semantic_globalnorm/best_model_val_predictions.csv"}
    results={}
    align={}
    for name,p in cases.items():
        print("SCORING",name,flush=True)
        f=pd.read_csv(p)
        assert len(f)==len(current)
        assert np.array_equal(f.device_name.values,current.device_name.values)
        for col in ["query_time","horizon_sec"]:
            assert np.allclose(f[col],current[col],atol=1.01e-6,rtol=0), col
        err=float(np.max(np.abs(f.label.values-current.label.values)))
        assert err<1e-4, err
        align[name]={"rows":len(f),"max_raw_label_difference":err,"ordered_query_identity_matches":True}
        score=score_predictions(f,stats)
        (out/(name+"_score.json")).write_text(json.dumps(score,ensure_ascii=False,indent=2))
        results[name]=score
        print("METRICS",name,json.dumps({k:score[k] for k in ["raw","normalized"]},ensure_ascii=False),flush=True)
    report={"checked_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "split":"same five-source-house validation, not hh103 test",
        "current_checkpoint_epoch":epoch,"current_checkpoint_sha256":before,
        "reference_train":str(ref),"reference_train_sha256":sha(ref),
        "normalization_definition":"raw error / each source device population std from source tail30 train; same reference for all",
        "current_model_is_interim":True,"alignment":align,
        "files":{k:{"path":str(p),"sha256":sha(p)} for k,p in cases.items()},
        "scores":results}
    (out/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("DONE",out,flush=True)

if __name__=="__main__": main()

