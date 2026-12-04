"""Synthetic regression tests of the second-review features; no empirical data required."""
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iesf.config import load_config
from iesf.models.pii_tam import PIITAM
from iesf.models.iesf_net import restore
from iesf.experiments.runner import build_model
from iesf.experiments.registry import variant_spec
from iesf.evaluation import tables as TB
from iesf.evaluation.interpret import half_life_frame, origin_range
from iesf.benchmarks.neural import ExternalComponentBench, EXTERNAL_ARCHS, fit_external
from test_models import _toy_data


def test_fixed_and_forward_fill_exact():
    attr = torch.zeros(14, 7, 16); attr[1, 0] = 2
    new = torch.zeros(14, 7); new[1, 0] = 1
    age = torch.zeros_like(new); dt = torch.ones(14); dt[0] = 0
    av = (new.amax(1).cumsum(0)>0).float()
    for mode, end in [("forward_fill", 2.), ("fixed_decay", 1.)]:
        tam = PIITAM(pii_mode=mode, half_life=3)
        _, states = tam(attr, new, age, dt, av, return_states=True)
        torch.testing.assert_close(states[13, 0], torch.full((16,), end))
        assert not tam.gamma.requires_grad
        assert torch.isinf(tam.half_lives()).all() if mode == "forward_fill" else torch.allclose(tam.half_lives(), torch.full((7,), 12.))
        assert not states[0].any()


@pytest.mark.parametrize("name", ["Rep-PIIForwardFill", "Rep-PIIFixedDecay", "Abl-FrozenDecay", "Abl-PooledMemory", "Abl-SharedEncoder-ParamMatched", "Abl-Uniform30-NoText-S1", "Abl-Uniform30-NoText-S2", "Abl-Uniform30-NoText-S3"])
def test_actual_runner_flags_and_native_predictions(name):
    md, data = _toy_data(); cfg = load_config(); hp = cfg["iesf"]["defaults"] | {"d_model":16, "ff_dim":32}
    model = build_model(cfg, name, hp, md).eval()
    spec = variant_spec(name)
    assert model.cfg.pii_mode == spec["pii_mode"] and not model.cfg.residual_anchor
    assert model.cfg.pooled_memory == spec["pooled_memory"]
    assert model.cfg.frozen_decay == spec["frozen_decay"]
    if name == "Abl-FrozenDecay":
        assert not model.pii_tam.gamma.requires_grad
    if name == "Abl-PooledMemory":
        assert isinstance(model.pii_tam.cell, torch.nn.GRU)
        assert (model.pii_tam.cell.input_size, model.pii_tam.cell.hidden_size) == (17, 112)
    if name == "Abl-SharedEncoder-ParamMatched":
        assert model.numeric_encoder(0) is model.numeric_encoder(3)
        assert model.numeric_encoder(0).num_layers == 3
    ix = torch.tensor([100, 110]); r = model(data, ix)
    torch.testing.assert_close(model(data, ix, return_components=True), restore(r, data))
    r.square().mean().backward()
    assert model.count_trainable_params() == sum(p.numel() for p in model.parameters() if p.requires_grad)
    if name == "Abl-FrozenDecay":
        assert model.pii_tam.gamma.grad is None
    # Perturb all future calendar arrays while holding trained statistics fixed.
    with torch.no_grad():
        for key, val in data.t.items():
            if val.ndim and val.shape[0] == md.n_obs:
                val[110:] += 100
        torch.testing.assert_close(model(data, ix), r.detach())


@pytest.mark.parametrize("arch", EXTERNAL_ARCHS)
def test_external_runner_prefix_and_training(arch):
    md, data = _toy_data(); cfg = load_config();
    model = ExternalComponentBench(arch, 10, 16, sem_dim=md["sem"].shape[1], csi_dim=md["csi"].shape[1], ff_dim=32).eval()
    ix = torch.tensor([100, 110]); r = model(data, ix)
    for key in ("X_std", "R_std", "sem", "csi", "doc_avail"):
        data[key][110:] += 5
    torch.testing.assert_close(model(data, ix), r)
    hp = {"lookback":10, "width":16, "dropout":0., "lr":.001, "weight_decay":0., "batch_size":16}
    splits = {s: md.partition.targets(s) for s in ("train", "val", "test")}
    preds, count = fit_external(arch, md, splits, hp, {"ff_dim":32}, cfg["optim"] | {"max_epochs":1}, 11, "cpu")
    assert count > 0 and all(np.isfinite(preds[s]).all() and len(preds[s]) == len(ix) for s, ix in splits.items())


def fixture_runs():
    dates = pd.bdate_range('2025-02-05', '2025-04-03').append(pd.bdate_range('2025-11-12','2025-11-19'))
    n = len(dates); actual = 20 + np.arange(n, dtype=float); prev = actual - 1
    rows = []
    for j, seed in enumerate([11,23,37,53,71]):
        f = pd.DataFrame({"target_index":np.arange(n)+1, "target_date":dates.astype(str), "origin_date":(dates-pd.Timedelta(days=1)).astype(str), "actual":actual, "origin_price":prev, "prediction":actual + (-1)**j*(j+1), "seed":seed})
        for k in range(1,5):
            f[f"component_{k}_true"] = actual/4
            f[f"component_{k}_pred"] = f.prediction/4
        rows.append(f)
    return rows


def test_tables_mean_sd_alias_relative_and_components(monkeypatch):
    cfg = load_config(); runs = fixture_runs()
    def get(c,m,model):
        if model == "Rep-PIIMemory":
            pytest.fail("alias must not load its own forecasts")
        return runs
    monkeypatch.setattr(TB,"load_runs",get)
    v = TB.variant_metrics(cfg,["Hubei"],["Rep-PIIMemory","Bidirectional"])
    assert v.RMSE.tolist()==[3.,3.] and np.allclose(v.RMSE_sd,np.std([1,2,3,4,5],ddof=1))
    assert v.Relative_RMSE.tolist()==[3.,3.] and v.runs.tolist()==[5,5]
    assert v["Run source"].tolist()==["Bidirectional"]*2
    assert TB.table16(cfg,["Hubei"]).iloc[0]["IESF-Net RMSE"] == 3
    c = TB.table_per_component_errors(cfg,["Hubei"],["IESF-Net"])
    assert np.allclose(c.RMSE,[.75,.75,.75,.75,3.])
    w = TB.table_ccer_window(cfg,["Hubei"],["IESF-Net"])
    assert len(w)==2 and w["N matches"].tolist()==[False,True] # synthetic weekdays, not exchange holiday calendar
    monkeypatch.setattr(TB,"load_runs",lambda *a:runs[:2])
    with pytest.raises(ValueError,match="incomplete"):
        TB.variant_metrics(cfg,["Hubei"],["Bidirectional"])


def test_origin_dates_and_half_lives_export():
    cfg=load_config(); md,data=_toy_data(); hp=cfg["iesf"]["defaults"] | {"d_model":16,"ff_dim":32}
    model=build_model(cfg,"IESF-Net",hp,md)
    f=half_life_frame(model,cfg["pii"]["categories"],"Toy",11)
    assert len(f)==7 and np.allclose(f["lambda"]*f.half_life,math.log(2))
    x=origin_range(np.array([100,110]),md.dates)
    assert x["origin_dates"]==[str(md.dates[99]),str(md.dates[109])]


def test_quiet_subgroups_and_b2_exports(tmp_path, monkeypatch):
    from iesf import provenance, pipeline
    from iesf.evaluation import forecasts
    md, _ = _toy_data(); cfg = load_config()
    # Shift calendar so test origins straddle the specified inventory end.
    md.dates = np.arange(np.datetime64('2025-11-09')-np.timedelta64(130,'D'), np.datetime64('2025-11-09')+np.timedelta64(10,'D'))
    ix = md.partition.targets('test'); n = len(ix)
    md.arrays['doc_avail'][ix-1] = 0
    md.arrays['doc_avail'][ix[0]-1] = 1
    cfg['markets']={'Toy':{'splits':[30,10,10], 'test_start':None}}; cfg['primary_markets']=['Toy']; cfg['secondary_markets']=[]
    cfg['paths']['processed_dir']=str(tmp_path); cfg['paths']['output_dir']=str(tmp_path/'output')
    path=tmp_path/'Toy.npz'; md.save(path)
    monkeypatch.setattr(provenance, 'require_processed', lambda *a:path)
    frames=[]
    for seed in cfg['seeds']['evaluation']:
        frames.append(pd.DataFrame({'seed':seed,'target_index':ix,'target_date':md.dates[ix].astype(str), 'origin_date':md.dates[ix-1].astype(str),
                'actual':md['close'][ix],'origin_price':md['close'][ix-1],'prediction':md['close'][ix-1]+.1}))
    monkeypatch.setattr(TB,'load_runs',lambda *a:frames)
    res=TB.table_quiet_subgroups(cfg,['Toy'],['Numeric'])
    mask=(md.dates[ix-1] <= np.datetime64('2025-11-14')) & (md['doc_avail'][ix-1]==0)
    assert res.N.tolist()==[int(mask.sum()),int((md.dates[ix-1]>np.datetime64('2025-11-14')).sum())]
    assert {'RMSE','MAE','sMAPE','RMSE_sd'}.issubset(res.columns)
    monkeypatch.setattr(forecasts,'load_series',lambda *a:frames[0])
    pipeline.stage_checks(cfg)
    out=tmp_path/'output'/'audit'
    assert pd.read_csv(out/'appendix_B2_timing.csv').shape[0]==3
    assert pd.read_csv(out/'appendix_B2_partition.csv').iloc[0].n_test==n
    assert pd.read_csv(out/'appendix_B2_reconstruction.csv').iloc[0].max_abs_error < 1e-6
    assert (out/'appendix_B2_consistency.json').is_file()


def test_random_walk_placebo_actual_kernel(tmp_path):
    pytest.importorskip('PyEMD')
    from iesf.evaluation.placebo import random_walk_placebo
    cfg=load_config('configs/smoke.yaml',['reserve=12','decomposition.trials=2','decomposition.history_cap=32',
        'optim.max_epochs=1','optim.patience=1','optim.device=cpu','iesf.defaults.lookbacks=[3,5,8,12]',
        'iesf.defaults.d_model=16','iesf.defaults.ff_dim=32','iesf.defaults.batch_size=16'])
    cfg['markets']={'Hubei':{'splits':[28,10,10],'test_start':None}}
    cfg['paths']['raw_dir']=str(tmp_path/'raw'); cfg['paths']['output_dir']=str(tmp_path/'output')
    prices=tmp_path/'raw'/'prices'; prices.mkdir(parents=True)
    pd.DataFrame({'date':pd.date_range('2024-01-01',periods=60),'close':np.ones(60)*30}).to_csv(prices/'Hubei_observed_prices.csv',index=False)
    r=random_walk_placebo(cfg,'Hubei',20261130)
    assert r['sigma']==1.037 and r['n_runs']==2 and np.isfinite(r['Numeric RMSE mean'])
    assert r['max_abs_observed_reconstruction_error']<1e-8
    assert r['DM on date-wise mean squared losses']['N']==10


def test_seed_paired_reductions_are_not_ratios_of_pooled_rmse(monkeypatch):
    cfg=load_config(); a=fixture_runs(); b=[r.copy() for r in a]
    for j, r in enumerate(b):
        r['prediction'] = r['actual']+2.0
    monkeypatch.setattr(TB,'load_runs',lambda c,m,model: a if model=='Numeric' else b)
    t=TB.table16(cfg,['Hubei']).iloc[0]
    expected=100*(1-2/np.arange(1.,6.))
    assert t['RMSE reduction (%)']==pytest.approx(expected.mean())
    assert t['RMSE reduction (%)_sd']==pytest.approx(expected.std(ddof=1))
    v=TB.with_increase(TB.variant_metrics(cfg,['Hubei'],['IESF-Net','Numeric']))
    assert v.loc[v.Variant=='Numeric','Increase (%)'].iloc[0]==pytest.approx((100*(np.arange(1.,6.)/2-1)).mean())
