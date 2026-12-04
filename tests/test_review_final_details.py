"""Regression coverage for reviewer-specific calendars, variants and half-life export."""
from types import SimpleNamespace
import math
import numpy as np
import pandas as pd
import pytest
import torch

from iesf.config import load_config
from iesf.evaluation import tables as TB
from iesf.evaluation.interpret import half_life_frame
from iesf.models.pii_tam import PIITAM
from iesf.experiments.runner import build_model
from iesf.training.trainer import fit, forecast_frame
from iesf import pipeline, provenance
from iesf.evaluation import forecasts
from test_models import _toy_data
from test_second_revision import fixture_runs


def test_ccer_market_dates_and_config_override(monkeypatch):
    cfg = load_config()
    assert cfg['evaluation']['ccer_start_by_market'] == {
        'Hubei': '2025-02-05', 'Guangdong': '2025-02-06'}
    # Synthetic weekdays; remove one February trading day for Hubei only.
    runs = fixture_runs()
    hb = [r[r.target_date != '2025-02-07'].reset_index(drop=True) for r in runs]
    monkeypatch.setattr(TB, 'load_runs', lambda c, m, v: hb if m == 'Hubei' else runs)
    for remove_config in (False, True):
        if remove_config:
            cfg['evaluation'].pop('ccer_start_by_market')
        t = TB.table_ccer_window(cfg, ['Hubei', 'Guangdong'], ['Numeric'])
        assert t.N.tolist() == [41, 21, 41, 21]
        assert t['N matches'].all()
        assert t['Requested start'].tolist() == ['2025-02-05','2025-03-06','2025-02-06','2025-03-06']
    cfg['evaluation']['ccer_start_by_market'] = {'Guangdong': '2025-02-05'}
    g = TB.table_ccer_window(cfg, ['Guangdong'], ['Numeric'])
    assert g.N.tolist() == [42, 21] and not g.iloc[0]['N matches']


def test_default_component_models_and_seed_statistics(monkeypatch):
    cfg = load_config(); calls = []
    def load(c, m, v):
        calls.append(v); return fixture_runs()
    monkeypatch.setattr(TB, 'load_runs', load)
    t = TB.table_per_component_errors(cfg, ['Hubei'])
    expected = ['IESF-Net','Abl-NoText-S1','Abl-NoText-S2','Abl-NoText-S3','Win-Uniform30',
                'Abl-Uniform30-NoText-S1','Abl-Uniform30-NoText-S2','Abl-Uniform30-NoText-S3']
    assert calls == expected and list(t.Model.unique()) == expected
    assert len(t) == 40 and t.runs.eq(5).all()
    assert np.allclose(t[t.Component == 'Total reconstruction'].RMSE, 3.)
    assert np.allclose(t[t.Component == 'Total reconstruction'].RMSE_sd, np.std([1,2,3,4,5],ddof=1))
    bad = fixture_runs(); bad[-1] = bad[-1].drop(columns='component_4_true')
    monkeypatch.setattr(TB,'load_runs',lambda *a:bad)
    with pytest.raises(ValueError, match='missing native component'):
        TB.table_per_component_errors(cfg,['Hubei'],['IESF-Net'])


def test_quiet_origin_boundary_and_no_memory_models(tmp_path, monkeypatch):
    cfg = load_config(); md, _ = _toy_data(); ix = md.partition.targets('test')
    # Force the Friday cutoff / Monday target transition on an irregular calendar.
    md.dates = pd.bdate_range(end='2025-11-25', periods=md.n_obs).to_numpy(dtype='datetime64[D]')
    md.arrays['doc_avail'][ix-1] = 0
    md.arrays['doc_avail'][md.dates == np.datetime64('2025-11-14')] = 1
    path = tmp_path/'Toy.npz'; md.save(path)
    monkeypatch.setattr(provenance,'require_processed',lambda *a:path)
    frames = [pd.DataFrame({'seed':s,'target_index':ix,'target_date':md.dates[ix].astype(str),
                            'origin_date':md.dates[ix-1].astype(str),'actual':md['close'][ix],
                            'origin_price':md['close'][ix-1],'prediction':md['close'][ix-1]+.1})
              for s in cfg['seeds']['evaluation']]
    calls=[]
    def load(c,m,v):
        calls.append(v);return frames
    monkeypatch.setattr(TB,'load_runs',load)
    t=TB.table_quiet_subgroups(cfg,['Toy'])
    assert calls==['Numeric','Abl-NoMemory','Rep-PIIAttr','Bidirectional','IESF-Net']
    post=t[t.Subset=='Post-inventory']
    assert post['Date basis'].eq('origin_date').all()
    assert post['Post-cutoff targets with in-inventory origin N'].eq(1).all()
    assert (post['Post-inventory target N']-post.N).eq(1).all()
    assert post['Post-inventory origin N'].equals(post.N)
    assert post['First origin'].eq('2025-11-17').all() and post['First target'].eq('2025-11-18').all()
    quiet=t[t.Subset=='Within inventory, no new text']
    assert quiet.N.eq(((md.dates[ix-1]<=np.datetime64('2025-11-14')) & (md['doc_avail'][ix-1]==0)).sum()).all()


def test_half_life_scalar_pooled_and_current_seven_rates():
    cfg=load_config(); cats=cfg['pii']['categories']
    standard=PIITAM(pooled_memory=False)
    cur=half_life_frame(SimpleNamespace(pii_tam=standard),cats,'Toy',11)
    assert cur.category.tolist()==cats and len(cur)==7
    tam=PIITAM(pooled_memory=True)
    model=SimpleNamespace(pii_tam=tam)
    assert tam.gamma.shape==(1,)
    pooled=half_life_frame(model,cats,'Toy',11)
    assert pooled.category.tolist()==['Pooled'] and len(pooled)==1
    assert np.allclose(pooled['lambda']*pooled.half_life, math.log(2))
    tam.pooled_memory=False
    with pytest.raises(ValueError,match='Category labels'):
        half_life_frame(model,cats,'Toy',11)


def test_trainer_real_native_columns_and_trainable_count():
    cfg=load_config(); md,data=_toy_data(); hp=cfg['iesf']['defaults']|{'d_model':16,'ff_dim':32,'batch_size':16}
    model=build_model(cfg,'Abl-FrozenDecay',hp,md)
    result=fit(model,data,hp,cfg['optim']|{'max_epochs':1},11,log_every=0)
    assert result.n_params==sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert result.n_params<sum(p.numel() for p in model.parameters())
    frame=forecast_frame(model,data,'test',{'seed':11},md.dates)
    pred=[f'component_{k}_pred' for k in range(1,5)]; true=[f'component_{k}_true' for k in range(1,5)]
    assert set(pred+true+['target_index','target_date','origin_price','actual','prediction']).issubset(frame)
    np.testing.assert_allclose(frame[pred].sum(axis=1),frame.prediction,atol=1e-7)
    np.testing.assert_allclose(frame[true].sum(axis=1),frame.actual,atol=1e-5)


def test_pipeline_statistics_wires_full_lists_and_config(tmp_path,monkeypatch):
    cfg=load_config(); cfg['paths']['output_dir']=str(tmp_path)
    calls={}
    names=['table7','format_table7','table8','tables9_10','tables_c','table_external_comparisons','table11',
           'variant_metrics','with_increase','format_variant_metrics','table16','format_table16','tableA2','core_repeats',
           'table_ccer_window','table_quiet_subgroups','table_per_component_errors','paired_family']
    def stub(name):
        def call(*args,**kwargs):
            calls.setdefault(name,[]).append((args,kwargs));return pd.DataFrame()
        return call
    for name in names: monkeypatch.setattr(TB,name,stub(name))
    monkeypatch.setattr(forecasts,'squared_losses',lambda *a,**k:None)
    pipeline.stage_statistics(cfg)
    assert calls['table_quiet_subgroups'][0][1]['models']==TB.QUIET_MODELS
    assert calls['table_per_component_errors'][0][1]['models']==TB.COMPONENT_MODELS
    assert calls['table_ccer_window'] and calls['table_external_comparisons']
    assert set(cfg['experiments']['families']['external'])=={'Ext-CEEMDAN-LSTM','Ext-CEEMDAN-TCN-LSTM','Ext-CEEMDAN-News-LSTM','Ext-MM-iTransformer'}
    suites=cfg['experiments']['suites']
    assert set(TB.QUIET_MODELS).issubset(set(suites['main']['variants'])|set(suites['ablation']['variants'])|set(suites['representation']['variants']))
    assert set(TB.COMPONENT_MODELS).issubset(set(suites['main']['variants'])|set(suites['ablation']['variants'])|set(suites['window']['variants']))
    assert all(suites[x]['repeat_seeds'] for x in ('main','representation','ablation','window'))
