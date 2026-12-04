"""Regression tests for the causal-integrity revision (synthetic fixtures only)."""
from pathlib import Path
import copy
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iesf.config import load_config
from iesf.data.corpus import load_corpus, deduplicate, align_documents
from iesf.data.alignment import market_cutoffs, assign_to_calendar, to_timestamp
from iesf.text.pii_extractor import consolidate, extract_corpus
from iesf.text.pii_register import build_pii_arrays, validate_external_actions
from iesf.utils import write_jsonl


def candidate(doc='a', availability='2024-01-02T10:00:00+08:00', markets=('Hubei',), **kw):
    return dict(canonical_action_id='same-action', document_id=doc, availability=availability,
                categories=['Allocation'], mechanisms={'Allocation': 'unspecified'}, markets=list(markets),
                scope='local', issuer='test', issuer_tier='regulator', instrument='test', effective_date=None,
                confidence=.5, candidate_type='Allocation', evidence='synthetic', **{}) | kw


def document(doc='a', time='2024-01-02T10:00:00+08:00', markets=('Hubei',), **kw):
    return dict(document_id=doc, title='配额分配通知', body='生态环境厅发布通知，增加碳排放配额分配。',
                publish_datetime=time, markets=list(markets), issuer='生态环境厅', publisher='生态环境厅') | kw


def test_future_action_attributes_and_markets_cannot_backfill():
    cfg = load_config()
    dates = pd.date_range('2024-01-02', periods=4)
    first = candidate()
    late = candidate('b', '2024-01-04T10:00:00+08:00', ('Hubei', 'Guangdong'),
                     categories=['Allocation','Finance'], mechanisms={'Allocation':'increase','Finance':'increase'},
                     confidence=.9, effective_date='2024-02-01')
    before = consolidate(pd.DataFrame([first]))
    after = consolidate(pd.DataFrame([first, late]))
    hb = next(a for a in after if a['markets'] == ['Hubei'])
    gd = next(a for a in after if a['markets'] == ['Guangdong'])
    assert hb == before[0]
    assert gd['availability'] == pd.Timestamp(late['availability']).tz_convert('UTC').isoformat()
    x = build_pii_arrays(before, 'Hubei', dates, cfg)
    y = build_pii_arrays(after, 'Hubei', dates, cfg)
    for k in x.keys() - {'events'}:
        np.testing.assert_array_equal(x[k], y[k])
    assert y['pii_new'].sum() == 1
    other = build_pii_arrays(after, 'Guangdong', dates, cfg)
    assert other['pii_new'][:2].sum() == 0 and other['pii_new'][2].sum() == 2


def test_equal_timestamp_evidence_and_timezone_order():
    a = candidate('a', '2024-01-02T10:00:00+08:00')
    b = candidate('b', '2024-01-02T02:00:00Z', confidence=.8)
    c = candidate('c', '2024-01-02T03:00:00Z', confidence=1.)
    result = consolidate(pd.DataFrame([c,b,a]))[0]
    assert result['confidence'] == .8
    assert result['supporting_document_ids'] == ['a','b']


def test_support_document_future_or_unknown_is_not_counted():
    cfg = load_config()
    dates = pd.date_range('2024-01-02', periods=2)
    a = candidate() | {'supporting_documents':[
        {'document_id':'a','availability':'2024-01-02T14:00:00+08:00'},
        {'document_id':'b','availability':'2024-01-04T14:00:00+08:00'},
        {'document_id':'c','availability':None}, {'document_id':'d','availability':'bad'},
        {'document_id':'e','availability':'2024-01-02T15:00:01+08:00'}]}
    out = build_pii_arrays([a], 'Hubei', dates, cfg)
    assert out['pii_attr'][0,0,-1] == pytest.approx(np.log1p(1))


def test_duplicate_scope_is_not_backdated(tmp_path):
    path = tmp_path / 'docs.jsonl'
    a = document()
    b = document('b', '2024-01-04T10:00:00+08:00', ('Guangdong',))
    write_jsonl([a,b], path)
    docs = load_corpus(path)
    full = deduplicate(docs)
    assert len(full) == 1 and full.iloc[0]['markets'] == ['Hubei']
    dates = pd.date_range('2024-01-02', periods=4)
    assert len(align_documents(full,'Guangdong',dates,'15:00','+08:00')) == 0
    first = deduplicate(docs.iloc[:1])
    assert full.iloc[0]['markets'] == first.iloc[0]['markets']


def test_publication_lower_bound_and_eod(tmp_path):
    path = tmp_path / 'docs.jsonl'
    write_jsonl([document(time='2024-01-02', date_only_publish_flag=True,
                          availability='2024-01-02T08:00:00+08:00')], path)
    d = load_corpus(path)
    cut = market_cutoffs(['2024-01-02','2024-01-03'])
    assert assign_to_calendar(d['availability_ts'],cut).tolist() == [1]
    assert pd.isna(to_timestamp('not a date'))


def test_external_register_provenance_required(tmp_path):
    p = tmp_path / 'docs.jsonl'; write_jsonl([document()],p)
    docs = load_corpus(p); cfg = load_config(); a = candidate()
    with pytest.raises(ValueError,match='attributes_as_of'):
        validate_external_actions([a],cfg,docs)
    a |= {'attributes_as_of':a['availability'], 'supporting_documents':[{'document_id':'a','availability':a['availability']}]}
    assert validate_external_actions([a],cfg,docs)[0]['supporting_document_ids'] == ['a']
    a['supporting_documents'][0]['availability']='2024-01-03T10:00:00+08:00'
    with pytest.raises(ValueError,match='later'):
        validate_external_actions([a],cfg,docs)


def test_seed_before_model_init_train_and_tune(monkeypatch):
    from iesf.experiments import runner
    cfg=load_config(); cfg['seeds']['tuning']=[11]
    monkeypatch.setattr(runner,'load_market',lambda *a:(object(),object()))
    monkeypatch.setattr(runner,'build_model',lambda *a:torch.nn.Linear(4,3))
    from types import SimpleNamespace
    captured=[]
    def fit(model,*args,**kwargs):
        captured.append(model.weight.detach().clone()); return SimpleNamespace(model=model,best_val_rmse=1.,n_params=15)
    monkeypatch.setattr(runner,'fit',fit)
    hp=cfg['iesf']['defaults']
    torch.manual_seed(123); runner.train_and_forecast(cfg,'Hubei','Numeric',11,hp=hp,splits=(),save=False)
    torch.manual_seed(987); runner.train_and_forecast(cfg,'Hubei','Numeric',11,hp=hp,splits=(),save=False)
    assert torch.equal(*captured)
    monkeypatch.setattr(runner,'run_tpe',lambda space,objective,*a,**kw: objective({}))
    torch.manual_seed(888); runner.tune_variant(cfg,'Hubei','Numeric')
    assert torch.equal(captured[0],captured[-1])


def test_alias_and_no_seed_fallback(tmp_path,monkeypatch):
    from iesf.experiments.runner import run_dir
    from iesf.experiments.registry import variant_spec
    from iesf.evaluation.forecasts import load_series
    from iesf import provenance
    cfg=load_config(); cfg['paths']['output_dir']=str(tmp_path)
    monkeypatch.setattr(provenance,'ensure_run_context',lambda *a:None)
    assert variant_spec('Rep-PIIMemory')==variant_spec('Bidirectional')
    assert run_dir(cfg,'forecasts','Hubei','Rep-PIIMemory',11)==run_dir(cfg,'forecasts','Hubei','Bidirectional',11)
    p=run_dir(cfg,'forecasts','Hubei','Bidirectional',23); p.mkdir(parents=True)
    pd.DataFrame({'prediction':[1]}).to_csv(p/'test_predictions.csv',index=False)
    with pytest.raises(FileNotFoundError,match='Required seed'):
        load_series(cfg,'Hubei','Rep-PIIMemory')
    p=run_dir(cfg,'forecasts','Hubei','Bidirectional',11); p.mkdir(parents=True)
    pd.DataFrame({'prediction':[2]}).to_csv(p/'test_predictions.csv',index=False)
    pd.testing.assert_frame_equal(load_series(cfg,'Hubei','Rep-PIIMemory'),load_series(cfg,'Hubei','Bidirectional'))


def test_cache_fingerprint_changes_and_stale_chunks_rebuilt(tmp_path,monkeypatch):
    from iesf.decomposition import ceemdan as c
    cfg=load_config()['decomposition']; cfg['n_jobs']=1
    calls=[]
    monkeypatch.setattr(c,'version',lambda _: 'test-double-version')
    def fake(t,close,dcfg):
        calls.append(t); return t,[],[],float(close[t])
    monkeypatch.setattr(c,'_one_origin',fake)
    y=np.arange(8,dtype=float)+10
    a=c.build_origin_archive(y,cfg,cache_dir=tmp_path,chunk=4,market='Hubei')
    assert len(calls)==8
    c.build_origin_archive(y,cfg,cache_dir=tmp_path,chunk=4,market='Hubei')
    assert len(calls)==8
    b=c.build_origin_archive(y,{**cfg,'history_cap':128},cache_dir=tmp_path,chunk=4,market='Hubei')
    assert len(calls)==16
    y[-1]+=1
    b=c.build_origin_archive(y,{**cfg,'history_cap':128},cache_dir=tmp_path,chunk=4,market='Hubei')
    assert len(calls)==24 and b.residual[-1]==y[-1]
    c.build_origin_archive(y,{**cfg,'history_cap':128},cache_dir=tmp_path,chunk=4,market='Guangdong')
    assert len(calls)==32


def test_decomposition_error_propagates(monkeypatch):
    from iesf.decomposition import ceemdan as c
    def fail(*a,**kw): raise RuntimeError('test failure')
    monkeypatch.setattr(c,'decompose_prefix',fail)
    with pytest.raises(RuntimeError,match='test failure'):
        c._one_origin(2,np.ones(4),load_config()['decomposition'])


def test_raw_text_to_model_prefix(tmp_path):
    """Raw future document removal must leave earlier features AND forecast unchanged."""
    from iesf.text.encoders import HashingSemanticEncoder, LexiconSentimentEncoder
    from iesf.text.daily import daily_mean, daily_csi, doc_availability
    from iesf.models.iesf_net import IESFNet, IESFConfig
    from iesf.data.dataset import MarketData
    from iesf.data.prices import Partition
    cfg=load_config(); dates=pd.date_range('2024-01-01',periods=100)
    p=tmp_path/'docs.jsonl'
    a=document(time=dates[10].isoformat()+'+08:00')
    # Later duplicate changes scope; new policy and news appear beyond protected cutoff.
    b=document('b',dates[90].isoformat()+'+08:00',('Guangdong',))
    c=document('c',dates[91].isoformat()+'+08:00',body='生态环境厅发布通知，减少碳排放配额分配。')
    y=20+np.arange(100)*.01
    def build(records):
        write_jsonl(records,p); docs=deduplicate(load_corpus(p)); d=align_documents(docs,'Hubei',dates,'15:00','+08:00')
        idx=d['origin_index'].to_numpy(np.int64)
        sem=HashingSemanticEncoder().encode(d['title'].tolist(),d['body'].tolist())
        sent=LexiconSentimentEncoder().encode(d['title'].tolist(),d['body'].tolist())
        pii=build_pii_arrays(consolidate(extract_corpus(docs,list(cfg['markets']))),'Hubei',dates,cfg)
        return {'close':y, 'R':np.column_stack([np.zeros((100,3)),y]),'X_raw':np.column_stack([y,y*0,y*0,y*0]),
                'sem':daily_mean(sem,idx,100),'csi':daily_csi(sent,idx,100),'doc_avail':doc_availability(idx,100),
                **{k:v for k,v in pii.items() if k!='events'}}
    x,z=build([a]),build([a,b,c])
    for k in x:
        np.testing.assert_array_equal(x[k][:90],z[k][:90])
    assert z['doc_avail'][91]==1
    assert x['pii_new'].sum() > 0
    part=Partition(100,10,65,10,15)
    model=IESFNet(IESFConfig(lookbacks=(5,10,15,20))).eval()
    with torch.no_grad():
        pred=[model(MarketData('Hubei',dates.to_numpy(),q,part).tensors(),torch.tensor([90])) for q in (x,z)]
    torch.testing.assert_close(*pred,atol=1e-6,rtol=1e-6)


def test_provenance_detects_mutation(tmp_path):
    from iesf.provenance import signature, write_manifest, valid_manifest
    x=tmp_path/'input'; y=tmp_path/'output'; m=tmp_path/'manifest.json'
    x.write_text('a'); y.write_text('b'); key=signature({'p':1},[x]); write_manifest(m,key,[y])
    assert valid_manifest(m,key,[y])
    x.write_text('changed'); assert not valid_manifest(m,signature({'p':1},[x]),[y])
    y.write_text('changed'); assert not valid_manifest(m,key,[y])


def test_small_pipeline_with_real_decomposition_kernel(tmp_path):
    """Synthetic end-to-end path: uses installed PyEMD, mock text encoders, one training epoch."""
    pytest.importorskip('PyEMD')
    from iesf import pipeline as P
    from iesf.data.synthetic import make_market, make_documents
    from iesf.evaluation import leakage as L
    from iesf.experiments.runner import train_and_forecast, load_trained
    from iesf.evaluation.forecasts import load_series
    cfg = load_config('configs/smoke.yaml', ['reserve=12','decomposition.trials=2','decomposition.history_cap=32',
        'optim.max_epochs=1','optim.patience=1','optim.device=cpu','iesf.defaults.lookbacks=[3,5,8,12]',
        'iesf.defaults.d_model=16','iesf.defaults.ff_dim=32','iesf.defaults.batch_size=16'])
    cfg['markets'] = {'SynA':{'product':'SYNA','splits':[28,10,10],'test_start':None}}
    cfg['primary_markets']=['SynA']; cfg['secondary_markets']=[]
    cfg['paths']={k:str(tmp_path/v) for k,v in [('raw_dir','raw'),('interim_dir','interim'),('processed_dir','processed'),('output_dir','output')]}
    raw=Path(cfg['paths']['raw_dir']); (raw/'prices').mkdir(parents=True)
    rng=np.random.default_rng(7)
    prices=make_market('SynA','SYNA',60,rng)
    prices.to_csv(raw/'prices'/'SynA_observed_prices.csv',index=False)
    docs=make_documents({'SynA':prices},rng)
    docs.append(document('test-pii',str(prices['date'].iloc[3])+'T10:00:00+08:00',('SynA',)))
    write_jsonl(docs,raw/'documents.jsonl')
    P.stage_corpus(cfg); P.stage_encode(cfg,mock=True,chunk=20); P.stage_pii(cfg); P.stage_decompose(cfg); P.stage_build(cfg)
    r=L.raw_prefix_check(cfg,'SynA'); assert r['pii_reextracted'] and r['all_checked_prefixes_identical']
    dm=L.document_metadata(cfg); act,stats=L.action_checks(cfg,'SynA',dm)
    assert stats['entered'] > 0
    assert L.point_in_time_table(cfg,'SynA',dm,act)[1]['all_compliant']
    assert L.text_array_check(cfg,'SynA',dm)['arrays_identical']
    assert L.pii_array_check(cfg,'SynA',dm)['arrays_identical']
    train_and_forecast(cfg,'SynA','IESF-Net',11)
    train_and_forecast(cfg,'SynA','Rep-PIIMemory',11)
    pd.testing.assert_frame_equal(load_series(cfg,'SynA','Rep-PIIMemory'),load_series(cfg,'SynA','Bidirectional'))
    md,data,model=load_trained(cfg,'SynA','IESF-Net',11); assert md.n_obs==60
    # A changed raw input must invalidate the processed arrays before a new training run.
    with (raw/'documents.jsonl').open('a',encoding='utf-8') as f: f.write('\n')
    from iesf.provenance import require_processed
    with pytest.raises(RuntimeError, match='stale'):
        require_processed(cfg,'SynA')
