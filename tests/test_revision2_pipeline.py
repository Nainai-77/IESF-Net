"""Integrated second-review smoke test using only generated inputs."""
import pytest
from pathlib import Path
import numpy as np
from iesf.config import load_config
from iesf.data.synthetic import make_market, make_documents
from iesf import pipeline as P
from iesf.utils import write_jsonl
from iesf.experiments.runner import train_and_forecast
from iesf.benchmarks.runner import evaluate_benchmark

def test_revision2_integrated_pipeline(tmp_path):
    pytest.importorskip("PyEMD")
    d = str(tmp_path)
    cfg=load_config('configs/smoke.yaml',['reserve=12','decomposition.trials=2','decomposition.history_cap=32',
        'optim.max_epochs=1','optim.patience=1','optim.device=cpu','iesf.defaults.lookbacks=[3,5,8,12]',
        'iesf.defaults.d_model=16','iesf.defaults.ff_dim=32','iesf.defaults.batch_size=16','evaluation.bootstrap_resamples=10'])
    cfg['markets']={'SynA':{'product':'SYNA','splits':[28,10,10],'test_start':None}}
    cfg['primary_markets']=['SynA'];cfg['secondary_markets']=[]
    cfg['paths']={k:str(Path(d)/v) for k,v in [('raw_dir','raw'),('interim_dir','interim'),('processed_dir','processed'),('output_dir','output')]}
    raw=Path(cfg['paths']['raw_dir']);(raw/'prices').mkdir(parents=True)
    rng=np.random.default_rng(7); prices=make_market('SynA','SYNA',60,rng)
    prices.to_csv(raw/'prices'/'SynA_observed_prices.csv',index=False)
    docs=make_documents({'SynA':prices},rng);write_jsonl(docs,raw/'documents.jsonl')
    P.stage_corpus(cfg);P.stage_encode(cfg,mock=True,chunk=20);P.stage_pii(cfg);P.stage_decompose(cfg);P.stage_build(cfg)
    P.stage_experiments(cfg,['main'])
    evaluate_benchmark(cfg,'SynA','Persistence',{})
    params={'lookback':10,'width':16,'dropout':0.,'lr':.001,'weight_decay':0.,'batch_size':16}
    for model in cfg['experiments']['families']['external']:
        evaluate_benchmark(cfg,'SynA',model,params)
    P.stage_statistics(cfg);P.stage_interpret(cfg);P.stage_checks(cfg)
    out=Path(cfg['paths']['output_dir'])
    expected=['tables/Table7_performance.csv','tables/Table12_representations_formatted.csv','tables/Table13_fusion_formatted.csv','tables/Table16_cross_market_formatted.csv','tables/CCER_windows.csv','tables/Quiet_subgroups.csv','tables/Per_component_errors.csv','tables/External_comparisons_SynA.csv','interpretability/SynA_half_lives.csv','interpretability/SynA_figures14_16_origins.json','audit/appendix_B2_timing.csv','audit/appendix_B2_reconstruction.csv','audit/appendix_B2_partition.csv']
    assert all((out/f).is_file() for f in expected)
    print('Integrated synthetic smoke passed; generated all',len(expected),'requested outputs. No empirical data used.')
