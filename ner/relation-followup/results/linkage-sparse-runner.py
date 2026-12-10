"""Train Splink on synthetic training entities, select threshold on dev, evaluate held-out test."""
import itertools
import argparse
import json
import time
import pyarrow as pa
from splink import Linker,DuckDBAPI,SettingsCreator,block_on
import splink.comparison_library as cl
from common import ROOT,Monitor,digest,guard,provenance,save

def pair(a,b):return tuple(sorted((a,b)))
def truth(rows):return {pair(a['unique_id'],b['unique_id']) for a,b in itertools.combinations(rows,2) if a['gold_id']==b['gold_id']}
def scores(gold,pred):
    tp=len(gold&pred);fp=len(pred-gold);fn=len(gold-pred)
    p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0
    return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0)

def baseline(rows,kind):
    out=set()
    for a,b in itertools.combinations(rows,2):
        same_phone=bool(a['phone']) and a['phone']==b['phone']
        same_name=a['name_key']==b['name_key']
        same_dob=bool(a['dob']) and a['dob']==b['dob']
        conflict=bool(a['dob'] and b['dob'] and a['dob']!=b['dob'])
        if (kind=='phone_only' and same_phone) or (kind=='conservative' and not conflict and same_name and (same_phone or same_dob)):
            out.add(pair(a['unique_id'],b['unique_id']))
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sparse',action='store_true');args=parser.parse_args()
    suffix='-sparse' if args.sparse else ''
    path=ROOT/f'results/linkage{suffix}.json'
    if path.exists():raise SystemExit('Refusing to overwrite linkage results')
    d=json.loads((ROOT/'linkage-data.json').read_text());meta=provenance(__file__);meta['dataSha256']=digest((ROOT/'linkage-data.json').read_bytes())
    meta['attributeMode']='name+phone' if args.sparse else 'name+dob+phone+city'
    if args.sparse:
        for rows in d.values():
            for row in rows:row['dob']=None;row['city']=None
    with Monitor() as mon:
        guard();start=time.perf_counter();api=DuckDBAPI();api._con.execute('SET threads=4')
        train=d['train'];prior=len(truth(train))/(len(train)*(len(train)-1)/2)
        columns=['name_key','phone'] if args.sparse else ['name_key','dob','phone','city']
        blocking=['name_key','phone'] if args.sparse else ['name_key','dob','phone']
        settings=SettingsCreator(link_type='dedupe_only',
            comparisons=[cl.ExactMatch(column) for column in columns],
            blocking_rules_to_generate_predictions=[block_on(column) for column in blocking],
            probability_two_random_records_match=prior,retain_matching_columns=True)
        linker=Linker(api.register(pa.Table.from_pylist(train)),settings)
        linker.training.estimate_u_using_random_sampling(max_pairs=1e6,seed=20261210,min_count_per_level=0)
        linker.training.estimate_m_from_label_column('gold_id')
        fitted=linker.misc.save_model_to_json();save(ROOT/f'results/splink{suffix}-model.json',fitted)
        meta['trainingSeconds']=time.perf_counter()-start;all_predictions={}
        for split in ['dev','test']:
            records=[{k:v for k,v in row.items() if k!='gold_id'} for row in d[split]]
            # New linker receives no gold IDs. Parameters remain fixed from training.
            prediction_linker=Linker(api.register(pa.Table.from_pylist(records)),fitted)
            t=time.perf_counter();raw=prediction_linker.inference.predict(threshold_match_probability=0).as_record_list()
            all_predictions[split]={'rows':raw,'seconds':time.perf_counter()-t}
        gold_dev=truth(d['dev']);choices=[]
        for threshold in [.5,.8,.9,.95,.99]:
            pred={pair(r['unique_id_l'],r['unique_id_r']) for r in all_predictions['dev']['rows'] if r['match_probability']>=threshold}
            choices.append({'threshold':threshold,**scores(gold_dev,pred)})
        eligible=[c for c in choices if c['precision']>=.95]
        chosen=max(eligible or choices,key=lambda c:(c['f1'] if eligible else c['precision'],c['recall'],c['threshold']))
        gold_test=truth(d['test']);test_rows=all_predictions['test']['rows']
        predictions={pair(r['unique_id_l'],r['unique_id_r']) for r in test_rows if r['match_probability']>=chosen['threshold']}
        candidate={pair(r['unique_id_l'],r['unique_id_r']) for r in test_rows}
        result={'splink':scores(gold_test,predictions),'conservativeRule':scores(gold_test,baseline(d['test'],'conservative')),
                'phoneOnlyRule':scores(gold_test,baseline(d['test'],'phone_only')),
                'candidateRecall':len(candidate&gold_test)/len(gold_test),'testAllPairs':len(d['test'])*(len(d['test'])-1)//2,
                'blockedCandidatePairs':len(candidate),'testPredictionSeconds':all_predictions['test']['seconds'],
                'selectedThreshold':chosen['threshold'],'devChoices':choices,
                'falsePositivePairs':[list(p) for p in sorted(predictions-gold_test)],'falseNegativePairs':[list(p) for p in sorted(gold_test-predictions)]}
    meta.update(mon.result());meta['status']='complete'
    save(path,dict(meta=meta,summary=result,predictions=all_predictions));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
