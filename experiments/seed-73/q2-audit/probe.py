import json,glob
from aimusic.core.diagnostics import RunManifest
from tests.test_candidate_proposal_budget import TestTinyVocabularyRecall as T
T.setUpClass()
t=T()
ref=t._top_k(proposal_budget=10000,seed=0)
for b in (96,256,900,10000):
 r=[len(t._top_k(proposal_budget=b,seed=s)&ref)/8 for s in range(8)]
 print('budget',b,r,sum(r)/8)
print('future manifest version accepted',RunManifest.from_dict({'version':'999.0'}).version)
for k in ['fa','fb','pa','pb']:
 d=json.load(open(glob.glob('../outputs/p1-73/work/'+k+'/*_manifest.json')[0]))
 c=d['config'];s=d['sb_stats'];a=d['structure'];tr=a['transition_diagnostics']
 print(k,c['run_config']['endpoint_mode'],s['converged'],s['pruned_nodes'],len(s['sections']),len(tr),[(key,len(a[key])) for key in a if 'tension' in key and isinstance(a[key],list)])
 print([key for key in c if 'endpoint' in key or 'graph' in key], [key for key in s if 'endpoint' in key],str(list(tr[0].keys()) if tr else None)[:430])
 if s['sections']:print(list(s['sections'][0].get('endpoint_resolution',{})))
for k in ['fa','fb','pa','pb']:
 d=json.load(open(glob.glob('../outputs/p1-73/work/'+k+'/*_manifest.json')[0]))
 tr=d['structure']['transition_diagnostics']
 print(k,'nonzero transition counts',{a:sum(bool(t.get(a)) for t in tr) for a in ('target_tension','target_tension_contribution','section_style_contribution','gttm_contribution','data_contribution','groove_energy_contribution')})
 print(k,'raw but inactive',[a for a in tr[0]['gttm_raw_features'] if any(t['gttm_raw_features'][a] for t in tr) and not any(t['gttm_weighted_features'].get(a) for t in tr)])
 print(k,'max absolute errors',[z['endpoint_resolution'][side]['max_abs_realized_error'] for z in d['sb_stats']['sections'] for side in ('start','end')])
