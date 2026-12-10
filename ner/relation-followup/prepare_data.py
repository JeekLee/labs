"""Fetch public benchmark inputs into ignored cache, recording hashes and provenance."""
import json
import urllib.request
from common import ROOT,digest,save

revision='3efd98708a40ff49251fddde35453f8fbb11f536'
base=f'https://raw.githubusercontent.com/KLUE-benchmark/KLUE/{revision}/klue_benchmark/klue-re-v1.1/'
cache=ROOT/'cache';cache.mkdir(exist_ok=True)
manifest={}
for name in ['relation_list.json','klue-re-v1.1_dev.json']:
    path=cache/name
    if not path.exists():path.write_bytes(urllib.request.urlopen(base+name,timeout=30).read())
    manifest[name]={'url':base+name,'revision':revision,'sha256':digest(path.read_bytes())}
save(ROOT/'results/benchmark-inputs.json',manifest)
print('Benchmark cache ready; raw text is not committed.')
