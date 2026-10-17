import json
from pathlib import Path
from paulista_pipeline import OUT
from assess_tracking_v2 import assess

def main():
    dest=OUT/'holdout_20min';refs=json.loads(Path(__file__).with_name('tracking_holdout_20min.json').read_text())
    paths={'previous':dest/'cache/final.jsonl','selected':dest/'tracking_v2/selected.jsonl'}
    report={name:assess([json.loads(l) for l in path.read_text().splitlines()],refs) for name,path in paths.items()}
    report['parameters_note']='Frozen using first minute only. Same raw detector and pose caches, independent interval but same match/players. No retuning after this evaluation.'
    (dest/'metrics/tracking_holdout.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
