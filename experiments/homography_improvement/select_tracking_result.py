"""Freeze chosen online parameters before evaluating a different video interval."""
import hashlib
import json
from pathlib import Path
from tracking_v2 import DEST,incremental

def main():
    candidate='continuity_f0.2_c1'
    selection_config=json.loads(Path(__file__).with_name('selected_tracking.json').read_text())
    params=selection_config['parameters']
    selection={'candidate':candidate,'parameters':params,
               'rationale':'64/72 physical identity matches on sparse development audit; 24/31 corrected original checks. Chosen over offline hybrid with same audit matches because this version does not require future frames.',
               'limitations':'Scene-specific roster allows 3 pink / 4 black physical identities over the clip, not 7 simultaneous active athletes. Substitutions beyond this roster remain unsupported. Not selected using second-clip labels.',
               'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).with_name('recovery_tracking.py'),Path(__file__).with_name('tracking_v2.py')]}}
    (DEST/'selection.json').write_text(json.dumps(selection,indent=2))
    incremental('selected',**params)

if __name__=='__main__':main()
