import json
from pathlib import Path
import numpy as np
from geometry import ANNOTATIONS, OUT, matrices, validation

refs=json.loads((Path(__file__).parent/'holdout.json').read_text())
for scene in ('indoor','outdoor'):
    old,new=matrices(scene)
    selected=np.array(json.loads((OUT/scene/'config/selection.json').read_text())['camera_to_world'])
    ANNOTATIONS[scene].update(refs[scene])
    report={'note':refs['note'], 'baseline':validation(scene,old), 'selected':validation(scene,selected)}
    (OUT/scene/'metrics/holdout.json').write_text(json.dumps(report,indent=2))
    print(scene,report['baseline']['mean_px'],report['selected']['mean_px'])
