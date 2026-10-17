"""Isolated second clip: reuses stages without overwriting first-minute artifacts."""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import paulista_pipeline as pipeline

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','detect','pose','geometry','features','reid','attributes','baseline','track','render','reference-sheets'])
    parser.add_argument('--selection',default=str(pipeline.OUT/'tracking_v2/selection.json'))
    args=parser.parse_args()
    pipeline.OUT=pipeline.OUT/'holdout_20min'
    pipeline.CLIP=pipeline.ROOT/'videos/campeonato_paulista_3x3/teste_20m_20m15s.mp4'
    for directory in ['images','cache','config','videos','metrics','tracking_v2']:(pipeline.OUT/directory).mkdir(parents=True,exist_ok=True)
    if args.stage in ['prepare','detect','pose']:
        getattr(pipeline,args.stage)();return
    if args.stage=='geometry':
        from paint_calibration import yellow_lane
        from line_refinement import refine,draw
        image=cv2.imread(str(pipeline.OUT/'images/median.jpg'))
        initial,corners,_=yellow_lane(image);refined,fit=refine(image,initial,11)
        for name,h in [('automatic_median',initial),('refined',refined)]:
            (pipeline.OUT/f'config/{name}.json').write_text(json.dumps({'camera_to_world':h.tolist(),'source_size_px':[1280,720],
                'depth_m':11,'lane_corners_px':corners.tolist(),'fit':fit,'note':'Second clip; independent automatic calibration'},indent=2))
            draw(image,h,11,pipeline.OUT/f'config/{name}.png')
        return
    if args.stage=='reference-sheets':
        import tracking_reference_sheets
        tracking_reference_sheets.main([30,60,120,180,224]);return
    import broadcast_replay as broadcast
    if args.stage=='baseline':broadcast.replay();return
    if args.stage=='features':
        broadcast.registration()
        import tracking_v2
        tracking_v2.prepare();return
    if args.stage=='reid':
        import cache_reid
        selection=json.loads(Path(args.selection).read_text())
        cache_reid.main(selection['parameters'].get('reid_size','x0_25'));return
    if args.stage=='attributes':
        import cache_visual_attributes
        cache_visual_attributes.main();return
    import tracking_v2
    selection=json.loads(Path(args.selection).read_text())
    if args.stage=='track':
        tracking_v2.incremental('selected',**selection['parameters'])
    else:tracking_v2.render('selected')

if __name__=='__main__':main()
