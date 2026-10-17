"""Integrity checks for selected tracking outputs, caches, provenance and videos."""
import hashlib
import json
import subprocess
from pathlib import Path
from paulista_pipeline import OUT

def main():
    report={}
    for root,count in [(OUT,900),(OUT/'holdout_20min',225)]:
        entries={}
        for path in [root/'cache/detections.jsonl',root/'cache/pose.jsonl',root/'cache/registration.jsonl',
                     root/'tracking_v2/features.jsonl',root/'tracking_v2/reid_embeddings.jsonl',root/'tracking_v2/selected.jsonl']:
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            assert [r['frame'] for r in rows]==list(range(count)),str(path)
            entries[str(path.relative_to(root))]={'frames':count,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        video=root/'tracking_v2/selected_comparison_h264.mp4'
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=width,height,nb_read_frames,duration','-of','json',str(video)]))['streams'][0]
        assert int(info['nb_read_frames'])==count and float(info['duration'])==count/15
        process=subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],capture_output=True,text=True,check=True)
        assert not process.stderr.strip(),process.stderr
        entries['video']={**info,'full_decode_without_errors':True,'sha256':hashlib.sha256(video.read_bytes()).hexdigest()}
        report[str(root.relative_to(OUT))]=entries
    selection=json.loads((OUT/'tracking_v2/selection.json').read_text())
    for name,digest in selection['source_sha256'].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest,name
    report['selection_source_hashes_match']=True
    report['limitations']='Integrity and reproducibility checks, not proof of identity accuracy.'
    (OUT/'tracking_v2/artifact_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v['video'] for k,v in report.items() if isinstance(v,dict)},indent=2))

if __name__=='__main__':main()
