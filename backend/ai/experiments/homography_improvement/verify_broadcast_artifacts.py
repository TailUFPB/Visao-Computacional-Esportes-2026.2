"""Verify sequential caches and fully decode the delivered H264 videos."""
import hashlib
import json
import subprocess
from pathlib import Path
from paulista_pipeline import OUT

def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_read_frames,duration',
        '-of','json',str(path)]))['streams'][0]

def main():
    report={'checks':{},'sha256':{},'limitations':
        'File integrity and sequential frame checks only; not proof of visual accuracy.'}
    for name in ['detections','pose','registration']:
        path=OUT/'cache'/f'{name}.jsonl'
        # Registration lives alongside the other caches in this experiment.
        if not path.exists():path=OUT/f'{name}.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        assert [row['frame'] for row in rows]==list(range(900)),name
        report['checks'][name]={'frames':len(rows),'sequential':True}
        report['sha256'][str(path.relative_to(OUT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ['comparison_h264','improved_h264']:
        path=OUT/'videos'/f'{name}.mp4'
        info=probe(path)
        assert int(info['nb_read_frames'])==900 and float(info['duration'])==60,name
        result=subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],capture_output=True,text=True,check=True)
        assert not result.stderr.strip(),result.stderr
        report['checks'][name]={**info,'full_decode_without_errors':True}
        report['sha256'][str(path.relative_to(OUT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ['automatic_median','refined']:
        path=OUT/'config'/f'{name}.json'
        report['sha256'][str(path.relative_to(OUT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    destination=OUT/'metrics/artifact_verification.json'
    destination.write_text(json.dumps(report,indent=2))
    print(json.dumps(report['checks'],indent=2))

if __name__=='__main__':main()
