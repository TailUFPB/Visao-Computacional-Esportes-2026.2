"""Replay cached detections for paired geometry, foot, tracking and smoothing experiments."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from cache_inference import OUT, frames
from geometry import ANNOTATIONS, matrices, project, court_curves
from tracking import CourtTracker, appearance, foot

ROSTERS={"indoor":[0,1,5,6,7,8], "outdoor":[1,2,4,5,6,7]}
PALETTE=[(30,90,240),(250,150,0),(60,190,40),(180,40,180),(0,160,210),(210,100,110)]


def candidate(frame, det, pose, h, idx, method):
    point,source=foot(det,pose,method)
    return {"bbox":np.array(det[:4]),"confidence":det[4],"index":idx,"foot":point,
            "world":project([point],h)[0].astype(float),"source":source,
            "association_world":project([[(det[0]+det[2])/2,det[3]]],h)[0].astype(float),
            "appearance":appearance(frame,det)}


def scalar_item(tid, d, display):
    return {"id":int(tid),"detection_index":int(d["index"]),"bbox":d["bbox"].tolist(),
            "foot_px":d["foot"].tolist(),"raw_world":d["world"].tolist(),
            "world":np.asarray(display).tolist(),"source":d["source"]}


def replay(scene):
    rows=[json.loads(l) for l in (OUT/scene/"cache/detections.jsonl").read_text().splitlines()]
    poses=[json.loads(l) for l in (OUT/scene/"cache/pose.jsonl").read_text().splitlines()]
    old,new=matrices(scene)
    report=json.loads((OUT/scene/"metrics/geometry.json").read_text())
    selected=new if report["improved"]["mean_px"] < report["baseline"]["mean_px"] else old
    selection="new_calibration" if selected is new else "baseline_retained_after_failed_candidate"
    depth=ANNOTATIONS[scene]["depth_m"]
    byte={m:sv.ByteTrack(track_activation_threshold=.5,lost_track_buffer=50,
                         minimum_consecutive_frames=2,minimum_matching_threshold=.8,frame_rate=30)
          for m in ["baseline","geometry"]}
    trackers={m:CourtTracker(depth=depth,smooth=m=="final") for m in ["roster_bbox","roster_pose_raw","final"]}
    output={m:[] for m in ["baseline","geometry","roster_bbox","roster_pose_raw","final"]}
    for (i,frame),row,pose_row in zip(frames(scene),rows,poses):
        raw=row["detections"]
        old_items=[candidate(frame,d,pose_row["poses"][j],old,j,"bbox") for j,d in enumerate(raw)]
        box_items=[candidate(frame,d,pose_row["poses"][j],selected,j,"bbox") for j,d in enumerate(raw)]
        pose_items=[candidate(frame,d,pose_row["poses"][j],selected,j,"pose") for j,d in enumerate(raw)]
        for mode,items in [("baseline",old_items),("geometry",box_items)]:
            subset=[d for d in items if d["confidence"]>=.4]
            if subset:
                dets=sv.Detections(xyxy=np.array([d["bbox"] for d in subset]),
                                   confidence=np.array([d["confidence"] for d in subset]),
                                   class_id=np.full(len(subset),4))
            else:
                dets=sv.Detections.empty()
            tracks=byte[mode].update_with_detections(dets)
            result=[]
            for box,tid in zip(tracks.xyxy,tracks.tracker_id):
                d=min(subset,key=lambda d:np.linalg.norm(d["bbox"]-box))
                result.append(scalar_item(tid,d,d["world"]))
            output[mode].append({"frame":i,"players":result})
        for mode,tracker in trackers.items():
            items=box_items if mode=="roster_bbox" else pose_items
            if i==0:
                tracker.seed(items,ROSTERS[scene])
            candidates=[d for d in items if d["confidence"]>=.35 and
                        (scene!='indoor' or d['bbox'][3]-d['bbox'][1]>=55)]
            result=[scalar_item(s.tid,d,s.display) for s,d in tracker.update(candidates)]
            output[mode].append({"frame":i,"players":result})
        if (i+1)%60==0:
            print(scene,"replay",i+1,flush=True)
    for mode,items in output.items():
        (OUT/scene/f"cache/{mode}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in items))
    (OUT/scene/"config/selection.json").write_text(json.dumps({"geometry":selection,
        "camera_to_world":selected.tolist(),"roster_seed_detection_indexes":ROSTERS[scene],
        "roster_initialization":"manual first-frame six athletes; no forced replacement during missing observations"},indent=2))
    return output


def ground_truth_metrics(scene, outputs):
    path=Path(__file__).parent/"player_references.json"
    refs=json.loads(path.read_text()).get(scene,[]) if path.exists() else []
    result={}
    old,new=matrices(scene)
    selected=np.array(json.loads((OUT/scene/"config/selection.json").read_text())["camera_to_world"])
    for mode,rows in outputs.items():
        errors=[]; display_errors=[]; identities={}; missing=0
        inverse=np.linalg.inv(old if mode=="baseline" else selected)
        for ref in refs:
            row=rows[ref["frame"]]
            candidates=[p for p in row["players"] if p["detection_index"]==ref["detection_index"]]
            if not candidates:
                missing+=1; continue
            p=candidates[0]
            errors.append(float(np.linalg.norm(np.array(p["foot_px"])-ref["foot_px"])))
            display_errors.append(float(np.linalg.norm(project([p["world"]],inverse)[0]-ref["foot_px"])))
            identities.setdefault(ref["person"],[]).append(p["id"])
        swaps=sum(sum(a!=b for a,b in zip(ids,ids[1:])) for ids in identities.values())
        acceleration=[]; histories={}; jumps=0; matched=0
        for row in rows:
            for p in row["players"]:
                histories.setdefault(p["id"],[]).append((row["frame"],np.array(p["world"]),np.array(p["raw_world"])))
                matched+=1
        lags=[]; smoothing_displacement=[]
        for seq in histories.values():
            for (fa,a,ra),(fb,b,rb),(fc,c,rc) in zip(seq,seq[1:],seq[2:]):
                if fb-fa==1 and fc-fb==1:
                    acceleration.append(float(np.linalg.norm(c-2*b+a)))
                    jumps+=int(np.linalg.norm(c-b)>.75)
                    smoothing_displacement.append(float(np.linalg.norm(c-rc)))
            if len(seq)>30 and all(b[0]-a[0]==1 for a,b in zip(seq,seq[1:])):
                raw=np.array([p[2] for p in seq]); display=np.array([p[1] for p in seq])
                scores=[float(np.mean(np.linalg.norm(raw[:-lag or None]-display[lag:],axis=1))) for lag in range(6)]
                lags.append(int(np.argmin(scores)))
        result[mode]={"occurrences":matched,"mean_players_per_frame":matched/len(rows),
                      "distinct_ids":len(histories),"manual_reference_count":len(refs),
                      "manual_reference_missing":missing,"manual_identity_changes":swaps,
                      "manual_ids":identities,"foot_error_mean_px":float(np.mean(errors)) if errors else None,
                      "display_error_mean_px":float(np.mean(display_errors)) if display_errors else None,
                      "position_second_difference_median_m":float(np.median(acceleration)) if acceleration else None,
                      "position_second_difference_p90_m":float(np.percentile(acceleration,90)) if acceleration else None,
                      "steps_over_075m":jumps,"smoothing_displacement_mean_m":float(np.mean(smoothing_displacement)) if smoothing_displacement else None,
                      "estimated_lag_frames":lags,
                      "pose_occurrences":sum(p["source"]=="pose" for r in rows for p in r["players"])}
    (OUT/scene/"metrics/pipeline.json").write_text(json.dumps(result,indent=2))
    return result


def colour(tid):
    return PALETTE[(int(tid)-1)%len(PALETTE)]


def world_pixel(p):
    return tuple(np.round(np.array(p)*32+[50,45]).astype(int))


def render_row(frame, players, depth, title, trails, h):
    camera=cv2.resize(frame,(960,540)); sx,sy=960/frame.shape[1],540/frame.shape[0]
    court=np.full((540,600,3), (245,245,245),np.uint8)
    for curve in court_curves(depth):
        cv2.polylines(court,[np.array([world_pixel(p) for p in curve],np.int32)],False,(110,110,110),1,cv2.LINE_AA)
    for p in players:
        tid=p["id"]; c=colour(tid)
        x1,y1,x2,y2=np.array(p["bbox"])*[sx,sy,sx,sy]
        cv2.rectangle(camera,(int(x1),int(y1)),(int(x2),int(y2)),c,2)
        at=(int(x1),max(24,int(y1)-4))
        cv2.putText(camera,str(tid),at,cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(camera,str(tid),at,cv2.FONT_HERSHEY_SIMPLEX,.65,c,1,cv2.LINE_AA)
        anchor=p["foot_px"]
        cv2.circle(camera,(int(anchor[0]*sx),int(anchor[1]*sy)),4,c,-1)
        u,v=p["world"]
        if not (0<=u<=15 and 0<=v<=depth):
            continue
        loc=world_pixel([u,v]); history=trails.setdefault(tid,[])
        history.append(loc); del history[:-30]
        if len(history)>1:
            cv2.polylines(court,[np.array(history,np.int32)],False,c,1,cv2.LINE_AA)
        cv2.circle(court,loc,7,c,-1,cv2.LINE_AA)
        cv2.putText(court,str(tid),(loc[0]+9,loc[1]+5),cv2.FONT_HERSHEY_SIMPLEX,.6,(30,30,30),1,cv2.LINE_AA)
    cv2.rectangle(camera,(0,0),(960,30),(25,25,25),-1)
    cv2.putText(camera,title,(12,22),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(court,f"IDs observados: {len(players)}",(35,525),cv2.FONT_HERSHEY_SIMPLEX,.6,(20,20,20),1,cv2.LINE_AA)
    return np.hstack([camera,court])


def render(scene, outputs):
    depth=ANNOTATIONS[scene]["depth_m"]
    old,new=matrices(scene)
    selection=json.loads((OUT/scene/"config/selection.json").read_text())
    h=np.array(selection["camera_to_world"])
    fps=30 if scene=="indoor" else 30000/1001
    writers={"comparison":cv2.VideoWriter(str(OUT/scene/"videos/comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1560,1080)),
             "improved":cv2.VideoWriter(str(OUT/scene/"videos/improved.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1560,540))}
    if not all(w.isOpened() for w in writers.values()):
        raise RuntimeError("Cannot create video")
    trails={"baseline":{},"final":{}}
    try:
        for i,frame in frames(scene):
            before=render_row(frame,outputs["baseline"][i]["players"],depth,"ANTES: matriz Marco + bbox + ByteTrack",trails["baseline"],old)
            after=render_row(frame,outputs["final"][i]["players"],depth,"DEPOIS: geometria validada + pose + elenco assistido + filtro",trails["final"],h)
            paired=np.vstack([before,after])
            writers["comparison"].write(paired); writers["improved"].write(after)
            if i in [30,150,270]:
                cv2.imwrite(str(OUT/scene/f"images/comparison_{i:03d}.png"),paired)
    finally:
        for w in writers.values():
            w.release()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("scene",choices=list(ROSTERS)); parser.add_argument("--reuse",action="store_true")
    parser.add_argument("--no-video",action="store_true")
    args=parser.parse_args()
    modes=["baseline","geometry","roster_bbox","roster_pose_raw","final"]
    if args.reuse:
        output={m:[json.loads(l) for l in (OUT/args.scene/f"cache/{m}.jsonl").read_text().splitlines()] for m in modes}
    else:
        output=replay(args.scene)
    print(json.dumps(ground_truth_metrics(args.scene,output),indent=2))
    if not args.no_video:
        render(args.scene,output)
