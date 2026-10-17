"""Diagnostico isolado do YOLOCourtDetector: varre limiares de confianca
em frames amostrados de cada video. Nao altera o repositorio."""
import sys
import numpy as np, cv2
from ultralytics import YOLO

W = "models/court_keypoint/yolo26l-court-v1a-teste.pt"
model = YOLO(W)

for video in sys.argv[1:]:
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, total - 1, 12, dtype=int)
    print(f"\n=== {video}  ({total} frames, amostrando 12) ===")
    box_confs_all, kpt_confs_all = [], []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        # conf bem baixo para ver o que o modelo realmente produz
        r = model.predict(source=frame, conf=0.01, verbose=False)[0]
        nb = 0 if r.boxes is None else len(r.boxes)
        if nb:
            bc = r.boxes.conf.cpu().numpy()
            box_confs_all.extend(bc.tolist())
            best = int(np.argmax(bc))
            if r.keypoints is not None and len(r.keypoints.xy):
                kc = r.keypoints.conf
                kc = kc[best].cpu().numpy() if kc is not None else np.array([])
                kpt_confs_all.extend(kc.tolist())
                print(f"  frame {i:6d}: boxes={nb} melhor_box_conf={bc.max():.3f} "
                      f"kpts={len(kc)} kpt_conf max={kc.max():.3f} med={np.median(kc):.3f} "
                      f"acima_de_0.7={(kc>0.7).sum()}")
            else:
                print(f"  frame {i:6d}: boxes={nb} melhor_box_conf={bc.max():.3f}  SEM keypoints")
        else:
            print(f"  frame {i:6d}: NENHUMA deteccao de quadra (nem com conf=0.01)")
    cap.release()
    if kpt_confs_all:
        k = np.array(kpt_confs_all)
        print(f"  --> kpt_conf global: max={k.max():.3f} media={k.mean():.3f} "
              f"| >=0.7 (padrao): {(k>=0.7).sum()}/{len(k)} | >=0.3: {(k>=0.3).sum()}/{len(k)}")
    if box_confs_all:
        b = np.array(box_confs_all)
        print(f"  --> box_conf global: max={b.max():.3f} media={b.mean():.3f}")
