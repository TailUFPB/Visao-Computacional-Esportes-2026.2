"""Testa se a homografia fecha ao baixar o limiar do YOLOCourtDetector.
Roda so quadra + homografia (sem RF-DETR), 150 frames por limiar."""
import sys
import numpy as np, cv2
from src.detectors.court.yolo_court_detector import YOLOCourtDetector
from src.homography.homography_step import HomographyStep
from src.core.frame_data import FrameData

video = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 150

for conf in (0.70, 0.40, 0.25, 0.15, 0.05):
    det = YOLOCourtDetector(weights_path="models/court_keypoint/yolo26l-court-v1a-teste.pt",
                            confidence=conf)
    homo = HomographyStep()
    cap = cv2.VideoCapture(video)
    ok_n = 0; kps_n = []; pairs_n = []
    for fid in range(N):
        ret, frame = cap.read()
        if not ret: break
        kps = det.extract_keypoints(frame)
        kps_n.append(len(kps))
        src, _ = homo._build_point_pairs(kps)
        pairs_n.append(len(src))
        fd = homo.process(FrameData(frame_id=fid, image=frame, detections=[],
                                    tracks=[], court_keypoints=kps))
        if fd.homography_matrix is not None: ok_n += 1
    cap.release()
    n = len(kps_n)
    print(f"conf={conf:.2f}  kpts/frame media={np.mean(kps_n):5.2f}  "
          f"pares casados media={np.mean(pairs_n):5.2f}  "
          f"H OK={ok_n}/{n} ({100*ok_n/max(n,1):.0f}%)", flush=True)
