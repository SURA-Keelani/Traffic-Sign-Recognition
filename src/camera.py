"""Local webcam preview: classify a manually centered crop."""
import argparse
from pathlib import Path
from PIL import Image
from .models import load_classifier
from .predict import classify
from .config import DEFAULT_THRESHOLD


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    model = load_classifier(args.model)
    camera = cv2.VideoCapture(args.device)
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera.")
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = max(1, min(h, w) // 2)
            x, y = (w-side)//2, (h-side)//2
            crop = frame[y:y+side, x:x+side]
            result = classify(model, Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                              DEFAULT_THRESHOLD)
            top = result["top3"][0]
            label = top["label"] if result["accepted"] else "Uncertain"
            cv2.rectangle(frame, (x,y), (x+side,y+side), (255,200,0), 2)
            cv2.putText(frame, f"{label} {top['score']:.0%}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
            cv2.imshow("RoboCar | center one sign | Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
