"""Probe webcam indices on Windows. Run before first start if /stream stays empty."""
import cv2

BACKENDS = [
    ("CAP_DSHOW", cv2.CAP_DSHOW),
    ("CAP_MSMF", cv2.CAP_MSMF),
    ("CAP_ANY", cv2.CAP_ANY),
]


def main() -> None:
    print("Probing camera indices 0..3 with DirectShow / Media Foundation...\n")
    for idx in range(4):
        for name, backend in BACKENDS:
            cap = cv2.VideoCapture(idx, backend)
            opened = cap.isOpened()
            ok = False
            shape = None
            if opened:
                ok, frame = cap.read()
                if ok and frame is not None:
                    shape = frame.shape
            cap.release()
            status = "OK" if (opened and ok) else ("opened, no frame" if opened else "fail")
            print(f"  index={idx:>2}  backend={name:<10}  {status}  {shape or ''}")
        print()
    print("Use the smallest index that returned OK as NF_CAMERA_INDEX.")


if __name__ == "__main__":
    main()
