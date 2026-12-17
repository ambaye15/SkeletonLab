"""H.264 side-by-side from the actual pre-compression measurement arrays."""
import subprocess
import numpy as np
import cv2 as cv


def comparison(clean, observed, trial, view, output):
    if clean.shape != observed.shape or clean.shape != (60, 160, 160, 3):
        raise ValueError("Expected two 5 second 160 px clips at 12 Hz")
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", "1024x584", "-r", "12", "-i", "-", "-an", "-c:v", "libx264",
           "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for j, (left, right) in enumerate(zip(clean, observed)):
            img = np.full((584, 1024, 3), (37, 28, 13), dtype=np.uint8)
            for x, frame, title in [(22, left, "Clean simulation"), (522, right, "Input  /  " + view)]:
                img[60:540, x:x+480] = cv.resize(frame, (480, 480), interpolation=cv.INTER_CUBIC)
                cv.putText(img, title, (x, 40), cv.FONT_HERSHEY_SIMPLEX, .85,
                           (247, 250, 247), 2, cv.LINE_AA)
            cv.putText(img, f"Skeleton Lab    /    Trial {trial}    /    12 fps", (22, 567),
                       cv.FONT_HERSHEY_SIMPLEX, .6, (202, 191, 173), 1, cv.LINE_AA)
            cv.putText(img, f"{j/12:.2f} / 5.00 s", (851, 567), cv.FONT_HERSHEY_SIMPLEX,
                       .6, (202, 191, 173), 1, cv.LINE_AA)
            img[-5:, :round(1024*(j+1)/60)] = (193, 226, 91)
            enc.stdin.write(img.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Failed to encode comparison. Check FFmpeg libx264 support.")
