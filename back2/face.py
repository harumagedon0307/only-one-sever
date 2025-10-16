import os
import csv
import time
from datetime import datetime
import argparse
import math

import cv2
import dlib
import numpy as np

# Landmarks indices used for head pose
LANDMARKS_2D_INDEXES = [30, 8, 36, 45, 48, 54]  # nose tip, chin, left eye corner, right eye corner, left mouth, right mouth

# 3D model points of the face (approximate)
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),        # Nose tip
    (0.0, -330.0, -65.0),   # Chin
    (-225.0, 170.0, -135.0),# Left eye left corner
    (225.0, 170.0, -135.0), # Right eye right corner
    (-150.0, -150.0, -125.0),# Left Mouth corner
    (150.0, -150.0, -125.0)  # Right mouth corner
], dtype=np.float64)


def get_head_pose(shape, size):
    """Estimate head pose (yaw, pitch, roll in degrees) from dlib shape."""
    image_points = np.array([
        (shape.part(30).x, shape.part(30).y),     # Nose tip
        (shape.part(8).x, shape.part(8).y),       # Chin
        (shape.part(36).x, shape.part(36).y),     # Left eye left corner
        (shape.part(45).x, shape.part(45).y),     # Right eye right corner
        (shape.part(48).x, shape.part(48).y),     # Left Mouth corner
        (shape.part(54).x, shape.part(54).y)      # Right mouth corner
    ], dtype=np.float64)

    focal_length = size[1]*1.2
    center = (size[1] / 2, size[0] / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1))  # assume no lens distortion

    success, rotation_vector, translation_vector = cv2.solvePnP(
        MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    # rotation vector -> rotation matrix
    rot_mat, _ = cv2.Rodrigues(rotation_vector)
    pose_mat = cv2.hconcat((rot_mat, translation_vector))
    # decompose to euler angles
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch = float(euler_angles[0])
    yaw = float(euler_angles[1])
    roll = float(euler_angles[2])
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180

    if yaw > 90:
        yaw -= 180
    elif yaw < -90:
        yaw += 180
    return yaw, pitch, roll  # degrees


def variance_of_laplacian(gray):
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def main(user_id="user", camera_index=0, predictor_path="shape_predictor_68_face_landmarks.dat",
         outdir="enrollment", per_pose=3, distance_box_min=0.15):
    # Poses we want to collect
    POSES = {
    "center": {"yaw_min": -20, "yaw_max": 20, "pitch_min": -20, "pitch_max": 20},
    "left":   {"yaw_min": 10, "yaw_max": 70, "pitch_min": -25, "pitch_max": 25},
    "right":  {"yaw_min": -70, "yaw_max": -10, "pitch_min": -25, "pitch_max": 25},
    "up":     {"yaw_min": -25, "yaw_max": 25, "pitch_min": 10, "pitch_max": 70},
    "down":   {"yaw_min": -25, "yaw_max": 25, "pitch_min": -70, "pitch_max": -10}
}


    ensure_dir(outdir)
    meta_csv_path = os.path.join(outdir, f"{user_id}_meta.csv")
    csv_file = open(meta_csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["filename", "pose", "yaw", "pitch", "roll", "timestamp"])

    # dlib
    detector = dlib.get_frontal_face_detector()
    try:
        predictor = dlib.shape_predictor(predictor_path)
    except Exception as e:
        print(f"[ERROR] Failed to load predictor: {e}")
        return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    # Counters
    counts = {p: 0 for p in POSES}
    target_per_pose = per_pose
    total_target = target_per_pose * len(POSES)

    last_saved_time = 0.0
    save_interval = 0.7  # seconds between auto-saves to avoid duplicates

    print("[INFO] Enrollment start.")
    print("Instructions shown on window. Press 'q' to quit, 'm' to manual save, 'r' to reset current pose count.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Camera read fail.")
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detector(frame, 0)
        info_text = []

        if len(faces) > 0:
            # take the largest face
            face = max(faces, key=lambda r: r.width() * r.height())
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            # clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            # face size ratio to frame height (distance proxy)
            face_h = y2 - y1
            face_ratio = face_h / float(h)

            # quality check (blurriness)
            blur = variance_of_laplacian(gray[y1:y2, x1:x2]) if face_h > 10 else 0.0

            # landmarks + head pose
            try:
                shape = predictor(frame, face)
                yaw, pitch, roll = get_head_pose(shape, frame.shape)
                print(f"DEBUG: yaw={yaw:.2f}, pitch={pitch:.2f}, roll={roll:.2f}")
            except Exception as e:
                yaw = pitch = roll = 0.0

            # Draw
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for i in range(68):
                pt = (shape.part(i).x, shape.part(i).y)
                cv2.circle(frame, pt, 1, (0, 0, 255), -1)

            info_text.append(f"yaw:{yaw:.1f} pitch:{pitch:.1f} roll:{roll:.1f}")
            info_text.append(f"face_ratio:{face_ratio:.3f} blur:{blur:.1f}")

            # Decide which pose this frame falls into (if any)
            matched_pose = None
            for pose_name, rng in POSES.items():
                if (rng["yaw_min"] <= yaw <= rng["yaw_max"]) and (rng["pitch_min"] <= pitch <= rng["pitch_max"]):
                    matched_pose = pose_name
                    break

            # Show guidance and auto-save if within thresholds and quality ok
            guidance = f"Target pose: {matched_pose if matched_pose else 'Make a pose...'}"
            cv2.putText(frame, guidance, (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            # quality thresholds
            ok_distance = face_ratio >= 0.10  # face not too small
            ok_blur = blur >= 30.0  # variance threshold; adjust if necessary

            if matched_pose and ok_distance and ok_blur:
                now = time.time()
                if now - last_saved_time > save_interval and counts[matched_pose] < target_per_pose:
                    # countdown visual (short)
                    for ct in (3, 2, 1):
                        overlay = frame.copy()
                        cv2.putText(overlay, f"Capturing in {ct}", (w // 2 - 120, h // 2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
                        cv2.imshow("Enrollment", overlay)
                        cv2.waitKey(400)
                    # save
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    pose_dir = os.path.join(outdir, matched_pose)
                    ensure_dir(pose_dir)
                    filename = f"{user_id}_{matched_pose}_{counts[matched_pose]+1}_{timestamp}.jpg"
                    pose_dir = os.path.join(outdir, matched_pose)
                    ensure_dir(pose_dir)  # poseごとのフォルダを確実に作る
                    filepath = os.path.join(pose_dir, filename)
                    cv2.imwrite(filepath, frame)

                    csv_writer.writerow([filename, matched_pose, f"{yaw:.2f}", f"{pitch:.2f}", f"{roll:.2f}", timestamp])
                    csv_file.flush()
                    counts[matched_pose] += 1
                    last_saved_time = now
                    print(f"[INFO] Saved {filepath} (pose={matched_pose})")

        else:
            cv2.putText(frame, "No face detected. Please center your face.", (10, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            yaw = pitch = roll = 0.0

        # Draw progress
        progress_y = 20
        for p in POSES:
            cv2.putText(frame, f"{p}:{counts[p]}/{target_per_pose}", (10, progress_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            progress_y += 20

        remaining = total_target - sum(counts.values())
        cv2.putText(frame, f"Remaining: {remaining}", (w - 220, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Enrollment", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("[INFO] Quit by user.")
            break
        elif key == ord('m'):
            # manual save (if face found)
            if len(faces) > 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{user_id}_manual_{timestamp}.jpg"
                filepath = os.path.join(outdir, filename)
                cv2.imwrite(filepath, frame)
                csv_writer.writerow([filename, "manual", f"{yaw:.2f}", f"{pitch:.2f}", f"{roll:.2f}", timestamp])
                csv_file.flush()
                print(f"[INFO] Manual saved {filepath}")
            else:
                print("[WARN] No face to save.")
        elif key == ord('r'):
            # reset counters for current pose (helpful during testing)
            for p in counts:
                counts[p] = 0
            print("[INFO] Reset counts.")
        # if finished all
        if sum(counts.values()) >= total_target:
            print("[INFO] Target reached for all poses.")
            break

    csv_file.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Enrollment completed. Metadata saved to {meta_csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face enrollment (iPhone-like) using dlib and OpenCV")
    parser.add_argument("--user-id", type=str, default="user", help="user identifier for filenames")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--predictor", type=str, default="shape_predictor_68_face_landmarks.dat", help="path to dlib predictor")
    parser.add_argument("--outdir", type=str, default="enrollment", help="output directory")
    parser.add_argument("--per-pose", type=int, default=3, help="images to collect per pose")
    parser.add_argument("--min-face-ratio", type=float, default=0.15, help="minimum face height/frame height (distance proxy)")
    args = parser.parse_args()

    main(user_id=args.user_id, camera_index=args.camera, predictor_path=args.predictor,
         outdir=args.outdir, per_pose=args.per_pose, distance_box_min=args.min_face_ratio)