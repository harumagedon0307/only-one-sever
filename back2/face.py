import os
import json
import time
import numpy as np
from keras_facenet import FaceNet
import cv2

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def capture_multiple_faces(num_photos=5, interval=1.0):
    """複数枚の顔を自動撮影して返す"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] カメラを開けません。")
        return []

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    print(f"{num_photos}枚の顔画像を順に撮影します。カメラを見てください。")

    captured_faces = []
    last_capture_time = 0

    while len(captured_faces) < num_photos:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face_img = frame[y:y+h, x:x+w]

            # 一定間隔で撮影
            if time.time() - last_capture_time > interval:
                captured_faces.append(face_img.copy())
                last_capture_time = time.time()
                print(f"{len(captured_faces)}/{num_photos}枚目撮影完了")

        cv2.imshow("Face Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("キャンセルしました。")
            captured_faces = []
            break

    cap.release()
    cv2.destroyAllWindows()
    return captured_faces

def main():
    user_name = input("名前を入力してください: ").strip()
    if not user_name:
        print("名前が入力されていません。終了します。")
        return

    output_dir = "face_embeddings"
    ensure_dir(output_dir)

    images = capture_multiple_faces(num_photos=5)
    if not images:
        print("撮影に失敗しました。")
        return

    print("特徴ベクトルを生成中...")
    embedder = FaceNet()

    embeddings = []
    for img in images:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (160, 160))
        emb = embedder.embeddings([img_rgb])[0]
        embeddings.append(emb)

    # 平均ベクトルを算出
    avg_embedding = np.mean(embeddings, axis=0)

    # JSON保存
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    json_filename = f"{user_name}_{timestamp}_embedding.json"
    json_path = os.path.join(output_dir, json_filename)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "user_name": user_name,
            "timestamp": timestamp,
            "embedding": avg_embedding.tolist()
        }, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] 保存完了: {json_path}")
    print(f"[INFO] ベクトル長: {len(avg_embedding)}")

if __name__ == "__main__":
    main()
