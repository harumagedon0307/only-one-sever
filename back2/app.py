import os
import json
import time
import numpy as np
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity
import cv2

# =========================
# 初期設定
# =========================
EMBEDDINGS_DIR = "face_embeddings"
THRESHOLD = 0.6  # 類似度のしきい値（0.6〜0.8が目安）

# =========================
# FaceNet初期化
# =========================
embedder = FaceNet()

# =========================
# 登録データの読み込み
# =========================
def load_registered_faces(emb_dir):
    known_names = []
    known_encodings = []

    for file in os.listdir(emb_dir):
        if not file.endswith(".json"):
            continue
        json_path = os.path.join(emb_dir, file)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            known_names.append(data["user_name"])
            known_encodings.append(np.array(data["embedding"], dtype=np.float32))

    print(f"[INFO] 登録データ読み込み完了: {len(known_names)}人")
    return known_names, np.array(known_encodings)

known_names, known_encodings = load_registered_faces(EMBEDDINGS_DIR)
if len(known_names) == 0:
    print("[ERROR] face_embeddingsフォルダに登録データがありません。")
    exit()

# =========================
# 顔検出 & 顔認識ループ
# =========================
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] カメラを開けません。")
    exit()

print("カメラ起動中...（'q'で終了）")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]

        # 顔を160x160にリサイズして特徴抽出
        img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (160, 160))

        test_emb = embedder.embeddings([img_rgb])[0]

        # 登録データとの類似度を計算
        similarities = cosine_similarity([test_emb], known_encodings)[0]
        best_match_idx = np.argmax(similarities)
        best_score = similarities[best_match_idx]
        predicted_name = known_names[best_match_idx]

        # 類似度判定
        if best_score >= THRESHOLD:
            label = f"{predicted_name} ({best_score:.2f})"
            color = (0, 255, 0)
        else:
            label = f"Unknown ({best_score:.2f})"
            color = (0, 0, 255)

        # 枠とラベルを描画
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
