import os
import json
import time
import numpy as np
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity
import cv2
from typing import Optional, Dict, Any, List, Tuple

class crasification_face:
    #初期化
    def __init__(self):
        #初期設定
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        EMBEDDINGS_DIR = os.path.join(BASE_DIR, "face_embeddings")
        self.THRESHOLD = 0.6  # 類似度のしきい値（0.6〜0.8が目安）

        #FaceNet初期化
        self.embedder = FaceNet()

        self.detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        #登録データの読み込み
        self.known_names = []
        self.known_encodings = []

        for file in os.listdir(EMBEDDINGS_DIR):
            if not file.endswith(".json"):
                continue
            json_path = os.path.join(EMBEDDINGS_DIR, file)
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.known_names.append(data["user_name"])
                self.known_encodings.append(np.array(data["embedding"], dtype=np.float32))

        print(f"[INFO] 登録データ読み込み完了: {len(self.known_names)}人")
        
        if len(self.known_names) == 0:
            print("[ERROR] face_embeddingsフォルダに登録データがありません。")
            exit()

    #顔検出
    def detection_face(self, img: np.ndarray) -> Optional[np.ndarray]:
        # 🚨 UnboundLocalError 対策: 顔画像が検出されなかった場合のデフォルト値を None に設定
        face_img = None 
        
        # グレースケール変換
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 顔の検出
        # faces は [(x, y, w, h), ...] のタプルのリスト
        faces: Tuple[int, int, int, int] = self.detector.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            # 最も大きな顔（ここでは最初の顔）を使用する
            x, y, w, h = faces[0]
            
            # 顔の部分を切り抜く
            face_img = img[y:y+h, x:x+w]
            
        # 顔が検出されなかった場合、face_img は None のまま return される
        return face_img
    
    #顔認識
    def recognition_face(self, face_img):
        if face_img is None:
            return {"name": "No Face Detected", "score": 0.0}

        # 顔を160x160にリサイズして特徴抽出
        img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (160, 160))

        test_emb = self.embedder.embeddings([img_rgb])[0]

        # 登録データとの類似度を計算
        similarities = cosine_similarity([test_emb], self.known_encodings)[0]
        best_match_idx = np.argmax(similarities)
        best_score = similarities[best_match_idx]
        predicted_name = self.known_names[best_match_idx]

        # 類似度判定
        if best_score >= self.THRESHOLD:
            #return {"name": str(predicted_name),"score": float(best_score)}
            model_path = "app/closet/test/model.glb"  # 例：サーバーにある3Dモデル
            return model_path
        else:
            return model_path