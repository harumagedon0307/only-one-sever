import os
import json
import time
import numpy as np
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity
import cv2
from typing import Optional, Dict, Any, List, Tuple

class classification_face:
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
            # exit() # アプリケーションを終了させる代わりに、空のリストで動作を続けるか、例外を発生させるべき
            # ここでは、空のリストで続行し、認識は常に失敗するようにします。

    #顔検出
    def detection_face(self, img: np.ndarray) -> Optional[np.ndarray]:
        face_img = None 
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces: Tuple[int, int, int, int] = self.detector.detectMultiScale(gray,
            scaleFactor=1.1,       # 1.3 → 1.1 にすると小さい顔も検出されやすい
            minNeighbors=5,        # 高くすると誤検出減るが検出されにくくなる
            minSize=(30, 30),      # 顔の最小サイズを指定
            flags=cv2.CASCADE_SCALE_IMAGE)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_img = img[y:y+h, x:x+w]
            
        return face_img
    
    #顔認識
    def recognition_face(self, face_img: Optional[np.ndarray]) -> Dict[str, Any]:
        if face_img is None:
            print("顔の画像がface_servicesまで届いてない")
            return {"success": False, "message": "No face detected in the image."}

        # 顔を160x160にリサイズして特徴抽出
        img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (160, 160))

        test_emb = self.embedder.embeddings([img_rgb])[0]

        # 登録データがない場合は、認識処理をスキップ
        if not self.known_encodings:
            print("認識情報がない")
            return {"success": False, "message": "No registered face data available."}

        # 登録データとの類似度を計算
        similarities = cosine_similarity([test_emb], self.known_encodings)[0]
        best_match_idx = np.argmax(similarities)
        best_score = similarities[best_match_idx]
        print("計算終了")
        
        # 類似度判定
        model_path = "app/closet/test/muscle_with_cloth.glb"
        if best_score >= self.THRESHOLD:
            predicted_name = self.known_names[best_match_idx]
            print(f"{predicted_name}を認識しました。")
            model_path = "app/closet/test/muscle_with_cloth.glb"  # 本来はpredicted_nameに応じてモデルパスを変える
            return {
                "success": True, 
                "model_path": model_path,
                "name": str(predicted_name),
                "score": float(best_score)
            }
        else:
            print("似た顔がありません。")
            return {
                "success": True, 
                "model_path": model_path,
                "message": "No matching face found.",
                "score": float(best_score)
            }