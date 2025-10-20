import os
import numpy as np
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity
import cv2

embedder = FaceNet()

#データベース代理
known_encodings = []
known_names = []

faces_dir = "faces_db"

#画像の読み込み(日本語の名前の画像でもいけるように)
def load_image_with_japanese_path(file_path):
    data = np.fromfile(file_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

for person_name in os.listdir(faces_dir):
    person_path = os.path.join(faces_dir, person_name)
    if not os.path.isdir(person_path):
        continue

    print(f"{person_name} を読み込み中...")

    for img_file in os.listdir(person_path):
        img_path = os.path.join(person_path, img_file)
        try:
            # 画像読み込み
            img = load_image_with_japanese_path(img_path)
            if img is None:
                print(f"読み込み失敗: {img_file}")
                continue

            # RGB変換
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # FaceNetは160x160を推奨（顔抽出の段階でやってもいい）
            img = cv2.resize(img, (160, 160))

            # 埋め込みベクトル生成（512次元）
            emb = embedder.embeddings([img])[0]
            print(emb)

            known_encodings.append(emb)
            known_names.append(person_name)
            print(f" {img_file} → 特徴ベクトル登録完了")

        except Exception as e:
            print(f"エラー: {img_file} ({e})")

print(f"\n登録完了: {len(set(known_names))}人, {len(known_encodings)}枚\n")


test_image_path = "test_images/test.jpg"
if not os.path.exists(test_image_path):
    print("テスト画像が見つかりません。")
    exit()

test_img = cv2.imread(test_image_path)
test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
test_img = cv2.resize(test_img, (160, 160))

test_emb = embedder.embeddings([test_img])[0]

similarities = cosine_similarity([test_emb], known_encodings)[0]

print(similarities)
best_match_idx = np.argmax(similarities)
best_score = similarities[best_match_idx]
predicted_name = known_names[best_match_idx]

print("\n===== 判定結果 =====")
print(f"推定人物: {predicted_name}")
print(f"類似度: {best_score:.4f}")
print("=====================")
