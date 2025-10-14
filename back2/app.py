import os
import face_recognition
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

#顔の画像のサイズは160×160にそろえる

#データ登録
known_encodings = []
known_names = []

faces_dir = "faces_db"

for person_name in os.listdir(faces_dir):
    person_path = os.path.join(faces_dir, person_name)

    if not os.path.isdir(person_path):
        continue  # フォルダ以外はスキップ

    print(f"{person_name} を読み込み中...")

    for img_file in os.listdir(person_path):
        img_path = os.path.join(person_path, img_file)

        try:
            img = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(img)
            print(encodings)

            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
                print(f" {img_file} から特徴量を登録しました。")
            else:
                print(f"顔が検出されませんでした: {img_file}")

        except Exception as e:
            print(f"読み込みエラー: {img_file} ({e})")

print(f"\n登録完了: {len(set(known_names))}人 ({len(known_encodings)}枚)\n")


#テスト画像の判定
test_image_path = "test_images/image2.jpg"
if not os.path.exists(test_image_path):
    print("test_images/test.jpg が見つかりません。")
    exit()

test_img = face_recognition.load_image_file(test_image_path)
test_encodings = face_recognition.face_encodings(test_img)

if len(test_encodings) == 0:
    print("テスト画像から顔が検出されませんでした。")
    exit()

test_enc = test_encodings[0]

#類似度計算
similarities = cosine_similarity([test_enc], known_encodings)
print(similarities)
best_match_idx = np.argmax(similarities)
best_score = similarities[0][best_match_idx]
predicted_name = known_names[best_match_idx]

#結果出力
print("\n===== 判定結果 =====")
print(f"推定人物: {predicted_name}")
print(f"類似度: {best_score:.4f}")
print("=====================")
