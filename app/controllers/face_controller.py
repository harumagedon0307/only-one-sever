from app.services import face_services
import numpy as np
import cv2

# サービスをインスタンス化
face_service = face_services.classification_face() 

#顔認識
def classification_face(img_bytes: bytes):
    """
    画像バイトデータを受け取り、顔認識を実行して結果を辞書で返す。
    """
    npimg = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        print("ERROR: cv2.imdecode failed. The image data may be corrupt or in an unsupported format.")
        return {"success": False, "message": "Failed to decode image file."}

    # 顔を検出
    print("detection_faceの呼び出し")
    face_img = face_service.detection_face(img)

    # 検出した顔を認識
    print("recognition_faceの呼び出し")
    result = face_service.recognition_face(face_img)

    return result

"""  
#顔ベクトル登録
def Registration_face()
    abc
    """