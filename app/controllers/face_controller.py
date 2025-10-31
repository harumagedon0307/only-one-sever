from app.services import face_services
import numpy as np
import cv2
from starlette.responses import FileResponse

face_service = face_services.crasification_face() 

#顔認識
def crassification_face(img_bytes: bytes):

    npimg = np.frombuffer(img_bytes, np.uint8)

    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # 【重要: デコードが成功したかチェック】
    if img is None:
        # デコードに失敗した場合（ファイル破損、非対応フォーマットなど）
        print("ERROR: cv2.imdecode に失敗しました。バイナリデータが有効な画像ファイルではない可能性があります。")
        # 適切なエラー処理を行う
        raise ValueError("画像ファイルのデコードに失敗しました。")

    #face_imgから顔を抽出
    face_img = face_service.detection_face(img)

    #imgから顔を認識
    model_path = face_service.recognition_face(face_img)

    return FileResponse(model_path, media_type="gltf-binary")

"""  
#顔ベクトル登録
def Registration_face()
    abc
    """