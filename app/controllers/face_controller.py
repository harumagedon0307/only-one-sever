from app.services import face_services
import numpy as np
import cv2

face_service = face_services.crasification_face() 

#顔認識
def crassification_face(img_bytes: bytes):

    npimg = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    #face_imgから顔を抽出
    face_img = face_service.detection_face(img)

    #imgから顔を認識
    who = face_service.recognition_face(face_img)

    return who

"""  
#顔ベクトル登録
def Registration_face()
    abc
    """