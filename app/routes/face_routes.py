from fastapi import APIRouter, UploadFile, File
from app.controllers import face_controller

router = APIRouter(prefix="/face", tags=["face"])

#顔認識
@router.post("/classification_face")
async def classification_face(face_img: UploadFile = File(...)):
    print("ファイル受信:", face_img.filename)
    img_bytes = await face_img.read()
    return face_controller.crassification_face(img_bytes)

#顔ベクトル登録
@router.post("/Registration_face")
def Registration_face():
    return face_controller.Registration_face()