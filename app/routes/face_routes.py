from fastapi import APIRouter, Request, UploadFile, File
from app.controllers import face_controller
from starlette.responses import FileResponse, JSONResponse

router = APIRouter(prefix="/face", tags=["face"])

# 顔認識
@router.post("/classification_face")
async def classification_face(file: UploadFile = File(...)): # <-- 引数を変更
    # Unityから送信されたフィールド名は 'file' に設定されているため、引数名を 'file' に
    print("ファイル受信:", file.filename)
    img_bytes = await file.read()
    
    # img_bytes (生のJPEGバイナリデータ) をコントローラーに渡す
    result = face_controller.classification_face(img_bytes)

    if result.get("success") and result.get("model_path"):
        return FileResponse(result["model_path"], media_type="model/gltf-binary")
    else:
        return JSONResponse(content=result)

#顔ベクトル登録
@router.post("/Registration_face")
def Registration_face():
    return face_controller.Registration_face()