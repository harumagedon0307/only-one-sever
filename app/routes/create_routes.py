from fastapi import APIRouter, Request, UploadFile, File
from app.controllers import face_controller
from starlette.responses import FileResponse, JSONResponse

router = APIRouter(prefix="/face", tags=["face"])

# 顔認識
@router.post("/clothes_create")
async def classification_face(texture: UploadFile = File(...)): # <-- 引数を変更
    # Unityから送信されたフィールド名は 'file' に設定されているため、引数名を 'file' に
    print("ファイル受信:", texture.filename)
    
    return await apply_texture_to_model(model, texture)