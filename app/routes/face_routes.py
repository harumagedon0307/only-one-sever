from fastapi import APIRouter, Request, UploadFile, File
from app.controllers import face_controller
from starlette.responses import FileResponse, JSONResponse
import os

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

# ムキムキGLBファイルアップロード
@router.post("/upload_muscle_glb")
async def upload_muscle_glb(file: UploadFile = File(...)):
    """
    Unityから筋肉+服のGLBファイルを受信し、app/closet/test/に保存して返す
    """
    print("GLBファイル受信:", file.filename)
    
    # 保存先ディレクトリ（Maid.glbと同じ場所）
    save_dir = "app/closet/test"
    os.makedirs(save_dir, exist_ok=True)
    
    # ファイル名を固定（muscle_with_cloth.glb）
    save_path = os.path.join(save_dir, "muscle_with_cloth.glb")
    
    try:
        # GLBファイルを読み込んで保存
        glb_bytes = await file.read()
        with open(save_path, "wb") as f:
            f.write(glb_bytes)
        
        print(f"GLBファイル保存完了: {save_path} ({len(glb_bytes)} bytes)")
        
        # 保存したファイルを返す
        return FileResponse(save_path, media_type="model/gltf-binary", filename="muscle_with_cloth.glb")
        
    except Exception as e:
        print(f"GLBファイル保存エラー: {e}")
        return JSONResponse(content={
            "success": False,
            "error": str(e)
        }, status_code=500)

# 筋肉GLBファイル取得
@router.get("/get_muscle_glb")
async def get_muscle_glb():
    """
    保存されているmuscle_with_cloth.glbを返す
    """
    save_path = "app/closet/test/muscle_with_cloth.glb"
    if os.path.exists(save_path):
        return FileResponse(save_path, media_type="model/gltf-binary", filename="muscle_with_cloth.glb")
    else:
        return JSONResponse(content={
            "success": False,
            "error": "File not found"
        }, status_code=404)