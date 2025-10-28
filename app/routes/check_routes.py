from fastapi import APIRouter

router = APIRouter(prefix="", tags=["check"])

@router.get("/")
def check_routes():
    return {"message":"動いてるぞ"}