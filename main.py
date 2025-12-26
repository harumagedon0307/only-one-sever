from fastapi import FastAPI
import uvicorn
from app.routes import face_routes, check_routes

app = FastAPI()

app.include_router(check_routes.router)
app.include_router(face_routes.router)
#app.include_router(create_routes.router)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="debug")