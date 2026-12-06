from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import db
from app.api import dataset, elements, models

app = FastAPI(title="BuvisDataExtractor")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    db.init_db()


app.include_router(models.router)
app.include_router(elements.router)
app.include_router(dataset.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}
