from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel

app = FastAPI(
    title="Startup Spells Blogs",
    description="API for accessing scraped blog data from Startup Spells and chatbot integration on that blog's content.",
    version="1.0.0"
)

class BlogRequest(BaseModel):
    query: str
    
@app.post("/ask")

@app.get("/")
def read_root():
    return {"Message": "Welcome to the Startup Spells Blogs API"}

