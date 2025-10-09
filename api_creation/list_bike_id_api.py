from fastapi import FastAPI
from typing import List

app = FastAPI()

with open('data/list.txt', 'r') as f:
    my_list = [line.strip() for line in f]

@app.get("/")
def get_predictions():
    return {"message":"main directory"}

@app.get("/predictions", response_model=List[str])
def get_predictions():
    return my_list