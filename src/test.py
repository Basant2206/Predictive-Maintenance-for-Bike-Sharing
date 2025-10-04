import os
os.makedirs("data", exist_ok=True)
with open("data/test2.csv", "w") as f:
    f.write("id,value\n1,100\n2,200\n")
