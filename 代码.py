test
python run.py  --img-path ./data --grayscale --pred-only

train
export LOCAL_RANK=0
python trainnew.py
