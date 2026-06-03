import torch

obj = torch.load("D:\Python Testing\model-01.pkl", map_location="cpu")

print(type(obj))