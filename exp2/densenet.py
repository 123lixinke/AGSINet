import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.optim as optim
from sklearn.model_selection import KFold
from torchvision import models

# Instantiate model
densenet_model = models.densenet121(num_classes=2)

next50_model = models.resnext50_32x4d()
next50_model.num_classes = 2
