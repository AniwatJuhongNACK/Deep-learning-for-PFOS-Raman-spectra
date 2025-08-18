import os
import random
import numpy as np
import PIL
from PIL import ImageOps
from tqdm import tqdm
from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import csv
from functools import partial
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
import torch
from PIL import Image
from torch import nn
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import center_crop
from torchvision.utils import make_grid
import copy
import logging
from tqdm.auto import tqdm
import random
import albumentations as A
from os.path import join as pjoin
from collections import OrderedDict
import cv2
from os.path import join as pjoin
from torchsummary import summary
import seaborn as sns
import torch.nn.functional as F
from torch.optim import AdamW, Adam
#from Renishawread import Renishaw_single_scan
import math
import time
from scipy import signal


device = 'cuda' if torch.cuda.is_available() else 'cpu'


Actual_test='/Actual_Test_data.npy'
Actual_train='/Actual_Train_data.npy'


Simulated_test='/Simulated_Test_data.npy'
Simulated_train='/Simulated_Train_data.npy'

### Spctral size = 896 ###
Actual_train_data=np.load(Actual_train)
Simulated_train_data=np.load(Simulated_train)

Actual_test_data=np.load(Actual_test)
Simulated_test_data=np.load(Simulated_test)


Max_all_data=np.max(np.concatenate((Actual_train_data,Simulated_train_data,Actual_test_data,Simulated_test_data),axis=1))
Min_all=np.min(np.concatenate((Actual_train_data,Simulated_train_data,Actual_test_data,Simulated_test_data),axis=1))



def Normalize_Numpy(Max_value,Min_Value,Data):
  normalized_data = (2*(Data - Min_Value) / (Max_value - Min_Value))-1
  return normalized_data


Final_train_data=np.concatenate((Actual_train_data,Simulated_train_data),axis=1)
Final_test_data=np.concatenate((Actual_test_data,Simulated_test_data),axis=1)

Final_train_data=Normalize_Numpy(Max_all_data,Min_all,Final_train_data)  ### Normalize to the range of -1 and 1
Final_test_data=Normalize_Numpy(Max_all_data,Min_all,Final_test_data) ### Normalize to the range of -1 and 1

Final_train_data=Final_train_data[0:896,:,:]
Final_test_data=Final_test_data[0:896,:,:]



class BasicConv(nn.Module):
    def __init__(self, channels_in, channels_out, batch_norm):
        super(BasicConv, self).__init__()
        basic_conv = [nn.Conv1d(channels_in, channels_out, kernel_size = 3, stride = 1, padding = 1, bias = True)]
        basic_conv.append(nn.PReLU())
        if batch_norm:
            basic_conv.append(nn.BatchNorm1d(channels_out))

        self.body = nn.Sequential(*basic_conv)

    def forward(self, x):
        return self.body(x)

class ResUNetConv(nn.Module):
    def __init__(self, num_convs, channels, batch_norm):
        super(ResUNetConv, self).__init__()
        unet_conv = []
        for _ in range(num_convs):
            unet_conv.append(nn.Conv1d(channels, channels, kernel_size = 3, stride = 1, padding = 1, bias = True))
            unet_conv.append(nn.PReLU())
            if batch_norm:
                unet_conv.append(nn.BatchNorm1d(channels))

        self.body = nn.Sequential(*unet_conv)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res

class decoder_block(nn.Module):
    def __init__(self,in_c,out_c):
        super().__init__()

        self.up=nn.ConvTranspose1d(in_c,out_c,kernel_size=2,stride=2,padding=0)
        self.conv_block=BasicConv(in_c, out_c, True)
        self.ResConv=ResUNetConv(4, out_c, True)

        # self.up_resconv=UP_ResUNetConv(4, out_c, True)

    def forward(self,x,skip):
        x=self.up(x)
        x=torch.cat([x,skip],axis=1)
        x=self.conv_block(x)
        x=self.ResConv(x)
        return x

class ResUNet(nn.Module):
    def __init__(self, num_convs, batch_norm):

        super(ResUNet, self).__init__()


        ### Encoder part ###
        res_conv1 = [BasicConv(1, 64, batch_norm)]
        res_conv1.append(ResUNetConv(num_convs, 64, batch_norm))
        self.conv1 = nn.Sequential(*res_conv1)


        res_conv2 = [BasicConv(64, 128, batch_norm)]
        res_conv2.append(ResUNetConv(num_convs, 128, batch_norm))
        self.conv2 = nn.Sequential(*res_conv2)

        res_conv3 = [BasicConv(128, 256, batch_norm)]
        res_conv3.append(ResUNetConv(num_convs, 256, batch_norm))
        self.conv3 = nn.Sequential(*res_conv3)

        res_conv4 = [BasicConv(256, 512, batch_norm)]
        res_conv4.append(ResUNetConv(num_convs, 512, batch_norm))
        self.conv4 = nn.Sequential(*res_conv4)

        self.Maxpool = nn.MaxPool1d(2)

        ### Bottle neck ###
        res_conv5 = [BasicConv(512, 1024, batch_norm)]
        res_conv5.append(ResUNetConv(num_convs, 1024, batch_norm))
        self.conv5 = nn.Sequential(*res_conv5)


        ### Decoder part ###

        self.decoder_4=decoder_block(1024,512)
        self.decoder_3=decoder_block(512,256)
        self.decoder_2=decoder_block(256,128)
        self.decoder_2=decoder_block(256,128)
        self.decoder_1=decoder_block(128,64)



        Final_decoder=[nn.ConvTranspose1d(64,32,kernel_size=2,stride=2,padding=0)]
        Final_decoder.append(ResUNetConv(num_convs, 32, batch_norm))
        self.Final_layer=nn.Sequential(*Final_decoder)


        output_layer=[BasicConv(96, 1, batch_norm)]
        output_layer.append(nn.Tanh())
        self.output=nn.Sequential(*output_layer)


    def forward(self, x):

        ### Encoder part ###

        x1 = self.conv1(x)   ### 1,64,896
        E1 = self.Maxpool(x1)

        x2 = self.conv2(E1)
        E2 = self.Maxpool(x2)   ### 1,128,225

        x3 = self.conv3(E2)
        E3 = self.Maxpool(x3)  ### 1,256,112

        x4 = self.conv4(E3)
        E4 = self.Maxpool(x4) ## 1,512,56

        ### Bottle neck###
        x5 = self.conv5(E4)  ## 1,1024, 56
        BN = self.Maxpool(x5)
        ### Decoder part ###

        D5 = self.decoder_4(BN,E4)
        D4 = self.decoder_3(D5,E3)  #### 1,256,112
        D3 = self.decoder_2(D4,E2)  #### 1,128,224
        D2 = self.decoder_1(D3,E1)  #### 1,64,448


        D1=self.Final_layer(D2) ### 1,32,896
        D1=torch.cat([D1,x1],axis=1) ##1,96,896
        output=self.output(D1)


        return output




checkpoint_path='/Unet_PFOS_Final_2025.pth'
G= ResUNet(4,True).to(device)
G.load_state_dict(torch.load(checkpoint_path))
G.eval()


class Ramandata(Dataset):
  def __init__(self, Mixture_input, PFOS_GT, transform=None):
    self.Mixture_input=Mixture_input
    self.PFOS_GT=PFOS_GT
    self.transform=transform

  def __len__(self):
    return len(self.Mixture_input)

  def __getitem__(self,index):

    x=self.Mixture_input[index].astype('float32')
    y=self.PFOS_GT[index].astype('float32')


    sample={'input_spectrum': x, 'output_spectrum': y}
    return sample



Test_input=np.transpose(Final_test_data[:,:,0])
Test_GT=np.transpose(Final_test_data[:,:,1])

batch_size=1
Test_Dataset = Ramandata(Test_input,Test_GT)
test_loader = DataLoader(Test_Dataset, batch_size = batch_size, shuffle=False, num_workers = 4, pin_memory = True)



def mean(arr):
    return sum(arr) / len(arr)
# function to calculate cross-correlation
def cross_correlation(x, y):
    # Calculate means
    x_mean = mean(x)
    y_mean = mean(y)

    # Calculate numerator
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))

    # Calculate denominators
    x_sq_diff = sum((a - x_mean) ** 2 for a in x)
    y_sq_diff = sum((b - y_mean) ** 2 for b in y)
    denominator = math.sqrt(x_sq_diff * y_sq_diff)
    correlation = numerator / denominator

    return correlation



K=0
MAE=[]
CC=[]


GT_PFOS_NP=[]
Gen_PFOS_NP=[]
Input_mixture_NP=[]

loop=tqdm(enumerate(test_loader),total=len(test_loader))
for batch_idx,(Data) in loop:
    Input_mixture=Data['input_spectrum']
    GT_PFOS=Data['output_spectrum']
    Input_mixture=Input_mixture.unsqueeze(1).to(device)
    GT_PFOS=GT_PFOS.unsqueeze(1).to(device)

    Gen_PFOS=G(Input_mixture)

    Gen_test=Gen_PFOS[0,:,:]
    Gen_test=(torch.squeeze(Gen_test)).to('cpu').detach().numpy()
    GT_test=(torch.squeeze(GT_PFOS)).to('cpu').detach().numpy()
    Input_test=(torch.squeeze(Input_mixture)).to('cpu').detach().numpy()

    mae=np.mean(np.abs(Gen_test-GT_test))
    MAE.append(mae)

    cc=cross_correlation(Gen_test,GT_test)
    CC.append(cc)

    Input_mixture_NP.append(Input_test)
    Gen_PFOS_NP.append(Gen_test)
    GT_PFOS_NP.append(GT_test)

AVG_MAE=np.mean(MAE)
STD_MAE=np.std(MAE)
print(AVG_MAE)
print(STD_MAE)


AVG_CC=np.mean(CC)
STD_CC=np.std(CC)
print(AVG_CC)
print(STD_CC)





