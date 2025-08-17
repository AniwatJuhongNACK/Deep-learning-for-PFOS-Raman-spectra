#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 17 04:46:03 2024

@author: Aniwat
"""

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
#import albumentations as A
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

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Ramandata(Dataset):
  def __init__(self, Mixture, PFOS, transform=None):
    self.Mixture=Mixture
    self.PFOS=PFOS
    self.transform=transform

  def __len__(self):
    return len(self.Mixture)

  def __getitem__(self,index):
    x=self.Mixture[index].astype('float32')
    y=self.PFOS[index].astype('float32')


    sample={'input_spectrum': x, 'output_spectrum': y}
    return sample


class conv_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_c)

        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.relu = nn.ReLU()

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x

class encoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.conv = conv_block(in_c, out_c)
        self.pool = nn.MaxPool2d((2, 2))

    def forward(self, inputs):
        x = self.conv(inputs)
        p = self.pool(x)

        return x, p

class decoder_block(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.conv = conv_block(out_c+out_c, out_c)

    def forward(self, inputs, skip):
        x = self.up(inputs)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)
        return x

class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, in_chans=3, embed_dim=192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2


        self.proj = nn.Conv2d(
                in_chans,
                embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(
                x
            )  # (n_samples, embed_dim, n_patches ** 0.5, n_patches ** 0.5)
        x = x.flatten(2)  # (n_samples, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (n_samples, n_patches, embed_dim)

        return x


class Attention(nn.Module):
    def __init__(self, dim, n_heads=12, qkv_bias=True, attn_p=0., proj_p=0.):
        super().__init__()
        self.n_heads = n_heads
        self.dim = dim
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5  #### We have to reduce the value cuz we don't want to feed too large value to the softmax function. 

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)  ### 3 linear mapping (q,k,and v)
        self.attn_drop = nn.Dropout(attn_p)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_p)


        ### the dimnesion of the input and output of attention layers are the same. 
    def forward(self, x):
        n_samples, n_tokens, dim = x.shape

        if dim != self.dim:
            raise ValueError

        qkv = self.qkv(x)  # (n_samples, n_patches + 1, 3 * dim)
        qkv = qkv.reshape(
                n_samples, n_tokens, 3, self.n_heads, self.head_dim
        )  # (n_smaples, n_patches + 1, 3, n_heads, head_dim)
        qkv = qkv.permute(
                2, 0, 3, 1, 4
        )  # (3, n_samples, n_heads, n_patches + 1, head_dim)

        q, k, v = qkv[0], qkv[1], qkv[2]
        k_t = k.transpose(-2, -1)  # (n_samples, n_heads, head_dim, n_patches + 1)
        dp = (
            q @ k_t
        ) * self.scale # (n_samples, n_heads, n_patches + 1, n_patches + 1)
        attn = dp.softmax(dim=-1)  # (n_samples, n_heads, n_patches + 1, n_patches + 1)
        attn = self.attn_drop(attn)

        weighted_avg = attn @ v  # (n_samples, n_heads, n_patches +1, head_dim)
        weighted_avg = weighted_avg.transpose(
                1, 2
        )  # (n_samples, n_patches + 1, n_heads, head_dim)
        weighted_avg = weighted_avg.flatten(2)  # (n_samples, n_patches + 1, dim)

        x = self.proj(weighted_avg)  # (n_samples, n_patches + 1, dim)
        x = self.proj_drop(x)  # (n_samples, n_patches + 1, dim)

        return x


class MLP(nn.Module):

    def __init__(self, in_features, hidden_features, out_features, p=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        x = self.fc1(
                x
        ) # (n_samples, n_patches + 1, hidden_features)
        x = self.act(x)  # (n_samples, n_patches + 1, hidden_features)
        x = self.drop(x)  # (n_samples, n_patches + 1, hidden_features)
        x = self.fc2(x)  # (n_samples, n_patches + 1, out_features)
        x = self.drop(x)  # (n_samples, n_patches + 1, out_features)

        return x    


class Block(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4.0, qkv_bias=True, p=0., attn_p=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
                dim,
                n_heads=n_heads,
                qkv_bias=qkv_bias,
                attn_p=attn_p,
                proj_p=p
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden_features = int(dim * mlp_ratio)
        self.mlp = MLP(
                in_features=dim,
                hidden_features=hidden_features,
                out_features=dim,
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x
    


class VisionTransformer(nn.Module):
    def __init__(
            self,
            #img_size=384,
            img_size=256,
            #patch_size=16,
            patch_size=8,
            in_chans=3,
            #in_chans=256,
            n_classes=1024,
            embed_dim=192,  ### patch_size * patch_size *chanel

            depth=12,
            n_heads=12,
            mlp_ratio=4.,
            qkv_bias=True,
            p=0.,
            attn_p=0.,
            in_dim=192,
            hidden_dim=512,
            bottleneck_dim=256,
            n_layers=3,
            norm_last_layer=False,
            out_dim=1024
            
            
    ):
        super().__init__()
        
        
        if n_layers==1:
            self.mlp=nn.Linear(in_dim,bottleneck_dim)
        else:
            layers=[nn.Linear(in_dim,hidden_dim)]
            layers.append(nn.GELU())
            for _ in range(n_layers - 2):
                layers.append(nn.Linear(hidden_dim,hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim,bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        #self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        
        def _init_weights(self, m):
            """Initialize learnable parameters."""
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        

        self.patch_embed = PatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
                torch.zeros(1, 1 + self.patch_embed.n_patches, embed_dim)
        )
        self.pos_drop = nn.Dropout(p=p)

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    n_heads=n_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    p=p,
                    attn_p=attn_p,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, n_classes)
        self.conv1d_1=nn.Conv1d(1024,1024,kernel_size=1,stride=1,bias=False)


    def forward(self, x):
        n_samples = x.shape[0]
        x = self.patch_embed(x)

        cls_token = self.cls_token.expand(
                 n_samples, -1, -1
         )  # (n_samples, 1, embed_dim)
        x = torch.cat((cls_token, x), dim=1)  # (n_samples, 1 + n_patches, embed_dim)
        x = x + self.pos_embed  # (n_samples, 1 + n_patches, embed_dim)
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)  #[-1,577,768]

        cls_token_final = x[:, 0]  # just the CLS token  [-1,768] >>> class embbeding
        x = self.head(cls_token_final)
        x=x.unsqueeze_(-1)
        x=x.reshape([-1,32,32])
        return x    


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaleing with maxpool then double conv"""
    def __init__(self,in_channels, out_channels):
        super().__init__()
        self.maxpool_conv=nn.Sequential(nn.MaxPool2d(2),DoubleConv(in_channels,out_channels))
    def forward(self,x):
        return self.maxpool_conv(x)

#### this is for decoder #####
class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        #self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.conv=nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1),
                                nn.Sigmoid())

    def forward(self, x):
        return self.conv(x)


class Trans_Unet(nn.Module):
    def __init__(self,bilinear=False,n_channels=3):
        super().__init__()
        self.bilinear=bilinear
        # self.inc=DoubleConv
        # self.n_chanels=n_channels
        
        
        self.inc = DoubleConv(3, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        # factor = 2 if bilinear else 1
        # self.down4 = Down(512, 1024 // factor)
        self.conv1= nn.Conv2d(512, 1024, kernel_size=3, padding=1, bias=False)
        
        
        
        self.VIT=VisionTransformer()
        
        
        
        factor = 2 if bilinear else 1
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)  
        self.outc = nn.Conv2d(64, 1, kernel_size=1, padding=0)
        self.Activation_lastlayer=nn.Sigmoid()
        #self.outc=OutConv(64,1)

        
    def forward(self, x):
        
        
        #input_x=x
        out_vis= self.VIT(x)
        # out_vis2=torch.cat(512*[out_vis])
        # out_vis2=out_vis2.reshape([-1,512,32,32])
        # out_vis2=self.down4(out_vis2)
        
        
        # x1 =self.inc(x)
        # x2=self.down1(x1)
        # x3=self.down2(x2)
        # x4=self.down3(x3)  ### (1,512,64,64)
        # x5=self.down4(x4)  ## 
        # output_decoder=torch.mul(x5,out_vis2)

        # output=self.up1(output_decoder,x4)
        # output=self.up2(output,x3)
        # output=self.up3(output,x2) 
        # output=self.up4(output,x1)
        # output=self.outc(output)
        # output=self.Activation_lastlayer(output)

        output=out_vis
        return output


input_test=torch.rand(1,1,896).to(device)

G= Trans_Unet().to(device)


output_test=G(input_test)




# Train_Mixture_path='Dataset/Final_Input_mixture_train.npy'
# Train_PFOS_path='Dataset/Final_GT_PFOS_train.npy'
# Train_Mixture_spectra=np.load(Train_Mixture_path)
# Train_PFOS_spectra=np.load(Train_PFOS_path)

# Valid_Mixture_path='Dataset/Final_Input_mixture_valid.npy'
# Valid_PFOS_path='Dataset/Final_GT_PFOS_valid.npy'
# Valid_Mixture_spectra=np.load(Valid_Mixture_path)
# Valid_PFOS_spectra=np.load(Valid_PFOS_path)

# Test_Mixture_path='Dataset/Final_Input_mixture_test.npy'
# Test_PFOS_path='Dataset/Final_GT_PFOS_test.npy'
# Test_Mixture_spectra=np.load(Test_Mixture_path)
# Test_PFOS_spectra=np.load(Test_PFOS_path)




# G = ResUNet(4,True).to(device)
# # test_input=torch.rand(1,1,896).to(device)
# # test_ouput=G(test_input)
# # print(test_ouput.shape)

# batch_size=8
# num_epochs = 50
# lr = 1e-4
# criterion = nn.L1Loss().to(device)

# optimizer = torch.optim.Adam(G.parameters(), lr=lr)


# Raman_Dataset_Train = Ramandata(Train_Mixture_spectra,Train_PFOS_spectra)
# Raman_Dataset_Valid = Ramandata(Valid_Mixture_spectra,Valid_PFOS_spectra)
# Raman_Dataset_Test = Ramandata(Test_Mixture_spectra,Test_PFOS_spectra)
# train_loader = DataLoader(Raman_Dataset_Train, batch_size = batch_size, shuffle=True, num_workers = 4, pin_memory = True)
# valid_loader = DataLoader(Raman_Dataset_Valid, batch_size = batch_size, shuffle=False, num_workers = 4, pin_memory = True)
# test_loader = DataLoader(Raman_Dataset_Test, batch_size = batch_size, shuffle=False, num_workers = 4, pin_memory = True)

# def Train_normalize(x,y):
#   Max_x=torch.max(x)
#   Min_x=torch.min(x)

#   X_norm=(2*(x-Min_x)/(Max_x-Min_x))-1
#   Y_norm=(2*(y-Min_x)/(Max_x-Min_x))-1
#   return X_norm,Y_norm










# checkpoint_path='Weight/Final_Model1_V3.pth'


# for epoch in range(num_epochs):
    
#   sum_loss=0
#   C=0
#   for i, data in enumerate(train_loader):
#     inputs=data['input_spectrum']
#     outputs=data['output_spectrum']
#     inputs,outputs=Train_normalize(inputs,outputs)


#     inputs=inputs.unsqueeze(1).to(device)
#     outputs=outputs.unsqueeze(1).to(device)

#     Generated_spectra=G(inputs)
#     optimizer.zero_grad()
#     loss = criterion(Generated_spectra, outputs)
#     if (i%500==0):
#       print("Loss: {}".format(loss))

#     loss.backward()
#     optimizer.step()
#     sum_loss=sum_loss+loss
#     C=C+1
#   AVG_loss=sum_loss/C
#   print("Epoch {},  Epoch_loss {}".format(epoch,AVG_loss))


# torch.save(G.state_dict(), checkpoint_path)


# Generated_spectra.shape
# Geneated_test=Generated_spectra.squeeze()
# Geneated_test=Geneated_test.cpu().detach().numpy()
# Generated_result=Geneated_test[0,:]
# plt.plot(Generated_result)


# G= ResUNet(4,True).to(device)
# G.load_state_dict(torch.load(checkpoint_path))
# test_loader = DataLoader(Raman_Dataset_Test, batch_size = batch_size, shuffle=False, num_workers = 4, pin_memory = True)

# Generated_spectra_testing=[]
# MAE=[]
# loss = nn.L1Loss()

# for i, data in enumerate(test_loader):
#   #print(i)
#   inputs=data['input_spectrum']
#   outputs=data['output_spectrum']


#   inputs,outputs=Train_normalize(inputs,outputs)
#   inputs=inputs.unsqueeze(1).to(device)
#   outputs=outputs.unsqueeze(1).to(device)

#   Generated_spectra=G(inputs)


#   Geneated_test=Generated_spectra.squeeze()


#   Geneated_test=Geneated_test.cpu().detach().numpy()
#   GT_test=outputs.squeeze().cpu().detach().numpy()
#   Input_test=inputs.squeeze().cpu().detach().numpy()

#   mae=np.mean(np.abs(Geneated_test-GT_test))
#   MAE.append(mae)

#   #Generated_result=Geneated_test[0,:]
#   #Generated_spectra_testing.append(Generated_result)

# AVG_MAE=np.mean(MAE)
# print('Average MAE{}'.format(AVG_MAE))

# plt.plot(Geneated_test[0,:],label='Gen')


# plt.plot(GT_test[2,:]+0.5,label='GT')
# plt.plot(Geneated_test[2,:]+0.7,label='Gen')
# plt.plot(Input_test[2,:],label='Input_mixture')
# plt.legend()



# k=2
# plt.figure(2)
# plt.plot(GT_test[k,:]+0.5,label='GT')
# plt.plot(Geneated_test[k,:]+0.7,label='Gen')
# plt.plot(Input_test[k,:],label='Input_mixture')
# plt.legend()











