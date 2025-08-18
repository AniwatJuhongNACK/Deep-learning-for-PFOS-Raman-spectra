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


class PatchEmbed(nn.Module):
    def __init__(self, spectral_size=896, patch_size=1, in_chans=1, embed_dim=192):
        super().__init__()
        self.spectral_size = spectral_size
        self.patch_size = patch_size
        self.n_patches = (spectral_size // patch_size) ** 2


        self.proj = nn.Conv1d(
                in_chans,
                embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)  ### 1,192,896 > # samples, embed_dim, # spectral
        x=x.transpose(1,2) ### 1,896,192 > # samples, #spectral, embed_dim
        return x




class Attention(nn.Module):
    def __init__(self, dim, n_heads=12, qkv_bias=True, attn_p=0., proj_p=0.):
        super().__init__()
        self.n_heads = n_heads
        self.dim = dim ### embeded_dim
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

###############################################################################
class Signal_Transformer(nn.Module):
    def __init__(
            self,

            Spectral_size=896,
            patch_size=1,
            in_chans=1,
            #in_chans=256,
            n_features=28,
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
                spectral_size=Spectral_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + Spectral_size, embed_dim))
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
        self.head = nn.Linear(embed_dim, n_features)
        self.conv1d_1=nn.Conv1d(1024,1024,kernel_size=1,stride=1,bias=False)


    def forward(self, x):
        n_samples = x.shape[0]
        x = self.patch_embed(x)

        cls_token = self.cls_token.expand(n_samples, -1, -1)  # (n_samples, 1, embed_dim)
        x = torch.cat((cls_token, x), dim=1)  # (n_samples, 1 + n_patches, embed_dim)
        x = x + self.pos_embed  # (n_samples, 1 + n_patches, embed_dim)
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)  #[1,870,192]

        cls_token_final = x[:, 0]  # just the CLS token  [1,192] >>> class embbeding
        x = self.head(cls_token_final)
        # x=x.unsqueeze_(-1)
        x=x.reshape([-1,1,28]) ### [1,28,28]
        return x

###############################################################################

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

class Trasn_ResUNet(nn.Module):
    def __init__(self, num_convs=4, batch_norm=True):

        super(Trasn_ResUNet, self).__init__()



        self.Spectral_trans=Signal_Transformer()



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



        ### Spectral_transformer


        ST=self.Spectral_trans(x)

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
        BN = self.Maxpool(x5) ##1,1024,28

        Output_Decoder=torch.mul(BN,ST)


        ### Decoder part ###
        D5 = self.decoder_4(Output_Decoder,E4)
        D4 = self.decoder_3(D5,E3)  #### 1,256,112
        D3 = self.decoder_2(D4,E2)  #### 1,128,224
        D2 = self.decoder_1(D3,E1)  #### 1,64,448
        D1=self.Final_layer(D2) ### 1,32,896
        D1=torch.cat([D1,x1],axis=1) ##1,96,896
        output=self.output(D1)
        return output


checkpoint_path='/Transfomer_PFOS_Final_2025.pth'
G= Trasn_ResUNet(4,True).to(device)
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





