# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score,recall_score, f1_score, precision_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization,InputLayer,Conv2DTranspose,UpSampling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping
from keras.initializers import HeNormal, GlorotNormal

tf.__version__ #implemented 2.21.0

import kagglehub

kagglehub.__version__ #1.0.3

os.environ['KAGGLEHUB_CACHE'] = '/tmp/kagglehub_cache'

import kagglehub

# Download latest version
path = kagglehub.dataset_download("orvile/acrima-glaucoma-assessment-using-fundus-images")

print("Path to dataset files:", path)

tr_dir = '/tmp/kagglehub_cache/datasets/orvile/acrima-glaucoma-assessment-using-fundus-images/versions/1/Database/Images'

#If already downloaded, set directory as below
#tr_dir = '/kaggle/input/acrima-glaucoma-assessment-using-fundus-images/Database/Images'

Filename = pd.DataFrame(os.listdir(tr_dir),columns=["filename"])
Filename

Filename = Filename.sort_values(by=['filename'], ascending=True)

Filename.index = [i for i in range(0,705,1)]

Filename

def load_images_and_labels(image,label):
    IMG = []
    LB = []
    for index, row in label.iterrows():
        img_path = os.path.join(image, f"{row['filename']}")
        if os.path.exists(img_path):
            img = cv2.imread(img_path,cv2.IMREAD_COLOR_RGB)
            img = cv2.resize(img, (224, 224)) # Resize images
            IMG.append(img)
            if "_g_" in row['filename']:
              LB.append(1)
            else:
              LB.append(0)
            if len(LB)%100 == 0: print(index+1)
    return np.array(IMG), np.array(LB)

# Loading images and labels
X_1,tag1 = load_images_and_labels(tr_dir,Filename)

np.bincount(tag1)

#Example of dataset
plt.imshow(X_1[1,:,:,:])
print(tag1[1])

###Train/test data

X_1 = X_1/255.0 #rescaling

#reshuffling data
(X_tr,X_te3,tag_tr,tag_te) = train_test_split(X_1,tag1,test_size=0.5,shuffle=True,random_state=321)
print(np.bincount(np.int32(tag_tr)))

plt.imshow(X_tr[5,:,:,:])
print(tag_tr[5])





#################Defining causal_model

#Latent VAE + GAE
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


tf.keras.utils.set_random_seed(321)

class lighthcg(tf.keras.Model):
  def __init__(self,input_dim, latent_dim1,latent_dim2,h1,h2,h3,h4,d1,d1_2,d2):
    super(lighthcg, self).__init__()
    self.input_dim = input_dim
    self.latent_dim1 = latent_dim1
    self.latent_dim2 = latent_dim2
    self.h1 = h1
    self.h2 = h2
    self.h3 = h3
    self.h4 = h4
    self.d1 = d1
    self.d1_2 = d1_2
    self.d2 = d2


    k = tf.keras.initializers.HeNormal(123)
    self.Enc = Sequential([
        InputLayer(shape=(input_dim,input_dim,3)),
        Conv2D(filters=h1,kernel_size=4,strides=(2,2),activation="silu"),
        Conv2D(filters=h2,kernel_size=6,strides=(3,3),activation="silu"),
        Conv2D(filters=h3,kernel_size=4,strides=(2,2),activation="silu"),
        Conv2D(filters=h4,kernel_size=3,strides=(2,2),activation="silu"),
        Flatten(),
        Dense(units = d1,activation="elu",kernel_initializer=k),
        Dense(units = d1_2,activation="elu",kernel_initializer=k),
        Dense(units=(latent_dim1+latent_dim2)*2,kernel_initializer=k,activation="linear")
        ])

    self.Dec = Sequential([
        InputLayer(shape=(latent_dim1+latent_dim2,)),
        Dense(units=d1_2, activation="elu",kernel_initializer=k),
        Dense(units = d1,activation="elu",kernel_initializer=k),
        Dense(units=8*8*h4, activation="elu",kernel_initializer=k),
        tf.keras.layers.Reshape(target_shape=(8,8,h4)),
        Conv2DTranspose(filters=h3, kernel_size=3, strides=(2,2), activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=h2, kernel_size=4, strides=(2,2), activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=h1, kernel_size=6, strides=(3,3),activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=3, kernel_size=4, strides=(2,2), kernel_initializer=k,activation='sigmoid'),
        ])



    mat1 = np.zeros((latent_dim2+1)*(latent_dim2+1)*d2).reshape(latent_dim2+1,(latent_dim2+1)*d2)
    mat2 = np.zeros((latent_dim2+1)*d2*(latent_dim2+1)*d2).reshape((latent_dim2+1)*d2,(latent_dim2+1)*d2)
    mat3 = np.zeros((latent_dim2+1)*d2*(latent_dim2+1)).reshape((latent_dim2+1)*d2,(latent_dim2+1))
    mat0 = np.ones((latent_dim2+1,latent_dim2+1)).reshape(latent_dim2+1,-1)

    for i in range(latent_dim2+1):
      mat1[i,(d2*i):(d2*(i+1))] = 1
      mat2[(i*d2):((i+1)*d2),(d2*i):(d2*(i+1))] = 1
      mat3[(i*d2):((i+1)*d2),i] = 1
      mat0[i,i] = 0

    mat0[-1,:] = 0

    mask1 = np.array(mat1).reshape(latent_dim2+1,(latent_dim2+1)*d2)
    class mask_1(tf.keras.constraints.Constraint):
      def __call__(self,w):
        return tf.convert_to_tensor(mask1)*w


    mask2 = np.array(mat2).reshape((latent_dim2+1)*d2,(latent_dim2+1)*d2)
    class mask_2(tf.keras.constraints.Constraint):
      def __call__(self,w):
        return tf.convert_to_tensor(mask2)*w

    mask3 = np.array(mat3).reshape((latent_dim2+1)*d2,latent_dim2+1)
    class mask_3(tf.keras.constraints.Constraint):
      def __call__(self,w):
        return tf.convert_to_tensor(mask3)*w

    mask0 = np.array(mat0).reshape(latent_dim2+1,latent_dim2+1)
    class mask_0(tf.keras.constraints.Constraint):
      def __call__(self,w):
        return tf.convert_to_tensor(mask0)*w


    k2 = tf.keras.initializers.HeNormal(123)
    self.G_ENC = Sequential([
        InputLayer(shape=(latent_dim2+1,)),
        Dense(units = (latent_dim2+1)*d2, use_bias=False, kernel_initializer=k2,activation="elu",kernel_constraint=mask_1()),
        Dense(units = (latent_dim2+1)*d2, use_bias=False,kernel_initializer=k2,activation="elu",kernel_constraint=mask_2()),
        Dense(units=latent_dim2+1,use_bias=False,kernel_initializer=k2,activation="linear",kernel_constraint=mask_3())
        ])

    self.G_DEC = Sequential([
        InputLayer(shape=(latent_dim2+1,)),
        Dense(units = latent_dim2+1, use_bias=False,kernel_initializer='zeros',activation="linear",kernel_constraint=mask_0()),
        Dense(units = (latent_dim2+1)*d2, use_bias=False,kernel_initializer=k2,activation="elu",kernel_constraint=mask_1()),
        Dense(units = (latent_dim2+1)*d2, use_bias=False,kernel_initializer=k2,activation="elu",kernel_constraint=mask_2()),
        Dense(units=latent_dim2+1,use_bias=False,kernel_initializer=k2,activation="linear",kernel_constraint=mask_3())
        ])





  #@tf.function

  def enc(self, x): #returns encoded noise eps
    ec = self.Enc(x,training=True)
    mean, lv = tf.split(ec,num_or_size_splits=2,axis=1)
    return mean, lv #lv: log-variance


  def reparam(self, mean, lv):
    eps = tf.random.normal(shape=mean.shape) #seed not fixed for randomness
    return eps*tf.math.exp(lv*0.5) + mean #lv: log variance

  def lat_split(self,x):
    lat1, lat2 = tf.split(x, [self.latent_dim1, self.latent_dim2],axis=1)
    return lat1, lat2

  def dec(self,z, sigmoid=False):
    result = self.Dec(z,training=True)
    if sigmoid == True:
        result = tf.math.sigmoid(result)
        return result
    return result


  mse_loss = tf.keras.losses.MeanSquaredError()
  def gae_loss(self,x,y): #y used for weak supervision
    mean, lv = self.enc(x)
    z = self.reparam(mean, lv)
    z1,z2 = self.lat_split(z)
    z2 = tf.concat([z2,y.reshape(-1,1)],axis=1)
    z2_ = self.G_ENC(z2,training=True)
    z2_hat = self.G_DEC(z2_,training=True)
    return mse_loss(z2,z2_hat)



  b_loss2 = tf.keras.losses.BinaryCrossentropy()
  def C_ELBO_loss(model, x): #ELBO loss
    mean, lv = model.enc(x)
    z = model.reparam(mean, lv)
    z1,z2 = model.lat_split(z)
    z_ = tf.concat([z1,z2],axis=1)
    x_hat = model.dec(z_,sigmoid=False)
    flat = tf.keras.layers.Flatten()
    f_x_hat = flat(x_hat)
    f_x = flat(x)
    loss_2 = tf.norm(z, ord=2)
    return b_loss2(f_x,f_x_hat)+0.001*loss_2/2 #weighted, 0.001

  def rbf_(self,x,sig):
    x_norm = tf.reduce_sum(tf.square(x),axis=1,keepdims=True)
    dist = x_norm-2*tf.matmul(x,x,transpose_b=True)+tf.transpose(x_norm)
    return tf.exp(-dist/(2*sig**2))

  def HSIC(self,x,y,sig):
    x = tf.cast(x,tf.float32)
    y = tf.cast(y,tf.float32)
    if len(y.shape) == 1:
        y = tf.expand_dims(y, axis=1)
    n = tf.shape(x)[0]
    K = self.rbf_(x,sig)
    L = self.rbf_(y,sig)
    n_f = tf.cast(n,tf.float32)
    H = tf.eye(n, dtype=tf.float32)-tf.ones((n,n),dtype=tf.float32)/(n_f+1e-5)
    # centered kernels
    Kc = tf.matmul(tf.matmul(H, K), H)
    Lc = tf.matmul(tf.matmul(H, L), H)

    #normalized HSIC
    num = tf.linalg.trace(tf.matmul(Kc, Lc))
    den = tf.sqrt(tf.linalg.trace(tf.matmul(Kc, Kc)) * tf.linalg.trace(tf.matmul(Lc, Lc))) + 1e-5
    hsic_norm = num / den

    return hsic_norm

  def MI_loss(model,x,y,b):
    mean,lv = model.enc(x)
    z = model.reparam(mean,lv)
    z1, z2 = model.lat_split(z)
    hs_z1 = model.HSIC(z1,y,5e-3)
    hs_z2 = model.HSIC(z2,y,5e-3)
    MI_total = hs_z1-hs_z2*b
    return MI_total

  def MI_loss2(model,x,y,b):
    mean,lv = model.enc(x)
    z = model.reparam(mean,lv)
    z1, z2 = model.lat_split(z)
    hs_z1 = 0; hs_z2 = 0
    for i in range(z1.shape[1]):
      hs_z1 += model.HSIC(tf.expand_dims(z1[:,i], axis=1),y,1e-2) #
    for j in range(z2.shape[1]):
      hs_z2 += model.HSIC(tf.expand_dims(z2[:,j], axis=1),y,1e-2) #
    hs_z1 = hs_z1/z1.shape[1]
    hs_z2 = hs_z2/z2.shape[1]
    MI_total = hs_z1-hs_z2*b
    return MI_total

  #redundancy loss
  def MI_loss3(model,x,y):
    mean,lv = model.enc(x)
    z = model.reparam(mean,lv)
    z1, z2 = model.lat_split(z)
    hs_z12 = 0
    for j in range(z2.shape[1]-1):
      for i in range(j+1,z2.shape[1],1):
        hs_z12 += model.HSIC(tf.expand_dims(z2[:,j], axis=1),z2[:,i],1e-2) #
    hs_z12 = hs_z12/(z2.shape[1]*(z2.shape[1]-1)/2)
    MI_total = hs_z12
    return MI_total

################Defining Model (Implement fitted weights from training LightHCG_v2)

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

Epochs = 450
lat_dim_1 = 4
lat_dim_2 = 3

LightHCG = lighthcg(224,lat_dim_1,lat_dim_2,16,32,16,16,128,16,4)

LightHCG.Enc.build(input_shape=(None, 224, 224, 3))
LightHCG.Dec.build(input_shape=(None, lat_dim_1+lat_dim_2))
LightHCG.G_ENC.build(input_shape=(None, lat_dim_2+1))
LightHCG.G_DEC.build(input_shape=(None, lat_dim_2+1))

LightHCG.Enc.load_weights('lighthcg_Enc_RO_w4.weights.h5')
LightHCG.Dec.load_weights('lighthcg_Dec_RO_w4.weights.h5')
LightHCG.G_ENC.load_weights('lighthcg_G_ENC_RO_w4.weights.h5')
LightHCG.G_DEC.load_weights('lighthcg_G_DEC_RO_w4.weights.h5')

###########################

#causal weighted adjacency matrix(fitted)
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.array(LightHCG.G_DEC.weights[0]), cmap="vlag",center=0)
plt.show()

#binarized adjacency matrix
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.where(np.abs(np.array(LightHCG.G_DEC.weights[0]))> np.quantile(np.abs(np.array(LightHCG.G_DEC.weights[0])),0.8),1,0), cmap="gray_r",linewidths=1,linecolor="black")
plt.show()

tf.keras.utils.set_random_seed(321321) #
mean, lv = LightHCG.enc(X_tr)
z = LightHCG.reparam(mean, lv)
z1,z2 = LightHCG.lat_split(z)
z_ = tf.concat([z1,z2],axis=1)
x_hat = LightHCG.dec(z_, sigmoid=False)

#Post-Noise Centering

g_enc_z = LightHCG.G_ENC(tf.concat([z2,tag_tr.reshape(-1,1)],axis=1))
z_hat = LightHCG.G_DEC(g_enc_z)

res = tf.concat([z2,tag_tr.reshape(-1,1)],axis=1) - z_hat #Residual
mean_est = tf.reduce_mean(res,axis=0) #Sample Mean estimate
z_hat_adj = z_hat + mean_est #adjustment

#plt.scatter(z_[:,4],z_hat[:,-1])

samp_idx = 115 #115
print(np.array(z_[samp_idx,:])[4])

from matplotlib.animation import FuncAnimation

# Setting original image idx
print(tag_tr[samp_idx])

# Intervention values
set1 = np.linspace(np.array(z_[samp_idx,:])[4].item(), 0.085, num=120)
set1 = np.concatenate([np.linspace(np.array(z_[samp_idx,:])[4].item(), np.array(z_[samp_idx,:])[4].item()-(set1[0]-set1[1])*0.5, num=20),set1[1:]],axis=0)

#samp_idx = 52 #52
#print(np.array(z_[samp_idx,:])[4])

#from matplotlib.animation import FuncAnimation

# Setting original image idx
#print(tag_tr[samp_idx])

# Intervention values
#set1 = np.linspace(np.array(z_[samp_idx,:])[4].item(), 0.108, num=120)
#set1 = np.concatenate([np.linspace(np.array(z_[samp_idx,:])[4].item(), np.array(z_[samp_idx,:])[4].item()+(set1[1]-set1[0])*0.5, num=20),set1[1:]],axis=0)

fig, ax = plt.subplots(figsize=(6, 6))
ax.axis("off")

# First: Original value based
m = 0
intv = np.array(z_[samp_idx,:])
intv[4] = set1[m]
intv_ = tf.reshape(tf.convert_to_tensor(intv, dtype=tf.float32),[1,7])
g_enc_z = LightHCG.G_ENC(tf.concat([intv_[:,4:],tf.zeros(shape=(1,1))],axis=1))
z_hat2_adj = LightHCG.G_DEC(g_enc_z)+mean_est
intv_result = tf.concat([intv_[:,:4],z_hat2_adj[:,:3]],axis=1)
intv_result=np.array(intv_result)
intv_result[:,4] = set1[m] #Intervention target: neuroretinal rim
intv_result[:,5] = intv[5] #neovascularization fixed due to lack of causal identification
intv_result = tf.reshape(tf.convert_to_tensor(intv_result, dtype=tf.float32),[1,7])
intv_visual = LightHCG.dec(intv_result, sigmoid=False)

gray_img = cv2.cvtColor(intv_visual[0,:,:,:].numpy(), cv2.COLOR_RGB2GRAY)
original_1 = cv2.cvtColor(np.array(x_hat[samp_idx,:,:,:]),cv2.COLOR_RGB2GRAY); B = cv2.absdiff(gray_img,original_1)
alteration = np.where(B>np.quantile(B,0.9),1,np.where(B>np.quantile(B,0.75),0.8,np.where(B>np.quantile(B,0.7),0.6,0))) #
alteration = alteration*255.0
img_blue_mapped = cv2.applyColorMap(alteration.astype(np.uint8), cv2.COLORMAP_OCEAN)

img_blue_mapped_ = img_blue_mapped.copy()
target1 = cv2.cvtColor(img_blue_mapped_, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(target1, -1, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)


contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
l_contour = sorted(contours, key=cv2.contourArea, reverse=True)[:2] #

img_blue_mapped = cv2.cvtColor(img_blue_mapped, cv2.COLOR_BGR2RGB)
alpha = 1.0
result = cv2.addWeighted(X_tr[samp_idx,:,:,:], alpha, img_blue_mapped.astype(np.float64)/255.0, 1 - alpha, 0) #
result = (result * 255).astype(np.uint8)
cv2.drawContours(result, l_contour, -1, (0, 0, 255), 1)
result = result.astype(np.float32) / 255.0
im = ax.imshow(result)
title = ax.set_title(f"intervention: {set1[m]:.4f}")

#Update: Intervention value based
def update(frame_idx):
  m = frame_idx
  intv = np.array(z_[samp_idx,:])
  intv[4] = set1[m]
  intv_ = tf.reshape(tf.convert_to_tensor(intv, dtype=tf.float32),[1,7])
  g_enc_z = LightHCG.G_ENC(tf.concat([intv_[:,4:],tf.zeros(shape=(1,1))],axis=1))
  z_hat2_adj = LightHCG.G_DEC(g_enc_z)+mean_est
  intv_result = tf.concat([intv_[:,:4],z_hat2_adj[:,:3]],axis=1)
  intv_result=np.array(intv_result)
  intv_result[:,4] = set1[m] #Intervention target: neuroretinal rim
  intv_result[:,5] = intv[5] #neovascularization fixed due to lack of causal identification
  intv_result = tf.reshape(tf.convert_to_tensor(intv_result, dtype=tf.float32),[1,7])
  intv_visual = LightHCG.dec(intv_result, sigmoid=False)

  gray_img = cv2.cvtColor(intv_visual[0,:,:,:].numpy(), cv2.COLOR_RGB2GRAY)
  original_1 = cv2.cvtColor(np.array(x_hat[samp_idx,:,:,:]),cv2.COLOR_RGB2GRAY); B = cv2.absdiff(gray_img,original_1)
  alteration = np.where(B>np.quantile(B,0.9),1,np.where(B>np.quantile(B,0.75),0.8,np.where(B>np.quantile(B,0.7),0.6,0)))
  alteration = alteration*255.0
  img_blue_mapped = cv2.applyColorMap(alteration.astype(np.uint8), cv2.COLORMAP_OCEAN)

  img_blue_mapped_ = img_blue_mapped.copy()
  target1 = cv2.cvtColor(img_blue_mapped_, cv2.COLOR_BGR2GRAY)
  _, thresh = cv2.threshold(target1, -1, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

  contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
  l_contour = sorted(contours, key=cv2.contourArea, reverse=True)[:2]

  img_blue_mapped = cv2.cvtColor(img_blue_mapped, cv2.COLOR_BGR2RGB)
  alpha = 0.8
  result = cv2.addWeighted(X_tr[samp_idx,:,:,:], alpha, img_blue_mapped.astype(np.float64)/255.0, 1 - alpha, 0) #
  result = (result * 255).astype(np.uint8)
  cv2.drawContours(result, l_contour, -1, (0, 0, 255), 1)
  result = result.astype(np.float32) / 255.0
  im.set_data(result)
  title.set_text(f"intervention: {set1[m]:.4f}")


  return [im, title]

ani = FuncAnimation(fig, update, frames=len(set1), interval=70, blit=True)
ani.save("Intervention_type1.mp4", writer="ffmpeg",fps=11, dpi=200)

#plt.close()

from IPython.display import HTML

#Converting MP4 to HTML for visualization, idx: 115
#HTML(ani.to_html5_video().replace('loop', ''))

#Converting MP4 to HTML for visualization, idx: 52
#HTML(ani.to_html5_video().replace('loop', ''))

###########################

# Image idx: 115
plt.imshow(X_tr[samp_idx,:,:,:]);
plt.grid()

# Image idx: 52
plt.imshow(X_tr[samp_idx,:,:,:]);
plt.grid()

