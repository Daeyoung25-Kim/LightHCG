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

tf.__version__ #implemented 2.22.0, Google Colab T4 GPU, CPU environments implemented

#Downloaded Rim-One DL zip file from the original repository: https://github.com/miag-ull/rim-one-dl

!unzip /content/RIM-ONE_DL_images.zip -d /content/RIM-ONE_DL_images

tr_dir = '/content/RIM-ONE_DL_images/RIM-ONE_DL_images/partitioned_randomly'

#Training Data
list_tr = os.listdir(tr_dir+'//training_set/glaucoma')+os.listdir(tr_dir+'/training_set/normal')
g_label_tr = [1 for i in range(len(os.listdir(tr_dir+'/training_set/glaucoma')))]+[0 for i in range(len(os.listdir(tr_dir+'/training_set/normal')))]
len(list_tr)

#Test Data
list_te = os.listdir(tr_dir+'/test_set/glaucoma')+os.listdir(tr_dir+'/test_set/normal')
g_label_te = [1 for i in range(len(os.listdir(tr_dir+'/test_set/glaucoma')))]+[0 for i in range(len(os.listdir(tr_dir+'/test_set/normal')))]
len(list_te)

tr_csv_f = pd.DataFrame({'ImageName':list_tr,'glaucoma':g_label_tr})

tr_csv_f

te_csv_f = pd.DataFrame({'ImageName':list_te,'glaucoma':g_label_te})

te_csv_f

#Sorting File names for analytic reproducibility
tr_csv_f = tr_csv_f.sort_values(by=['ImageName'], ascending=True)
te_csv_f = te_csv_f.sort_values(by=['ImageName'], ascending=True)

tr_csv_f.index = [i for i in range(0,339,1)]
te_csv_f.index = [i for i in range(0,146,1)]

tr_csv_f.head(5)

def load_images_and_labels(base_dirs,label):
    IMG = []
    LB = []
    for index, row in label.iterrows():
        img_path = next((os.path.join(d, f"{row['ImageName']}") for d in base_dirs if os.path.exists(os.path.join(d, f"{row['ImageName']}"))), None)
        if os.path.exists(img_path):
            img = cv2.imread(img_path,cv2.IMREAD_COLOR_RGB)
            img = cv2.resize(img, (224, 224)) # Resize images
            IMG.append(img)
            if row['glaucoma']==0:
              LB.append(0)
            else:
              LB.append(1)
            if len(LB)%100 == 0: print(index+1)
    return np.array(IMG), np.array(LB)

# Loading images and labels
X_1,tag1 = load_images_and_labels([tr_dir+'/training_set/normal',tr_dir+'/training_set/glaucoma'],tr_csv_f)

X2, tag2 = load_images_and_labels([tr_dir+'/test_set/normal',tr_dir+'/test_set/glaucoma'],te_csv_f)

#Test data permutation
X2 = X2/255.0

np.random.seed(321)
per = np.random.permutation(len(X2))

X2 = X2[per]
tag2 = tag2[per]

np.bincount(tag2)

#Example of dataset
plt.imshow(X_1[1,:,:,:])
print(tag1[1])

###Train/val data

X_1 = X_1/255.0 #rescaling

#reshuffling data
(X_tr,X_tr3,tag_tr,tag_tr3) = train_test_split(X_1,tag1,test_size=0.1,shuffle=True,random_state=321) #321
print(np.bincount(np.int32(tag_tr)))

plt.imshow(X_tr[5,:,:,:])
print(tag_tr[5])

#Vessel enhancement function
def vessel_extract(X__,idx):
  ex_idx = idx
  gray_img = cv2.cvtColor(np.squeeze(X__[ex_idx,:,:,:]).astype(np.float32), cv2.COLOR_RGB2GRAY)
  clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
  rt_clahe = clahe.apply((gray_img*255).astype(np.uint8))

  _, thresh = cv2.threshold(rt_clahe, -1, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

  contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
  l_contour = sorted(contours, key=cv2.contourArea, reverse=True)[:-1]
  one_result =cv2.drawContours((X__[ex_idx,:,:,:]*255).copy().astype(np.uint8), l_contour, -1, 0, thickness=cv2.FILLED)/255
  one_result = cv2.cvtColor(one_result.astype(np.float32), cv2.COLOR_RGB2GRAY)
  clahe2 = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(6, 6)) #1.5
  rt_clahe2 = clahe2.apply((one_result*255).astype(np.uint8))
  return rt_clahe2

gray_vessel = []
for i in range(X_tr.shape[0]):
  ex_ = vessel_extract(X_tr,i)/255
  gray_vessel.append(ex_)

gray_vessel = np.array(gray_vessel)

plt.imshow(gray_vessel[80,:,:],cmap="gray");

#################Defining model LightHCG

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
      hs_z1 += model.HSIC(tf.expand_dims(z1[:,i], axis=1),y,5e-2) #
    for j in range(z2.shape[1]):
      hs_z2 += model.HSIC(tf.expand_dims(z2[:,j], axis=1),y,5e-2) #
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
      for i in range(j+1,z2.shape[1],1): #
        hs_z12 += model.HSIC(tf.expand_dims(z2[:,j], axis=1),z2[:,i],5e-3) #
    hs_z12 = hs_z12/(z2.shape[1]*(z2.shape[1]-1)/2) #
    MI_total = hs_z12
    return MI_total

################Defining Model

#Use weights from fitted results(below) if training is complete
tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

Epochs = 500
lat_dim_1 = 4
lat_dim_2 = 3

LightHCG = lighthcg(224,lat_dim_1,lat_dim_2,16,32,16,16,128,32,4)

LightHCG.Enc.build(input_shape=(None, 224, 224, 3))
LightHCG.Dec.build(input_shape=(None, lat_dim_1+lat_dim_2))
LightHCG.G_ENC.build(input_shape=(None, lat_dim_2+1))
LightHCG.G_DEC.build(input_shape=(None, lat_dim_2+1))

LightHCG.Enc.load_weights('lighthcg_Enc_RO_w5.weights.h5')
LightHCG.Dec.load_weights('lighthcg_Dec_RO_w5.weights.h5')
LightHCG.G_ENC.load_weights('lighthcg_G_ENC_RO_w5.weights.h5')
LightHCG.G_DEC.load_weights('lighthcg_G_DEC_RO_w5.weights.h5')

#Updating LightHCG model

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

tf.executing_eagerly()
import tensorflow.keras.backend as K

Epochs = 500 #
lat_dim_1 = 4
lat_dim_2 = 3
LightHCG = lighthcg(224,lat_dim_1,lat_dim_2,16,32,16,16,128,32,4)
mse_loss = tf.keras.losses.MeanSquaredError()
b_loss2 = tf.keras.losses.BinaryCrossentropy()


alpha=0.6 #
i = 0
rho = 0.1 #
gamma=0.9
beta = 1.01
#lamb = 1.0 #L1-regularization


loss_of_cs = []
loss_of_cv = []
basic_opt0 = tf.keras.optimizers.Adam(learning_rate=0.005) #
basic_opt = tf.keras.optimizers.Adam(learning_rate=0.003) #
basic_opt2 = tf.keras.optimizers.Adam(learning_rate=0.003)
basic_opt3 = tf.keras.optimizers.Adam(learning_rate=0.0005) #
basic_opt4 = tf.keras.optimizers.Adam(learning_rate=0.0004) #


while i < Epochs:
    with tf.GradientTape() as dv_t0, tf.GradientTape() as dv_t, tf.GradientTape() as dv_t2, tf.GradientTape() as dv_t3, tf.GradientTape() as dv_t4:
      loss_ = LightHCG.C_ELBO_loss(X_tr)
      loss_2 = LightHCG.gae_loss(X_tr,tag_tr)
      loss_3 = LightHCG.MI_loss2(X_tr,tag_tr,1.5) #1.5

      h_a = tf.linalg.trace(tf.linalg.expm(tf.math.multiply(LightHCG.G_DEC.weights[0], LightHCG.G_DEC.weights[0])))-lat_dim_2-1 #
      if i < 50:
        cs_l = loss_ + loss_2 + alpha*h_a+rho*0.5*tf.math.abs(h_a)**2
      elif i < 200:
        cs_l = loss_ + loss_3*8 + loss_2 + alpha*h_a+rho*0.5*tf.math.abs(h_a)**2
      else:
        loss_4 = LightHCG.MI_loss3(X_tr,tag_tr)
        cs_l = loss_*2.0 + loss_3*8 + loss_2 + alpha*h_a+rho*0.5*tf.math.abs(h_a)**2+loss_4*0.05 #
      d_l = loss_2 + alpha*h_a+rho*0.5*tf.math.abs(h_a)**2

    loss_of_cs.append(cs_l)
    loss_of_cv.append(d_l)
    grad_g_0 = dv_t0.gradient(d_l, [LightHCG.G_DEC.trainable_variables[0]])
    grad_g_a = dv_t.gradient(d_l, LightHCG.G_DEC.trainable_variables[1:])
    grad_g_b = dv_t2.gradient(d_l, LightHCG.G_ENC.trainable_variables)
    grad_g_c = dv_t3.gradient(cs_l, LightHCG.Enc.trainable_variables)
    grad_g_d = dv_t4.gradient(cs_l, LightHCG.Dec.trainable_variables) #
    basic_opt0.apply_gradients(zip(grad_g_0, [LightHCG.G_DEC.trainable_variables[0]]))
    basic_opt.apply_gradients(zip(grad_g_a, LightHCG.G_DEC.trainable_variables[1:]))
    basic_opt2.apply_gradients(zip(grad_g_b, LightHCG.G_ENC.trainable_variables))
    basic_opt4.apply_gradients(zip(grad_g_c,LightHCG.Enc.trainable_variables))
    basic_opt3.apply_gradients(zip(grad_g_d, LightHCG.Dec.trainable_variables))
    h_a_new = tf.linalg.trace(tf.linalg.expm(tf.math.multiply(LightHCG.G_DEC.weights[0], LightHCG.G_DEC.weights[0])))-lat_dim_2-1
    alpha =  alpha + rho * h_a_new
    if (tf.math.abs(h_a_new) >= gamma*tf.math.abs(h_a)):
        rho = beta*rho
    else:
        rho = rho
    if (i+1) %10 == 0: print(i+1, cs_l,d_l,loss_,loss_3)
    i = i+1

#LightHCG.Enc.save_weights('lighthcg_Enc_RO_w5.weights.h5')
#LightHCG.Dec.save_weights('lighthcg_Dec_RO_w5.weights.h5')
#LightHCG.G_ENC.save_weights('lighthcg_G_ENC_RO_w5.weights.h5')
#LightHCG.G_DEC.save_weights('lighthcg_G_DEC_RO_w5.weights.h5')

#from google.colab import files
#files.download('lighthcg_Enc_RO_w5.weights.h5')

#files.download('lighthcg_Dec_RO_w5.weights.h5')

#files.download('lighthcg_G_ENC_RO_w5.weights.h5')

#files.download('lighthcg_G_DEC_RO_w5.weights.h5')

print(loss_)
print(d_l)
print(loss_3)

sns.set_style("darkgrid")
plt.plot(loss_of_cv,color="red",label="GAE Loss")
plt.legend()
plt.show()

sns.set_style("darkgrid")
plt.plot(loss_of_cs,color="black",label="Total Loss")
plt.legend()
plt.show()

#causal weighted adjacency matrix(fitted)
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.abs(np.array(LightHCG.G_DEC.weights[0])), cmap="vlag_r",center=0,vmax=0.4)
plt.title("Causal Adjacency matrix (absolute weights)", fontsize=12, pad=10)
plt.show()

#causal weighted adjacency matrix(fitted)
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.abs(np.array(LightHCG.G_DEC.weights[0])), cmap="vlag_r",center=0,vmax=0.4,annot=True)
plt.title("Causal Adjacency matrix (absolute weights)", fontsize=12, pad=10)
plt.show()

#binarized adjacency matrix
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.where(np.abs(np.array(LightHCG.G_DEC.weights[0]))> np.quantile(np.abs(np.array(LightHCG.G_DEC.weights[0])),0.75),1,0), cmap="gray_r",linewidths=1,linecolor="black")
plt.show()

tf.keras.utils.set_random_seed(456)
m__,l__ = LightHCG.enc(X_tr)
z__ = LightHCG.reparam(m__,l__)
z1,z2 = LightHCG.lat_split(z__)
z_ = tf.concat([z1,z2],axis=1)
x_hat = LightHCG.dec(z_, sigmoid=False)

from sklearn.preprocessing import StandardScaler, MinMaxScaler

st1 = StandardScaler()

z_tr_t = st1.fit_transform(z2)

#TSNE results for LightHCG fitting

from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=20, learning_rate=100, random_state=123)

X_tsne = tsne.fit_transform(z_tr_t)

tsne_df = pd.DataFrame(data=X_tsne, columns=['TSNE1', 'TSNE2'])
tsne_df['Target'] = tag_tr

sns.scatterplot(x='TSNE1',y='TSNE2',hue='Target',palette="hls",data=tsne_df,legend='full',alpha=0.9)
plt.title('t-SNE Visualization of Z2 space')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')

from sklearn.preprocessing import StandardScaler, MinMaxScaler

st1 = StandardScaler()

z_tr_t = st1.fit_transform(z1)

#TSNE results for LightHCG fitting

from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=20, learning_rate=100, random_state=123)

X_tsne = tsne.fit_transform(z_tr_t)

tsne_df = pd.DataFrame(data=X_tsne, columns=['TSNE1', 'TSNE2'])
tsne_df['Target'] = tag_tr

sns.scatterplot(x='TSNE1',y='TSNE2',hue='Target',palette="hls",data=tsne_df,legend='full',alpha=0.9)
plt.title('t-SNE Visualization of Z1 space')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')

print(min(z2[:,0]),max(z2[:,0]))
print(min(z2[:,1]),max(z2[:,1]))
print(min(z2[:,2]),max(z2[:,2]))

##############Qualitiative Validations (Visual Disentanglement check)

#z2,0
set1 = [-0.4,-0.3,-0.2,-0.1,0]

fig3 = plt.figure(figsize=(15,2))
rows = 1; columns=5
ax3 = []
diff2 = []
mx =0
mn =1

for i in range(len(set1)):
  np.random.seed(4321)
  diff1 = 0
  for m in range(50):
    ix = np.random.randint(0,X_tr.shape[0],1)[0]
    disentg = np.array(z_[ix,:])
    disentg[4] = -0.4
    variation = tf.reshape(tf.convert_to_tensor(disentg, dtype=tf.float32),[1,7])
    distg = LightHCG.dec(variation,sigmoid=False)

    disentg2 = np.array(z_[ix,:])
    disentg2[4] = set1[i]
    variation2 = tf.reshape(tf.convert_to_tensor(disentg2, dtype=tf.float32),[1,7])
    distg2 = LightHCG.dec(variation2,sigmoid=False)

    diff1 += np.abs(distg[0,:,:,:]-distg2[0,:,:,:])
  diff1 = diff1/50
  diff2.append(diff1)
  if mx < np.max(diff1):
    mx = np.max(diff1)
  if mn > np.min(diff1):
    mn = np.min(diff1)

for m in range(len(set1)):
  dff = diff2[m]
  dff = (dff-mn)/(mx-mn)
  dff = np.where(dff>np.quantile(dff,0.8),dff,0.0)
  ax3.append(fig3.add_subplot(rows,columns,m+1))
  ax3[-1].set_title("Z2,0:"+str(set1[m]))
  plt.axis("off")
  plt.imshow(dff)

plt.tight_layout(pad=0.00)
plt.subplots_adjust(top = 1, bottom = 0, right = 2, left = 1.1, hspace = 0.5, wspace = 0)
plt.show()

#z2,2
set1 = [-0.4,-0.3,-0.2,-0.1,0]

fig3 = plt.figure(figsize=(15,2))
rows = 1; columns=5
ax3 = []
diff2 = []
mx =0
mn =1

for i in range(len(set1)):
  np.random.seed(4321)
  diff1 = 0
  for m in range(50):
    ix = np.random.randint(0,X_tr.shape[0],1)[0]
    disentg = np.array(z_[ix,:])
    disentg[6] = -0.4
    variation = tf.reshape(tf.convert_to_tensor(disentg, dtype=tf.float32),[1,7])
    distg = LightHCG.dec(variation,sigmoid=False)

    disentg2 = np.array(z_[ix,:])
    disentg2[6] = set1[i]
    variation2 = tf.reshape(tf.convert_to_tensor(disentg2, dtype=tf.float32),[1,7])
    distg2 = LightHCG.dec(variation2,sigmoid=False)

    diff1 += np.abs(distg[0,:,:,:]-distg2[0,:,:,:])
  diff1 = diff1/50
  diff2.append(diff1)
  if mx < np.max(diff1):
    mx = np.max(diff1)
  if mn > np.min(diff1):
    mn = np.min(diff1)

for m in range(len(set1)):
  dff = diff2[m]
  dff = (dff-mn)/(mx-mn)
  dff = np.where(dff>np.quantile(dff,0.8),dff,0.0)
  ax3.append(fig3.add_subplot(rows,columns,m+1))
  ax3[-1].set_title("Z2,2:"+str(set1[m]))
  plt.axis("off")
  plt.imshow(dff)

plt.tight_layout(pad=0.00)
plt.subplots_adjust(top = 1, bottom = 0, right = 2, left = 1.1, hspace = 0.5, wspace = 0)
plt.show()

#z2,1
set1 = [-0.4,-0.3,-0.2,-0.1,0]

fig3 = plt.figure(figsize=(15,2))
rows = 1; columns=5
ax3 = []
diff2 = []
mx =0
mn =1

for i in range(len(set1)):
  np.random.seed(4321)
  diff1 = 0
  for m in range(50):
    ix = np.random.randint(0,X_tr.shape[0],1)[0]
    disentg = np.array(z_[ix,:])
    disentg[5] = -0.4
    variation = tf.reshape(tf.convert_to_tensor(disentg, dtype=tf.float32),[1,7])
    distg = LightHCG.dec(variation,sigmoid=False)

    disentg2 = np.array(z_[ix,:])
    disentg2[5] = set1[i]
    variation2 = tf.reshape(tf.convert_to_tensor(disentg2, dtype=tf.float32),[1,7])
    distg2 = LightHCG.dec(variation2,sigmoid=False)

    diff1 += np.abs(distg[0,:,:,:]-distg2[0,:,:,:])
  diff1 = diff1/50
  diff2.append(diff1)
  if mx < np.max(diff1):
    mx = np.max(diff1)
  if mn > np.min(diff1):
    mn = np.min(diff1)

for m in range(len(set1)):
  dff = diff2[m]
  dff = (dff-mn)/(mx-mn)
  dff = np.where(dff>np.quantile(dff,0.8),dff,0.0)
  ax3.append(fig3.add_subplot(rows,columns,m+1))
  ax3[-1].set_title("Z2,1:"+str(set1[m]))
  plt.axis("off")
  plt.imshow(dff)

plt.tight_layout(pad=0.00)
plt.subplots_adjust(top = 1, bottom = 0, right = 2, left = 1.1, hspace = 0.5, wspace = 0)
plt.show()

############################################VesselExt step

tf.keras.utils.set_random_seed(321)

class vessel_extract_vae(tf.keras.Model):
  def __init__(self,input_dim, latent_dim1,latent_dim2,h1,h2,h3,h4,d1,d1_2):
    super(vessel_extract_vae, self).__init__()
    self.input_dim = input_dim
    self.latent_dim1 = latent_dim1
    self.latent_dim2 = latent_dim2
    self.h1 = h1
    self.h2 = h2
    self.h3 = h3
    self.h4 = h4
    self.d1 = d1
    self.d1_2 = d1_2


    k = tf.keras.initializers.HeNormal(123)
    self.Enc = Sequential([
        InputLayer(shape=(input_dim,input_dim,1)),
        Conv2D(filters=h1,kernel_size=6,strides=(2,2),activation="silu"),
        Conv2D(filters=h2,kernel_size=4,strides=(2,2),activation="silu"),
        Conv2D(filters=h3,kernel_size=4,strides=(2,2),activation="silu"),
        Conv2D(filters=h4,kernel_size=4,strides=(2,2),activation="silu"),
        Flatten(),
        Dense(units = d1,activation="elu",kernel_initializer=k),
        Dense(units = d1_2,activation="elu",kernel_initializer=k),
        Dense(units=(latent_dim1+latent_dim2)*2,kernel_initializer=k,activation="linear")
        ])

    self.Dec = Sequential([
        InputLayer(shape=((latent_dim1+latent_dim2),)),
        Dense(units=d1_2, activation="elu",kernel_initializer=k),
        Dense(units = d1,activation="elu",kernel_initializer=k),
        Dense(units=12*12*h4, activation="elu",kernel_initializer=k),
        tf.keras.layers.Reshape(target_shape=(12,12,h4)),
        Conv2DTranspose(filters=h3, kernel_size=4, strides=(2,2), activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=h2, kernel_size=4, strides=(2,2), activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=h1, kernel_size=4, strides=(2,2),activation='silu',kernel_initializer=k),
        Conv2DTranspose(filters=1, kernel_size=6, strides=(2,2), kernel_initializer=k,activation='sigmoid'),
        ])


  #@tf.function

  def enc(self, x): #returns encoded noise eps
    ec = self.Enc(x,training=True)
    mean, lv = tf.split(ec,num_or_size_splits=2,axis=1)
    return mean, lv #lv: log-variance


  def reparam(self, mean, lv):
    eps = tf.random.normal(shape=mean.shape) #seed not fixed for randomness
    return eps*tf.math.exp(lv*0.5) + mean #lv: log variance

  def dec(self,z, sigmoid=False):
    result = self.Dec(z,training=True)
    if sigmoid == True:
        result = tf.math.sigmoid(result)
        return result
    return result

  def lat_split(self,x):
    lat1, lat2 = tf.split(x, [self.latent_dim1, self.latent_dim2],axis=1)
    return lat1, lat2

  b_loss2 = tf.keras.losses.BinaryCrossentropy()
  def C_ELBO_loss(model, x): #ELBO loss
    mean, lv = model.enc(x)
    z = model.reparam(mean, lv)
    z1,z2 = model.lat_split(z)
    z__ = tf.concat([z1,z2],axis=1)
    x_hat = model.dec(z__,sigmoid=False)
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

  def HSIC_loss(model,x,y,b):
    mean,lv = model.enc(x)
    z = model.reparam(mean,lv)
    z1, z2 = model.lat_split(z)
    hs_z1 = 0; hs_z2 = 0
    for i in range(z1.shape[1]):
      hs_z1 += model.HSIC(tf.expand_dims(z1[:,i], axis=1),y,1e-2)
    for j in range(z2.shape[1]):
      hs_z2 += model.HSIC(tf.expand_dims(z2[:,j], axis=1),y,1e-2)
    hs_z1 = hs_z1/z1.shape[1]
    hs_z2 = hs_z2/z2.shape[1]
    MI_total = hs_z1-hs_z2*b
    return MI_total

  def HSIC_inter(model,x):
    mean,lv = model.enc(x)
    z = model.reparam(mean,lv)
    z1,z2 = model.lat_split(z)
    hs_i = 0
    for i in range(z2.shape[1]-1):
      for j in range(i+1,z2.shape[1],1):
        hs_i += model.HSIC(tf.expand_dims(z2[:,i],axis=1),tf.expand_dims(z2[:,j],axis=1),5e-3)
    hs_i = hs_i/(z2.shape[1]*(z2.shape[1]-1)/2)
    return hs_i

#Use fitted weights (below) if training is complete
tf.keras.utils.set_random_seed(987)
Epochs = 800 #
lat_dim_1 = 12
lat_dim_2 = 4
vessel_ext = vessel_extract_vae(224,lat_dim_1,lat_dim_2,16,32,16,16,128,64)
vessel_ext.Enc.build(input_shape=(None, 224, 224, 1))
vessel_ext.Dec.build(input_shape=(None, lat_dim_1+lat_dim_2))
vessel_ext.Enc.load_weights('vessel_extract_enc_ro.weights.h5')
vessel_ext.Dec.load_weights('vessel_extract_dec_ro.weights.h5')

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

tf.executing_eagerly()
import tensorflow.keras.backend as K

Epochs = 800 #800
lat_dim_1 = 12 #12
lat_dim_2 = 4 #4
vessel_ext = vessel_extract_vae(224,lat_dim_1,lat_dim_2,16,32,16,16,128,64) #
b_loss2 = tf.keras.losses.BinaryCrossentropy()

i = 0
loss_ = []

basic_opt = tf.keras.optimizers.Adam(learning_rate=0.00035) #
basic_opt2 = tf.keras.optimizers.Adam(learning_rate=0.0004) #

while i < Epochs:
  with tf.GradientTape() as dv_1, tf.GradientTape() as dv_2:
    loss1 = vessel_ext.C_ELBO_loss(gray_vessel)
    loss2 = vessel_ext.HSIC_loss(gray_vessel,tag_tr,1.5)
    if i < 50:
      loss_t = loss1; loss2 = 0
    elif i < 200:
      loss_t = loss1 + 3.0*loss2
    else:
      loss3 = vessel_ext.HSIC_inter(gray_vessel)
      loss_t = loss1 + 3.0*loss2 + 0.5*loss3 #2.0
  loss_.append(loss_t)
  grad_v = dv_1.gradient(loss_t,vessel_ext.Enc.trainable_variables)
  grad_v2 = dv_2.gradient(loss1,vessel_ext.Dec.trainable_variables)
  basic_opt.apply_gradients(zip(grad_v,vessel_ext.Enc.trainable_variables))
  basic_opt2.apply_gradients(zip(grad_v2,vessel_ext.Dec.trainable_variables))
  if (i+1)%10 == 0: print(i+1,loss1,loss2)
  i += 1

#vessel_ext.Enc.save_weights('vessel_extract_enc_ro.weights.h5')
#vessel_ext.Dec.save_weights('vessel_extract_dec_ro.weights.h5')
#from google.colab import files
#files.download('vessel_extract_enc_ro.weights.h5')

#files.download('vessel_extract_dec_ro.weights.h5')

import seaborn as sns
sns.set_style("darkgrid")
plt.plot(loss_,color="red")
plt.show()

import seaborn as sns
sns.set_style("darkgrid")

tf.keras.utils.set_random_seed(321321)
m_,l_ = vessel_ext.enc(gray_vessel)
z__ = vessel_ext.reparam(m_,l_)
z1_, z2_ = vessel_ext.lat_split(z__)
gray_hat = vessel_ext.dec(tf.concat([z1_,z2_],axis=1),sigmoid=False)

ex_idx = 8
plt.imshow(gray_hat[ex_idx,:,:],cmap="gray");
plt.grid()

plt.imshow(gray_vessel[ex_idx,:,:],cmap="gray");
plt.grid();
print(tag_tr[ex_idx])

from sklearn.preprocessing import StandardScaler, MinMaxScaler

st1 = StandardScaler()

z_tr_t = st1.fit_transform(np.array(z2_))

#TSNE results for vessel fitting

from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=30, learning_rate=100, random_state=123)

X_tsne = tsne.fit_transform(z_tr_t)

tsne_df = pd.DataFrame(data=X_tsne, columns=['TSNE1', 'TSNE2'])
tsne_df['Target'] = tag_tr

sns.scatterplot(x='TSNE1',y='TSNE2',hue='Target',palette="hls",data=tsne_df,legend='full',alpha=0.9)
plt.title('t-SNE Visualization of vessel Z space')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')

#Mutual Information for each latent variable in Z1
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

MI_results = []
for i in range(lat_dim_1):
  MI = mutual_info_regression(np.array(z1_[:,i]).reshape(-1,1),tag_tr,n_neighbors=5,random_state=321)
  MI_results.append(MI[0].item())
print(np.argsort(MI_results)[::-1])

[MI_results[j] for j in np.argsort(MI_results)[::-1]][:12]

#Mutual Information for each latent variable in Z2
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

MI_results = []
for i in range(lat_dim_2):
  MI = mutual_info_regression(np.array(z2_[:,i]).reshape(-1,1),tag_tr,n_neighbors=5,random_state=321)
  MI_results.append(MI[0].item())
print(np.argsort(MI_results)[::-1])

[MI_results[j] for j in np.argsort(MI_results)[::-1]][:]

tf.keras.utils.set_random_seed(321321)
m_,l_ = vessel_ext.enc(gray_vessel)
z__ = vessel_ext.reparam(m_,l_)
z1_, z2_ = vessel_ext.lat_split(z__)
z__t = tf.concat([z1_,z2_],axis=1)

#print(np.min(z2_[:,0]),np.max(z2_[:,0]))
print(np.min(z2_[:,0]),np.max(z2_[:,0]))
print(np.min(z2_[:,2]),np.max(z2_[:,2]))

#Z2,2
set1 = [-0.1,-0.07,-0.04,-0.01,0.02]

fig3 = plt.figure(figsize=(12,2))
rows = 1; columns=5
ax3 = []
diff2 = []
mx =0
mn =1

for m in range(5):
  np.random.seed(321)
  diff1 = 0
  for i in range(50):
    ix = np.random.randint(0,X_tr.shape[0],1)[0]
    distangle = np.array(z__t[ix,:],dtype=np.float32)
    distangle[-2]  = -0.1
    #print(distangle)
    distg = tf.reshape(tf.convert_to_tensor(distangle, dtype=tf.float32),[1,16])
    distg = vessel_ext.dec(distg, sigmoid=False)

    distangle2 = np.array(z__t[ix,:],dtype=np.float32)
    distangle2[-2] =  set1[m]
    distg2 = tf.reshape(tf.convert_to_tensor(distangle2, dtype=tf.float32),[1,16])
    distg2 = vessel_ext.dec(distg2, sigmoid=False)

    diff1 += np.abs(distg[0,:,:,:]-distg2[0,:,:,:])
  diff1 = diff1/50
  diff2.append(diff1)
  if mx < np.max(diff1):
    mx = np.max(diff1)
    #print(mx)
  if mn > np.min(diff1):
    mn = np.min(diff1)
    #print(mn)


for m in range(5):
  dff = diff2[m]
  dff = (dff-mn)/(mx-mn)
  dff = np.where(dff>np.quantile(dff,0.7),dff,0.0)
  ax3.append(fig3.add_subplot(rows,columns,m+1))
  ax3[-1].set_title("Z2,2:"+str(set1[m])) #
  plt.axis("off")
  plt.imshow(dff,cmap="gray")

plt.tight_layout(pad=0.00)
plt.subplots_adjust(top = 1, bottom = 0, right = 2, left = 1.1, hspace = 0.5, wspace = 0)
plt.show()

########################## Causal Candidate Testing

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

Epochs = 500
lat_dim_1 = 4
lat_dim_2 = 3

LightHCG = lighthcg(224,lat_dim_1,lat_dim_2,16,32,16,16,128,32,4)

LightHCG.Enc.build(input_shape=(None, 224, 224, 3))
LightHCG.Dec.build(input_shape=(None, lat_dim_1+lat_dim_2))
LightHCG.G_ENC.build(input_shape=(None, lat_dim_2+1))
LightHCG.G_DEC.build(input_shape=(None, lat_dim_2+1))

LightHCG.Enc.load_weights('lighthcg_Enc_RO_w5.weights.h5')
LightHCG.Dec.load_weights('lighthcg_Dec_RO_w5.weights.h5')
LightHCG.G_ENC.load_weights('lighthcg_G_ENC_RO_w5.weights.h5')
LightHCG.G_DEC.load_weights('lighthcg_G_DEC_RO_w5.weights.h5')

mask_1 = np.zeros(4*16).reshape(4,-1)
mask_2 = np.zeros(16*16).reshape(16,-1)
mask_3 = np.zeros(16*4).reshape(16,-1)

mask_1[1,:] = 1
mask_2[4:8,:] = 1
mask_3[4:8,:] = 1

mask_1 = tf.convert_to_tensor(mask_1, dtype=tf.float32)
mask_2 = tf.convert_to_tensor(mask_2, dtype=tf.float32)
mask_3 = tf.convert_to_tensor(mask_3, dtype=tf.float32)

masking_1 = [mask_1,mask_2,mask_3]

mask_adj = np.zeros(4*4).reshape(4,-1)
mask_adj[1,:] = 1
mask_adj[:,1] = 1

mask_adj = tf.convert_to_tensor(mask_adj,dtype=tf.float32)
masking_2 = [mask_adj]

mask_4 = np.zeros(4*16).reshape(4,-1)
mask_5 = np.zeros(16*16).reshape(16,-1)
mask_6 = np.zeros(16*4).reshape(16,-1)

mask_4[1,:] = 1
mask_4[-1,:] = 1
mask_5[4:8,:] = 1
mask_5[12:16,:] =1
mask_6[4:8,:] = 1
mask_6[12:16,:] =1

mask_4 = tf.convert_to_tensor(mask_4, dtype=tf.float32)
mask_5 = tf.convert_to_tensor(mask_5, dtype=tf.float32)
mask_6 = tf.convert_to_tensor(mask_6, dtype=tf.float32)

masking_3 = [mask_4,mask_5,mask_6]

LightHCG.G_DEC.weights[0][:,1].assign(tf.zeros(4))
LightHCG.G_DEC.weights[0][1,:].assign(tf.zeros(4))

#Updating fitted GAE structures from LIghtHCG for vessel consideration (non-candidate paths fixed through gradient masking)

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

tf.executing_eagerly()
import tensorflow.keras.backend as K

Epochs = 300 #
mse_loss = tf.keras.losses.MeanSquaredError()


alpha=0.6 #
i = 0
rho = 0.1 #
gamma=0.9
beta = 1.01
#lamb = 1.0 #L1-regularization


loss_of_cv = []
basic_opt0 = tf.keras.optimizers.Adam(learning_rate=0.0008) #
basic_opt = tf.keras.optimizers.Adam(learning_rate=0.0005) #
basic_opt2 = tf.keras.optimizers.Adam(learning_rate=0.0005)


mean, lv = LightHCG.enc(X_tr)
z = LightHCG.reparam(mean, lv)
z1,z2 = LightHCG.lat_split(z)

m_,l_ = vessel_ext.enc(gray_vessel)
z__ = vessel_ext.reparam(m_,l_)
z1_, z2_ = vessel_ext.lat_split(z__)



while i < Epochs:
    with tf.GradientTape() as dv_t0, tf.GradientTape() as dv_t, tf.GradientTape() as dv_t2:
      new_z2 = tf.concat([np.array(z2)[:,0].reshape(-1,1),np.array(z2_)[:,2].reshape(-1,1),np.array(z2)[:,2].reshape(-1,1),tag_tr.reshape(-1,1)],axis=1)
      new_z2_hat = LightHCG.G_DEC(LightHCG.G_ENC(new_z2,training=True),training=True)
      loss_ = mse_loss(new_z2[:,-1],new_z2_hat[:,-1])+mse_loss(new_z2[:,1],new_z2_hat[:,1]) #
      h_a = tf.linalg.trace(tf.linalg.expm(tf.math.multiply(LightHCG.G_DEC.weights[0], LightHCG.G_DEC.weights[0])))-lat_dim_2-1 #
      d_l = loss_ + alpha*h_a+rho*0.5*tf.math.abs(h_a)**2

    loss_of_cv.append(d_l)
    grad_g_0 = dv_t0.gradient(d_l, [LightHCG.G_DEC.trainable_variables[0]])
    grad_g_a = dv_t.gradient(d_l, LightHCG.G_DEC.trainable_variables[1:])
    grad_g_b = dv_t2.gradient(d_l, LightHCG.G_ENC.trainable_variables)
    grad_g_0 = [grad_*mask_ if grad_ is not None else None for grad_,mask_ in zip(grad_g_0,masking_2)]
    grad_g_a = [grad_*mask_ if grad_ is not None else None for grad_,mask_ in zip(grad_g_a,masking_3)]
    grad_g_b = [grad_*mask_ if grad_ is not None else None for grad_,mask_ in zip(grad_g_b,masking_1)]
    basic_opt0.apply_gradients(zip(grad_g_0, [LightHCG.G_DEC.trainable_variables[0]]))
    basic_opt.apply_gradients(zip(grad_g_a, LightHCG.G_DEC.trainable_variables[1:]))
    basic_opt2.apply_gradients(zip(grad_g_b, LightHCG.G_ENC.trainable_variables))
    h_a_new = tf.linalg.trace(tf.linalg.expm(tf.math.multiply(LightHCG.G_DEC.weights[0], LightHCG.G_DEC.weights[0])))-lat_dim_2-1
    alpha =  alpha + rho * h_a_new
    if (tf.math.abs(h_a_new) >= gamma*tf.math.abs(h_a)):
        rho = beta*rho
    else:
        rho = rho
    if (i+1) %10 == 0: print(i+1, d_l,loss_)
    i = i+1

#candidate considered causal weighted adjacency matrix(fitted)
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.abs(np.array(LightHCG.G_DEC.weights[0])), cmap="vlag_r",center=0,vmax=0.4,annot=True)
plt.show()

#binarized adjacency matrix
import seaborn as sns
sns.set_style("darkgrid")
sns.heatmap(np.where(np.abs(np.array(LightHCG.G_DEC.weights[0]))> np.quantile(np.abs(np.array(LightHCG.G_DEC.weights[0])),0.75),1,0), cmap="gray_r",linewidths=1,linecolor="black") #0.8
plt.show()

#########################################Downstream Glaucoma Classification Model (RIM-ONE DL)

tf.keras.utils.set_random_seed(987)
os.environ['TF_DETERMINISTIC_OPS']='1'

Epochs = 500
lat_dim_1 = 4
lat_dim_2 = 3

LightHCG = lighthcg(224,lat_dim_1,lat_dim_2,16,32,16,16,128,32,4)

LightHCG.Enc.build(input_shape=(None, 224, 224, 3))
LightHCG.Dec.build(input_shape=(None, lat_dim_1+lat_dim_2))
LightHCG.G_ENC.build(input_shape=(None, lat_dim_2+1))
LightHCG.G_DEC.build(input_shape=(None, lat_dim_2+1))

LightHCG.Enc.load_weights('lighthcg_Enc_RO_w5.weights.h5')
LightHCG.Dec.load_weights('lighthcg_Dec_RO_w5.weights.h5')
LightHCG.G_ENC.load_weights('lighthcg_G_ENC_RO_w5.weights.h5')
LightHCG.G_DEC.load_weights('lighthcg_G_DEC_RO_w5.weights.h5')

###########################

#Downstream task experiments: encoding train/val/test data for analysis based on LightHCG encoder.
#train data
tf.keras.utils.set_random_seed(123)
mean1, lv1 = LightHCG.enc(X_tr)
z_tr = LightHCG.reparam(mean1, lv1)
z_tr1,z_tr2 = LightHCG.lat_split(z_tr)
z_tr = tf.concat([z_tr1,z_tr2],axis=1)

#validation data (also considered as train data)
tf.keras.utils.set_random_seed(123)
mean2, lv2 = LightHCG.enc(X_tr3)
z_tv = LightHCG.reparam(mean2, lv2)
z_tv1,z_tv2 = LightHCG.lat_split(z_tv)
z_tv = tf.concat([z_tv1,z_tv2],axis=1)

gray_vessel_1 = []
for i in range(X_tr.shape[0]):
  ex_1 = vessel_extract(X_tr,i)/255
  gray_vessel_1.append(ex_1)

tf.keras.utils.set_random_seed(123)
m_ves1,l_ves1 = vessel_ext.enc(np.array(gray_vessel_1))

gray_vessel_2 = []
for i in range(X_tr3.shape[0]):
  ex_2 = vessel_extract(X_tr3,i)/255
  gray_vessel_2.append(ex_2)

tf.keras.utils.set_random_seed(123)
m_ves2,l_ves2 = vessel_ext.enc(np.array(gray_vessel_2))

#Test data encoding
tf.keras.utils.set_random_seed(123)
mean3, lv3 = LightHCG.enc(X2)
z_te3 = LightHCG.reparam(mean3, lv3)
z_te_1,z_te_2 = LightHCG.lat_split(z_te3)
z_TE = tf.concat([z_te_1,z_te_2],axis=1)

gray_vessel_3 = []
for i in range(X2.shape[0]):
  ex_3 = vessel_extract(X2,i)/255
  gray_vessel_3.append(ex_3)

tf.keras.utils.set_random_seed(123)
m_ves3,l_ves3 = vessel_ext.enc(np.array(gray_vessel_3))

m_ves1.shape

#Only using latent space Z2 for downstream tasks.
z_tr_ = np.concatenate([np.array(mean1)[:,4:],np.array(lv1)[:,4:],np.array(m_ves1)[:,-2].reshape(-1,1),np.array(l_ves1)[:,-2].reshape(-1,1)],axis=1)
z_tv_ = np.concatenate([np.array(mean2)[:,4:],np.array(lv2)[:,4:],np.array(m_ves2)[:,-2].reshape(-1,1),np.array(l_ves2)[:,-2].reshape(-1,1)],axis=1)

#z_tr_ = np.concatenate([np.array(mean1)[:,4:],np.array(lv1)[:,4:]],axis=1)
#z_tv_ = np.concatenate([np.array(mean2)[:,4:],np.array(lv2)[:,4:]],axis=1)

z_tr__ = np.concatenate([z_tr_, z_tv_],axis=0)

tag_tr__ = np.concatenate([tag_tr, tag_tr3],axis=0)

#Test Data
z_TE_ = np.concatenate([np.array(mean3)[:,4:],np.array(lv3)[:,4:],np.array(m_ves3)[:,-2].reshape(-1,1),np.array(l_ves3)[:,-2].reshape(-1,1)],axis=1)
#z_TE_ = np.concatenate([np.array(mean3)[:,4:],np.array(lv3)[:,4:]],axis=1)

LightHCG.Enc.summary()

#DNN for predicting Glaucoma
tf.keras.utils.set_random_seed(321321)
os.environ['TF_DETERMINISTIC_OPS']='1'
k3 = tf.keras.initializers.HeNormal(123) #123

md_c = Sequential([
    InputLayer(shape=(8,)), #
    BatchNormalization(),
    Dense(units = 64, kernel_initializer=k3, activation="mish"), #
    BatchNormalization(),
    Dense(units = 64, kernel_initializer=k3, activation="elu"), #
    BatchNormalization(),
    Dense(units=1,kernel_initializer=k3, activation="sigmoid")
    ])

md_c.summary()

from tensorflow.keras.optimizers import RMSprop, Adam
md_c.compile(optimizer=Adam(learning_rate=6e-5), loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=1.5),metrics=['accuracy']) #8e-5, 6e-5

hist2 = md_c.fit(x=z_tr__, y=tag_tr__,epochs=600, batch_size=80,shuffle=True)

import seaborn as sns
sns.set_style("darkgrid")
plt.plot(hist2.history['loss'], color="red",label="loss")

f1_score(tag_tr__,np.round(md_c.predict(z_tr__))) #Train data

accuracy_score(tag_tr__, np.round(md_c.predict(z_tr__)))

#Prediction results
prd = md_c.predict(z_TE_)
prd1 = []
for i in range(len(tag2)):
  if prd[i] < 0.5:
    prd1.append(0)
  else:
    prd1.append(1)

from sklearn.metrics import ConfusionMatrixDisplay
dis = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(tag2,prd1), display_labels=[0,1])
dis.plot()
plt.grid()
plt.show()

from sklearn.metrics import classification_report

print(classification_report(tag2,prd1,digits=4))

from sklearn.metrics import precision_score, recall_score,f1_score
print(precision_score(tag2,prd1))
print(recall_score(tag2,prd1))
print(f1_score(tag2,prd1))

from sklearn.metrics import roc_auc_score,roc_curve

roc_auc_score(tag2,md_c.predict(z_TE_))

fpr, tpr, _ = roc_curve(tag2, md_c.predict(z_TE_))
auc_score = roc_auc_score(tag2, md_c.predict(z_TE_))


plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.4f})', color='darkcyan')
plt.plot([0, 1], [0, 1], '--', label='Random Chance',color="black")  #
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve from LightHCG')
plt.legend(loc='lower right')
plt.show();

####################
