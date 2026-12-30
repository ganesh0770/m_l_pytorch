#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
import matplotlib.pyplot as plt
import torchvision
import pandas as pd
import numpy as np
from torchvision import datasets
from torchvision import transforms
from torchvision.transforms import ToTensor
plt.style.use("dark_background")



train_data=datasets.FashionMNIST(root="data",train=True,download=True,transform=torchvision.transforms.ToTensor(),target_transform=None)
test_data=datasets.FashionMNIST(root="data",train=False,download=True,transform=ToTensor(),target_transform=None)




# In[2]:


print(len(train_data),len(test_data))
image,label=train_data[0]
image,label

# In[3]:


print(train_data.classes)
print(train_data.class_to_idx)
print(image.shape,label)  
plt.imshow(image.squeeze())


# In[4]:


torch.manual_seed(42)
fig=plt.figure(figsize=(10,7))
rows,col=4,4
for i in range(1,rows*col+1):
    random_ind=torch.randint(0,len(train_data),size=[1]).item()
    image,label=train_data[random_ind]
    fig.add_subplot(rows,col,i)
    plt.imshow(image.squeeze())
    plt.axis(False)
    plt.title(train_data.classes[label])

# train_data[0]
# print(image.shape)


# In[5]:


torch.manual_seed(42)
class_name=train_data.classes
print("class_name",class_name)
class_to_idx=train_data.class_to_idx
print("\nclass_to_idx",class_to_idx)
fig=plt.figure(figsize=(9,9))
rows,col=4,4
for i in range(1,rows*col+1):
    # print(i)
    random_index=torch.randint(0,len(train_data),size=[1]).item()
    img,lab=train_data[random_index]
    plt.subplot(rows,col,i)
    plt.imshow(img.squeeze(),cmap="grey")
    plt.axis(False)
    
    plt.title(class_name[lab])

# In[6]:


from torch.utils.data import DataLoader
train_dataloader=DataLoader(dataset=train_data,batch_size=32,shuffle=True)
test_dataloader=DataLoader(dataset=test_data,batch_size=32,shuffle=False)
train_dataloader,test_dataloader
print(f"dataloader{train_dataloader,test_dataloader}")
print(f"len of train_dataloader{len(train_dataloader)} batch 32")
print(f"len of test_dataloader{len(test_dataloader)} batch 32")
# torch.manual_seed(42)

train_features_batch,train_labels_batch=next(iter(train_dataloader))

print(train_features_batch.shape,train_labels_batch.shape)

random_idx= torch.randint(0,len(train_features_batch),size=[1]).item()

img,lab=train_features_batch[random_idx],train_labels_batch[random_idx]
plt.imshow(img.squeeze(),cmap="grey")
plt.title(class_name[lab])
plt.axis(False)
print(f"image size :{img.shape}")
print(f"label size :{lab.shape}")

# In[7]:


flat=nn.Flatten()
x=train_features_batch[0]
flatten_output=flat(x)
# print(flatten_output.squeeze())
len(flatten_output.squeeze())
print("shape",x.shape)
print("shape",flatten_output.shape)
# print(train_features_batch)

# In[8]:


from torch import  nn
from torchmetrics import Accuracy
from helper_function import accuracy_fn
class cv(nn.Module):
    def __init__(self,input_layer:int,hidden_layer:int,output_layer:int):
        super().__init__()
        self.layer_0=nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_features=input_layer,out_features=hidden_layer),
        nn.Linear(in_features=hidden_layer,out_features=output_layer)
        )

    def forward(self,x):
        return self.layer_0(x)


torch.manual_seed(42)
model=cv(28*28,10,len(class_name))
model


# In[9]:




# dummy=torch.rand([1,1,28,28])
# model(dummy)
model.state_dict()
model
list(model.parameters())

loss_fn=nn.CrossEntropyLoss()
optim=torch.optim.SGD(model.parameters(),lr=0.1)
  


# In[10]:


from timeit import default_timer as timer
def print_train_time(start:float,end:float):
    total_time=end-start
    print(f"total time{total_time:.3f}u")
    return "return ",total_time

start_time=timer()
#some code....



end_time=timer()
print_train_time(start=start_time,end=end_time)


# In[11]:


from tqdm.auto import  tqdm
torch.manual_seed(42)
train_time_start_on_cpu=timer()

epoch=10
for ep in tqdm(range(epoch)):
    print(f"epoch:{ep}\n-----")
    train_loss=0
    # adding the loop through the training batches
    for batch,(X,y) in enumerate(train_dataloader):
        model.train()
        y_pred=model(X)
        loss=loss_fn(y_pred,y)
        
        train_loss+=loss

        optim.zero_grad()
        loss.backward()
        optim.step()

        if batch%400==0:
            print(f"batch{batch*len(X)}/{len(train_dataloader.dataset)}samples")

    train_loss/=len(train_dataloader)
    ## testing the data
    test_loss,test_acc=0,0
    
    model.eval()
    with torch.inference_mode():
        for x_test,y_test in test_dataloader:
            test_pred=model(x_test)
            print(x_test.dtype,y_test.dtype)
            test_loss+=loss_fn(test_pred,y_test)
            test_acc+=accuracy_fn(y_true=y_test,y_pred=test_pred.argmax(dim=1))

        test_loss/=len(test_data)
        test_acc/=len(test_data)
    print(f"\ntrain loss:{train_loss:.4f}|test loss:{test_loss:.4f},test acc {test_acc:.4f}")

train_time_end_on_cpu=timer()
total=print_train_time(start=train_time_start_on_cpu,end=train_time_end_on_cpu)
       
    

# In[12]:


torch.manual_seed(42)
def eval_model(model:torch.nn.Module,
               data_loader:torch.utils.data.dataloader,
               loss_fn:torch.nn.Module,
               accuracy_fn):
    loss,acc=0,0
    model.eval()
    with torch.inference_mode():
        for X,y in data_loader:
            y_preds=model(X)
            # print(y.shape,y_preds.shape)
            loss+=loss_fn(y_preds,y)
            acc+=accuracy_fn(y_true=y,y_pred=y_preds.argmax(dim=1))

        loss/=len(data_loader)
        acc/=len(data_loader )
        
    return {"model_name":model.__class__.__name__,
           "model_loss":loss.item(),
           "model_acc":acc}

model_0_result=eval_model(model=model,
                          data_loader=test_dataloader,
                          loss_fn=loss_fn,
                          accuracy_fn=accuracy_fn)
model_0_result

# In[ ]:


##model with linear layers
torch.manual_seed(42)
class classification_model_0(nn.Module):
    def __init__(self,input_layer:int,hidden_layers:int,output_layer:int):
        super().__init__()
        self.layer_0=nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_layer,out_features=hidden_layers),
            nn.ReLU(),
            nn.Linear(in_features=hidden_layers,out_features=output_layer),
            nn.ReLU()
        )
    def forward(self,x:torch.Tensor):
        return self.layer_0(x)
model_0=classification_model_0(28*28,10,len(class_name))
loss_fn=nn.CrossEntropyLoss()
optim=torch.optim.SGD(model_0.parameters(),lr=0.1)


# training and testing loop using function
def train_loop(model_01:torch.nn.Module,dataloader,loss_fn:torch.nn.Module,optim:torch.optim,accuracy_fn):
    model_01.train()
    train_loss,train_acc=0,0
    for batch,(X,y) in enumerate(dataloader):
        y_pred=model_01(X)
        loss=loss_fn(y_pred,y)
        
        
        train_loss+=loss
        train_acc+=accuracy_fn(y_true=y,y_pred=y_pred.argmax(dim=1))
        optim.zero_grad()
        loss.backward()
        optim.step()

    train_loss/=len(dataloader)
    train_acc/=len(dataloader )
    print(f"tainloss{train_loss:.5f}test-acc{test_acc:.2f} ")

def test_loop(model_02:torch.nn.Module,dataloader,loss_fn:torch.nn.Module,accuracy_fn):
    test_loss,test_acc=0,0
    model_02.eval()
    with torch.inference_mode():
        for X,y in dataloader:
            test_pred=model_02(X)
            test_loss+=loss_fn(test_pred,y)
            test_acc+=accuracy_fn(y_true=y,y_pred=test_pred.argmax(dim=1))

        #adjust matrix
        test_loss/=len(dataloader)
        test_acc/=len(dataloader)
        print(f"test_loss{test_loss:.5f} test_acc{test_acc:.2f}")

torch.manual_seed(42)
from timeit import  default_timer as timer
train_time_start_lopp=timer()
epoch=10
for ep in range(epoch):
    print(f"epoch:{ep}\n------")
    train_loop(model_01=model_0,dataloader=train_dataloader,loss_fn=loss_fn,optim=optim,accuracy_fn=accuracy_fn)
    test_loop(model_02=model_0,dataloader=test_dataloader,loss_fn=loss_fn,accuracy_fn=accuracy_fn)


train_time_end_lopp=timer()

total=print_train_time(train_time_start_lopp,train_time_end_lopp)

# In[ ]:


!jupyter nbconvert --to script cv.ipynb

# In[ ]:




# In[ ]:



