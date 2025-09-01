#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas_datareader as data


# In[2]:


start = '2010-01-01'
end = '2019-12-31'
df = data.DataReader('AAPL', 'yahoo', start, end)
df.head()


# In[3]:


df.tail()


# In[4]:


df = df.reset_index(col_fill = 'index')
df.head()


# In[5]:


df = df.drop(['Date','Adj Close'],axis = 1)
df.head()


# In[6]:


plt.plot(df.Close)


# In[7]:


ma100 = df.Close.rolling(100).mean()
ma100


# In[8]:


plt.figure(figsize = (12,6))
plt.plot(df.Close)
plt.plot(ma100, 'r')

plt.xlabel('Index Value' , fontsize = 20)
plt.ylabel('Price (in Rs.)' , fontsize = 20)
plt.title(" Apple Closing Price" , fontsize = 30)


# In[9]:


ma200 = df.Close.rolling(200).mean()
ma200


# In[10]:


plt.figure(figsize = (12,6))
plt.plot(df.Close)
plt.plot(ma100, 'r',label = "Moving Average 100")
plt.plot(ma200, 'g',label = "Moving Average 200")
plt.title('Moving Averages for Closing Price', fontsize=14)
plt.xlabel("Index Between 2009-2019",fontsize = 18)
plt.ylabel("Closing Price" , fontsize = 18)
plt.legend(loc='upper center', shadow=True, fontsize='x-large')


# In[11]:


X = df.index
fig, ax = plt.subplots( 1, figsize=(9, 7), sharex=True, sharey=True)
z = np.polyfit(X, df.Close, 1)

p = np.poly1d(z)

ax.plot(X,p(X),"r--",label = "Trend Line")

ax.plot(X, df.Close )

ax.set_title('Trend Line for Closing Price', fontsize=14)
plt.xlabel("Index Between 2009-2019",fontsize = 18)
plt.ylabel("Closing Price" , fontsize = 18)
plt.legend(loc='upper center', shadow=True, fontsize='x-large')


# In[12]:


df.shape


# In[13]:


#Splitting Data into Training and Testing

data_training = pd.DataFrame(df['Close'][0:int(len(df) * 0.70)])
data_testing = pd.DataFrame(df['Close'][int(len(df) * 0.70):int(len(df))])
print(data_training.shape)
print(data_testing.shape)


# In[14]:


data_training.head()


# In[15]:


data_testing.head()


# In[16]:


from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range = (0,1))


# In[17]:


data_training_array = scaler.fit_transform(data_training)
data_training_array


# In[18]:


x_train = []
y_train = []

for i in range(100, data_training_array.shape[0]):
    x_train.append(data_training_array[i-100:i])
    y_train.append(data_training_array[i,0])

x_train,y_train= np.array(x_train),np.array(y_train)


# In[19]:


x_train.shape


# In[20]:


#Creating the ML Model


# In[21]:


from keras.layers import Dense,Dropout,LSTM
from keras.models import Sequential


# In[22]:


model = Sequential()

model.add(LSTM( units = 50, activation = 'relu', return_sequences = True, input_shape = (x_train.shape[1],1)))
model.add(Dropout(0.2))

model.add(LSTM( units = 60, activation = 'relu', return_sequences = True))
model.add(Dropout(0.3))

model.add(LSTM( units = 80, activation = 'relu', return_sequences = True))
model.add(Dropout(0.4))

model.add(LSTM( units = 120, activation = 'relu'))
model.add(Dropout(0.5))

model.add(Dense(units=1))


# In[23]:


model.summary()


# In[24]:


model.compile(optimizer='adam',loss = 'mean_squared_error')
model.fit(x_train,y_train,epochs = 50)


# In[25]:


model.save('keras_model.h5')


# In[26]:


data_training.tail(100)


# In[27]:


past_100_days = data_training.tail(100)


# In[28]:


final_df = past_100_days.append(data_testing , ignore_index= True)


# In[29]:


final_df.head()


# In[30]:


input_data = scaler.fit_transform(final_df) #Scaling the data down
input_data


# In[31]:


input_data.shape


# In[32]:


x_test = []
y_test = []

for i in range (100, input_data.shape[0]):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i,0]) #zeroth column (Closing price column)


# In[33]:


x_test,y_test= np.array(x_test),np.array(y_test)
print(x_test.shape)
print(y_test.shape)


# In[34]:


#Making Predictions
y_predicted = model.predict(x_test)


# In[35]:


y_predicted.shape


# In[36]:


y_predicted


# In[37]:


scaler.scale_


# In[38]:


# y_predicted = scaler.inverse_transform(y_predicted)
# y_predicted
# y_test = scaler.inverse_transform(y_test)


# In[39]:


scalefactor = 1/0.02099517
y_predicted = y_predicted * scalefactor
y_test = y_test * scalefactor


# In[40]:


plt.figure(figsize = (12,6))
plt.plot(y_predicted, 'r' , label = "Predicted Price")
plt.plot(y_test,'b',label = "Original Price")

plt.xlabel("Time")
plt.ylabel("Price")
plt.legend() 
plt.show()


# In[41]:


plt.figure(figsize = (12,6))
plt.plot(y_test,'b',label = "Original Price")


# In[ ]:




