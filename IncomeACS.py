import argparse
import os
from typing import Dict
import flwr as fl
from flwr.common import Config
from flwr.common.context import Context
from typing import Dict, List, Union
import numpy as np
import pandas as pd
import tensorflow as tf
import typing
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras import Sequential
from tensorflow.keras.activations import sigmoid
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score , confusion_matrix
from sklearn.model_selection import train_test_split
import random
import uuid
import portalocker
import time

# TO DO:
# Test everything In colab the data distribution
# Read more about the 2 chosen fairness metric and test it on colab
# i chould have the 2 distributions of data with 2 fairness metric each
# Client selection based on their fairness metric

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# PREPARE DATA
clients_data = pd.read_csv('datasets/ACSIncomeClients.csv')
clients_data['SEX'] = clients_data['SEX'].replace({'Male':1, 'Female':2})
clients_data = clients_data.drop(columns="state")
print('Initial client data:', clients_data.head())

def prepare_data_by_client(client):
    # Ensure the client parameter is correctly typed (integer if necessary)
    client = int(client)  # Cast to int if the 'client' column is integer
    client_data = clients_data[clients_data['client'] == client]
    
    print('Filtered client data:', client_data)
    print('Unique client numbers:', clients_data['client'].unique())

    if client_data.empty:
        raise ValueError(f"No data found for client: {client}")

    # Split into features and PINCP, adjust 'target' to your actual target column name
    X = client_data.drop(columns="PINCP")
    print(X)
    y = client_data['PINCP'].astype("int8")
    print(y)
    biased_sex= client_data['SEX']==1
    unbiased_sex = client_data['SEX']==2
    # Splitting the data
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return {
        'client': client,
        'client_data': client_data,
        'biased_sex':biased_sex,
        'x_train': x_train,
        'x_test': x_test,
        'y_train': y_train,
        'y_test': y_test,
        'unbiased_sex':unbiased_sex
    }

def build_model(input_size):
    model = Sequential()
    model.add(Dense(512, input_dim=input_size, activation='relu'))
    model.add(Dropout(0.3))  # Increased dropout for regularization
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

class FlowerClient(fl.client.NumPyClient):

    def __init__(self, client_id, client):
        self.cid = client_id
        self.client = client

        super().__init__()

        super().set_context({'cid': self.cid})
        print("client:", client)
# this is the same work
        self.client_distribution = prepare_data_by_client(client)
        self.biased_sex=self.client_distribution['biased_sex']
        self.unbiased_sex=self.client_distribution['unbiased_sex']
        self.x_train = self.client_distribution['x_train']
        self.y_train = self.client_distribution['y_train']
        self.x_test = self.client_distribution['x_test']
        self.y_test = self.client_distribution['y_test']

        self.spd = 0
        self.eod = 0
        self.pp= 0
        self.round = 0


        self.model = build_model(self.x_train.shape[1])

    def get_properties(self, config: Dict[str, Union[int, float, str, bytes, bool, List[int], List[float], List[str], List[bytes], List[bool]]]) -> Dict[str, Union[int, float, str, bytes, bool, List[int], List[float], List[str], List[bytes], List[bool]]]:
            return {
                'client_id': self.cid,
                'eod': self.eod,
                'spd': self.spd,
                'pp': self.pp,
                'round': self.round,
                'client': self.client
            }    
    def set_context(self, context: Context) -> None:
        return super().set_context({'cid': str(self.cid), 'client': self.client})

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        print("CONFIG", self.context)
        print(self.get_properties({}))
        self.model.set_weights(parameters)

        self.model.fit(self.x_train, self.y_train, epochs=10, batch_size=1024)
        #batch : in how many partions(of 1024 as size) the data is divided
        # i have 17 batches with 1024 as batch size , in one Epoch i have trained all the data (17*1024)
        return self.model.get_weights(), len(self.x_train), self.context

    def evaluate(self, parameters, config):
        self.round +=1
        self.client_distribution = prepare_data_by_client(self.client)
        self.biased_sex=self.client_distribution['biased_sex']

        print("CONTEXT EVAL",self.get_context(), self.context, )
        
        self.model.set_weights(parameters)
        y_pred = self.model.predict(self.x_test)
        y_pred = np.round(y_pred.flatten()).astype('int8')
        loss, accuracy = self.model.evaluate(self.x_test, self.y_test)

        # Calculate base metrics
        base_metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'rec': recall_score(self.y_test, y_pred, average="micro"),
            'prec': precision_score(self.y_test, y_pred, average="micro"),
            'f1': f1_score(self.y_test, y_pred, average="micro"),
        }     
        # Fairness metrics
        sensitive_features = self.x_test['SEX']
        privileged_group = sensitive_features == 1
        unprivileged_group = sensitive_features == 2
        conf_matrix = confusion_matrix(self.y_test, y_pred)

        # Calculate False Positive Rate (FPR)
        FP = conf_matrix.sum(axis=0) - np.diag(conf_matrix)
        TN = conf_matrix.sum() - (FP + conf_matrix.sum(axis=1) - np.diag(conf_matrix))
        FPR_privileged = FP[1] / (FP[1] + TN[1])
        FPR_unprivileged = FP[0] / (FP[0] + TN[0])
        predictive_parity = FPR_privileged - FPR_unprivileged

        # Calculate Statistical Parity Difference (SPD)
        privileged_ratio = np.sum((self.y_test == 1) & privileged_group) / np.sum(privileged_group)
        unprivileged_ratio = np.sum((self.y_test ==  1) & unprivileged_group) / np.sum(unprivileged_group)
        statistical_parity_difference = privileged_ratio - unprivileged_ratio

        # Calculate Equal Opportunity Difference (EOD)
        privileged_recall = np.sum((self.y_test == 1) & (y_pred == 1) & privileged_group) / max(np.sum(privileged_group), 1)
        unprivileged_recall = np.sum((self.y_test == 1) & (y_pred == 1) & unprivileged_group) / max(np.sum(unprivileged_group), 1)
        equal_opportunity_difference = privileged_recall - unprivileged_recall

        fairness_metrics = {
            'statistical_parity_difference': statistical_parity_difference,
            'equal_opportunity_difference': equal_opportunity_difference,
            'predictive_parity': predictive_parity
        }

        # Print results
        print("\nResults:")
        print("\nBase Metrics:")
        print("Accuracy:", base_metrics['accuracy'])
        print("Recall:", base_metrics['rec'])
        print("Precision:", base_metrics['prec'])
        print("F1 Score:", base_metrics['f1'])
        print("\nFairness Metrics:")
        for metric, value in fairness_metrics.items():
            print(f"{metric}: {value}")
    
 
        metrics ={**base_metrics, **fairness_metrics}
        row = {'client_id': self.cid, 'client': self.client, 'acc': metrics['accuracy'],'round':self.round ,'selected':True,'spd': metrics['statistical_parity_difference'],'EOD':metrics['equal_opportunity_difference'],'pp':metrics['predictive_parity']}
        self.spd = metrics['statistical_parity_difference']
        self.eod=metrics['equal_opportunity_difference']
        self.pp=metrics['predictive_parity']
        update = True
        while update:
            try:

                update_csv([row], "datasets/clients.csv")
                update = False

            except Exception as e:
                
                print(str(e))
                time.sleep(3)

        return loss, len(self.x_test), metrics

def update_csv(data, csv_file):
    with open(csv_file, 'a') as file:
        portalocker.lock(file, portalocker.LOCK_EX)
       # fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)  # Try to acquire the lock

        df = pd.DataFrame(data)
        df.to_csv(file, index=False, header=False, mode='a')  # Append mode
        portalocker.unlock(file)


def main():
    parser = argparse.ArgumentParser(description='Process some integers.')
    
    # Correctly add the 'client' argument
    parser.add_argument('-c', '--client', required=True, type=int, help='Client number to filter', dest='client')
    
    # Parse the arguments
    args = parser.parse_args()
    
    # Access the 'client' argument correctly
    client = args.client
    print(f'Starting processing for client {client}')

    client_id = str(uuid.uuid1())
    fl.client.start_client(
        server_address="127.0.0.1:8081",
        client=FlowerClient(client_id, client).to_client()
    )
if __name__ == "__main__":
    main()