import argparse
import os
from typing import Dict
import flwr as fl
from flwr.common import Config
from flwr.common.context import Context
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
# chneya lmochkol
# TO DO:
# Test everything In colab the data distribution
# Read more about the 2 chosen fairness metric and test it on colab
# i chould have the 2 distributions of data with 2 fairness metric each
# Client selection based on their fairness metric

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

Adult_data = pd.read_csv('datasets/adults_data_income.csv')


# clients_data = pd.read_csv('datasets/clients.csv', )
# total_races = 9
# biased_percentage = 0.6
def prepare_data_by_Education_name(Education_name):
    client_data = Adult_data[Adult_data['education'] == Education_name]
    client_data = client_data.drop('education', axis=1)
    biased_gender = (client_data['sex'] == 'Male').astype(int)
    unbiased_gender = (client_data['sex'] == 'Female').astype(int)

    if client_data.empty:
        raise ValueError(f"No data found for Education_name: {Education_name}")
    X = Adult_data.drop(columns=["income_int", "income"])
    y = Adult_data["income_int"]
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return {
        'Education_name': Education_name,
        'client_data': client_data,
        'biased_gender': biased_gender,
        'x_train': x_train,
        'x_test': x_test,
        'y_train': y_train,
        'y_test': y_test,
        'unbiased_gender': unbiased_gender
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

    def __init__(self, client_id, Education_name):
        self.cid = client_id
        self.Education_name= Education_name

        super().__init__()

        super().set_context({'cid': self.cid})
        print("Education:", prepare_data_by_Education_name(Education_name))
# this is the same work
        self.education_distribution = prepare_data_by_Education_name(Education_name)
        self.biased_gender=self.education_distribution['biased_gender']
        self.unbiased_gender=self.education_distribution['unbiased_gender']
        self.x_train = self.education_distribution['x_train']
        self.y_train = self.education_distribution['y_train']
        self.x_test = self.education_distribution['x_test']
        self.y_test = self.education_distribution['y_test']
        self.spd = 0
        self.eod = 0
        self.pp= 0
        self.round = 0
        self.model = build_model(self.x_train.shape[1])

    def get_properties(self, config: Dict[str, typing.Union[int, float, str, bytes, bool,
                                                            typing.List[int], typing.List[float],
                                                            typing.List[str], typing.List[bytes],
                                                            typing.List[bool]]]) -> Dict[str, typing.Union[int, float, str, bytes, bool,
                                                                                                     typing.List[int], typing.List[float],
                                                                                                     typing.List[str], typing.List[bytes],
                                                                                                     typing.List[bool]]]:
        return {'client_id': self.cid, 'eod': self.eod, 'spd': self.spd, 'pp': self.pp, 'round': self.round, 'Education_name': self.Education_name}
    
    def set_context(self, context: Context) -> None:
        return super().set_context({'cid': str(self.cid), 'Education': self.Education_name})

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
        self.education_distribution = prepare_data_by_Education_name(self.Education_name)
        self.biased_race=self.education_distribution['biased_gender']

        print("CONTEXT EVAL",self.get_context(), self.context, )
        
        self.model.set_weights(parameters)

        Education_name = self.Education_name.upper()  # Ensuring state name matches the expected format, adjust as necessary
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
        sensitive_features = self.x_test['RAC1P']
        privileged_group = self.x_test['RAC1P'] == 1.0
        unprivileged_group = self.x_test['RAC1P'] == 2.0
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
        row = {'client_id': self.cid, 'state': self.Education_name, 'acc': metrics['accuracy'],'round':self.round ,'selected':True,'spd': metrics['statistical_parity_difference'],'EOD':metrics['equal_opportunity_difference'],'pp':metrics['predictive_parity']}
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

    # client_id_1 = 1  # Race-biased client 1
    # client_id_2 = 2  # Race-biased client 2
    # It's best to just init a random client with random biased distribution

    parser = argparse.ArgumentParser(description='A simple Python script with command-line arguments.')
    parser.add_argument('--state', '-s', default="-1", help='State filter')

    args = parser.parse_args()
    Education_name = args.state
    client_id = str(uuid.uuid1())
    fl.client.start_client(
        server_address="127.0.0.1:8081",
        client=FlowerClient(client_id, Education_name).to_client()
    )
if __name__ == "__main__":
    main()
state_list = ['AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA', 'HI',
              'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD', 'MA', 'MI',
              'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ', 'NM', 'NY', 'NC',
              'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC', 'SD', 'TN', 'TX', 'UT',
              'VT', 'VA', 'WA', 'WV', 'WI', 'WY', 'PR']