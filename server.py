import threading
import random
import flwr as fl
import numpy as np
from flwr.server.client_manager import ClientManager

from abc import ABC, abstractmethod
from logging import INFO
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
from flwr.common.logger import log

from flwr.server.client_proxy import ClientProxy
from flwr.server.criterion import Criterion
from flwr.server import strategy

class Criterion(ABC):

    """Abstract class which allows subclasses to implement criterion sampling."""

    @abstractmethod
    def select(self, client: ClientProxy) -> bool:

        """Decide whether a client should be eligible for sampling or not."""

class GetParametersIns:
    def __init__(self, **kwargs):

        self.config = {}


class AdjustedCriterion(Criterion):

   import pandas as pd
from flwr.server.client_proxy import ClientProxy
from typing import Dict, List

class AdjustedCriterion:
      
    # No exploration strategy 
    # def select(self, clients: ClientProxy) -> bool:
    #     """Decide whether a client should be eligible for sampling or not.
    #     At init, considering that the client has never been trained we will wait until the second round"""
    #     clients_data = pd.read_csv('datasets/clients.csv')

    #     if len(clients_data) < 2:
    #         print("Round 1")
    #         # Round 1
    #         return list(clients.keys())

    #     else:
    #         timeout: int = 5
    #         clients_metrics = [{'cid': key, **(client.get_properties(GetParametersIns(), group_id=0, timeout=timeout).properties)} for key, client in clients.items()]
    #         print('clients_metrics', clients_metrics)
    #         clients_metrics = pd.DataFrame(clients_metrics)
    #         print('clients_metrics', clients_metrics)

    #         # Filter for the last round
    #         last_round = clients_metrics[clients_metrics['round'] == clients_metrics['round'].max()]
    #         print('last_round_cids', last_round)

    #         # Sort clients based on the absolute value of their spd
    #         last_round['abs_spd'] = last_round['spd'].abs()
    #         last_round.sort_values(by='abs_spd', inplace=True , ascending=True)

    #         # Select top 10 clients with spd values closest to 0
    #         Top_10 = last_round.iloc[:10]
    #         print('TOP 10', Top_10)
    #         return list(Top_10['cid'].values)
              # E greedy strategy 
      def select(self, clients: ClientProxy) -> bool:
        
        """Decide whether a client should be eligible for sampling or not.
        At init, considering that the client has never been trained we will wait until the second round"""
        clients_data = pd.read_csv('datasets/clients.csv', )

        if len(clients_data) < 2:
            print("Round 1")
            # Round 1
            return list(clients.keys())
        
        else:
            timeout: int = 5
            clients_metrics = [{'cid':key,**(client.get_properties(GetParametersIns(),group_id=0,timeout=timeout).properties)} for key, client in clients.items()]
            print('clients_metrics',clients_metrics)
            clients_metrics=pd.DataFrame(clients_metrics)
            print('clients_metrics', clients_metrics)
            # Filter for the last round
            last_round = clients_metrics[clients_metrics['round'] == clients_metrics['round'].max()]
            print('last_round_cids', last_round)

            # Sort clients based on the absolute value of their spd
            last_round['abs_spd'] = last_round['spd'].abs()
            last_round.sort_values(by='abs_spd', inplace=True, ascending=True)

            # Select top 7 clients with spd values closest to 0
            top_7 = last_round.iloc[:7]
            print('Top 7', top_7)

            # update the last round so it become last round of that specific clients to aoid conflicts , not from the first round 
            first_round = clients_metrics[clients_metrics['round'] == clients_metrics['round'].min()]
            random_3 = first_round.sample(n=3, replace=False) if len(first_round) >= 3 else first_round
            print('Random 3', random_3)

            # Combine the top 7 and random 3 client ids
            selected_clients = list(top_7['cid'].values) + list(random_3['cid'].values)
            print('Selected Clients', selected_clients)
            
            return selected_clients
        

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures,
    ):

        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_parameters is not None:
            # Convert Parameters to List[np.ndarray]
            aggregated_ndarrays: List[np.ndarray] = fl.common.parameters_to_ndarrays(aggregated_parameters)

            # Save aggregated_ndarrays
            print(f"Saving round {server_round} aggregated_ndarrays...")
            np.savez(f"round-{server_round}-weights.npz", *aggregated_ndarrays)
        return aggregated_parameters, aggregated_metrics

# Create strategy and run server
strategy = SaveModelStrategy(
    # (same arguments as FedAvg here)
)
def average_metrics(metrics):

    # Check why the requested clients number adapt with the sample at the last iteration?
    # Here num_examples are not taken into account by using _
    accuracies_tf = np.mean([metric["accuracy"] for _, metric in metrics])
    recalls = np.mean([metric["rec"] for _, metric in metrics])
    precisions = np.mean([metric["prec"] for _, metric in metrics])
    f1s = np.mean([metric["f1"] for _, metric in metrics])
    spd = np.mean([metric["statistical_parity_difference"] for _, metric in metrics])
    eod = np.mean([metric["equal_opportunity_difference"] for _, metric in metrics])
    pp= np.mean([metric["predictive_parity"] for _, metric in metrics])
    
    return {
        "accuracy": accuracies_tf,
        "rec": recalls,
        "prec": precisions,
        "f1": f1s,
        "spd": spd,
        "eod":eod,
        "pp":pp
    }

# def filtered_average_metrics(metrics, n = 2):

#     # Sort metrics based on some criterion, e.g., accuracy
#     sorted_metrics = sorted(metrics, key=lambda x: x[1]["accuracy"], reverse=True)

#     # Consider only the top 3 metrics
#     top3_metrics = sorted_metrics[:2]

#     # Calculate mean averages for the top 3 metrics
#     accuracies_tf = np.mean([metric["accuracy"] for _, metric in top3_metrics])
#     recalls = np.mean([metric["rec"] for _, metric in top3_metrics])
#     precisions = np.mean([metric["prec"] for _, metric in top3_metrics])
#     spd = np.mean([metric["statistical_parity_difference"] for _, metric in top3_metrics])
#     eod = np.mean([metric["equal_opportunity_difference"] for _, metric in top3_metrics])
#     pp= np.mean([metric["predictive_parity"] for _, metric in top3_metrics])

#     f1s = np.mean([metric["f1"] for _, metric in top3_metrics])
#     # di = np.mean([metric["custom_disparate_impact"] for _, metric in top3_metrics])
#     # equality_of_opportunity_difference= np.mean([metric["equality_of_opportunity_difference"] for _, metric in top3_metrics])
#     # predictive_equality_difference = np.mean([metric["predictive_equality_difference"] for _, metric in top3_metrics])
#     # predictive_parity_difference = np.mean([metric["predictive_parity_difference"] for _, metric in top3_metrics])

  
#     return {
#         "accuracy": accuracies_tf,
#         "rec": recalls,
#         "prec": precisions,
#         "f1": f1s,
#         "spd": spd,
#         "eod":eod
#         # 'custom_disparate_impact': di,
#         #  'equality_of_opportunity_difference' :  equality_of_opportunity_difference ,
#         #  'predictive_equality_difference ': predictive_equality_difference ,
#         #  'predictive_parity_difference ': predictive_parity_difference
         
#     }

# Define strategy and the custom aggregation function for the evaluation metrics
strategy = SaveModelStrategy(evaluate_metrics_aggregation_fn=average_metrics,min_available_clients= 50)

# Checkout the server configurationß
class AdjustedClientManager(ClientManager):
    """Provides a pool of available clients."""

    def __init__(self) -> None:
        self.clients: Dict[str, ClientProxy] = {}
        self._cv = threading.Condition()

    def __len__(self) -> int:
        """Return the number of available clients."""
        return len(self.clients)

    def num_available(self) -> int:
        """Return the number of available clients."""
        return len(self)
    
    def wait_for(self, num_clients: int, timeout: int = 86400) -> bool:
        """Wait until at least num_clients are available."""
        with self._cv:
            return self._cv.wait_for(lambda: len(self.clients) >= num_clients, timeout=timeout)

    def register(self, client: ClientProxy) -> bool:
        """Register Flower ClientProxy instance."""
        if client.cid in self.clients:
            return False

        self.clients[client.cid] = client
        with self._cv:
            self._cv.notify_all()

        return True

    def unregister(self, client: ClientProxy) -> None:
        """Unregister Flower ClientProxy instance."""
        if client.cid in self.clients:
            del self.clients[client.cid]

            with self._cv:
                self._cv.notify_all()

    def all(self) -> Dict[str, ClientProxy]:
        """Return all available clients."""
        return self.clients

    def sample(
        self,
        num_clients: int,
        min_num_clients: Optional[int] = None,
        # if you want to add the client selection, you just initiate it here, ok?
        # good lcuk , behi 
        criterion: Optional[Criterion] = AdjustedCriterion(),
        # AdjustedCriterion(),
    ) -> List[ClientProxy]:
        """Sample a number of Flower ClientProxy instances."""

        if min_num_clients is None:
            min_num_clients = num_clients

        self.wait_for(min_num_clients)

        available_cids = list(self.clients)
        if criterion is not None:
            
            available_cids = criterion.select(self.clients)
            print('available_cids',available_cids)
            print(len(available_cids))
            
        sampled_cids = random.sample(available_cids, min(num_clients, len(available_cids)))
        return [self.clients[cid] for cid in sampled_cids]

# Start Flower server
fl.server.start_server(
    server_address="0.0.0.0:8081",
    client_manager=AdjustedClientManager(),

    config=fl.server.ServerConfig(num_rounds=50),
    strategy=strategy,
)
