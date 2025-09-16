import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_log_error
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
from sklearn.impute import SimpleImputer
import numpy as np
from scipy.stats import randint, uniform

class FinalMission:
    def __init__(self, train_data_path = "final_mission_train.csv", test_data_path="final_mission_test.csv"):
        self.train = pd.read_csv(train_data_path)
        self.test = pd.read_csv(test_data_path)

    def _print_feature_distributions_batch(self, features):
        n_features = len(features)
        fig, axes = plt.subplots(2, n_features, figsize=(15, 8))
        
        # Handle case where there's only one feature
        if n_features == 1:
            axes = axes.reshape(-1, 1)
        
        for i, col in enumerate(features):
            # Train data on first row
            axes[0, i].hist(self.train[col], alpha=0.7, label='train', bins=20, color='blue')
            axes[0, i].set_title(f'{col}')
            #axes[0, i].set_xscale("log")
            axes[0, i].legend()
            
            # Test data on second row
            axes[1, i].hist(self.test[col], alpha=0.7, label='test', bins=20, color='orange')
            axes[1, i].set_title(f'{col}')
            #axes[1, i].set_xscale("log")
            axes[1, i].legend()
        
        plt.tight_layout()
        plt.show()
    
    def print_feature_distributions(self):
        features = self.train.columns
        features_batch1 = features[:int(len(features)/2)]
        features_batch2 = features[int(len(features)/2):len(features)]
        
        self._print_feature_distributions_batch(features_batch1)
        self._print_feature_distributions_batch(features_batch2)

    
    def rmsle(self, y_true, y_pred):
        """ Root Mean Squared Logarithmic Error """
        return np.sqrt(mean_squared_log_error(y_true, y_pred))
    
    def check_rmsle(self, y_true, y_preds):
        print('RMSLE: ', self.rmsle(y_true, y_preds))
        print('Required RMSLE: ', 0.294)

    def run(self):
        self.swap_columns()
        model_weights = [0.7, 0.3]
        model_ensemble = [RandomForestRegressor(random_state=423), 
                          xgb.XGBRegressor(objective='reg:squarederror', random_state=1232)]
        
        y_train = self.train.pop("nexus_rating")
        y_true = self.test.pop("nexus_rating")

        y_preds = np.zeros(shape=[len(y_true)])

        for i, model in enumerate(model_ensemble):
            model.fit(self.train, y_train)
            #self.print_feature_importance(model, self.train.columns)
            y_preds += model_weights[i]*model.predict(self.test)

        self.check_rmsle(y_true, y_preds)

    def swap_columns(self):
        self.swap("internal_collectors", "isolated_conversion_units")
        self.swap("internal_collectors", "external_collectors")
        self.swap("efficiency_grade", "grid_connections")
        self.swap("shielded_harvesters", "grid_connections")
        self.swap("nexus_rating", "grid_connections")
        self.swap("energy_flow_design", "power_chambers")
        self.swap("energy_flow_design", "upper_collector_height")
        self.swap("vertical_alignment", "upper_collector_height")
        self.swap("nexus_rating", "upper_collector_height")
        self.swap("nexus_rating", "harvesting_space")
        self.swap("nexus_rating", "energy_footprint")
        self.swap("core_reactor_size", "energy_footprint")








        





    def swap(self, col1, col2):
        col2_copy = self.train[col2].copy()
        self.train[col2] = self.train[col1]
        self.train[col1] = col2_copy
        
        

        
        