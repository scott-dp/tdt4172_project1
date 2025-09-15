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
        self.train_data_path = train_data_path
        self.test_data_path =  test_data_path
        self.train = pd.read_csv(self.train_data_path)
        self.test = pd.read_csv(self.test_data_path)
        self.imputer = SimpleImputer(strategy="median")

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

    def print_feature_stats(self, feature_name):
        print("Mean values:")
        print(f"Train feature {feature_name} mean: {self.train[feature_name].mean()}")
        print(f"Test feature {feature_name} mean: {self.test[feature_name].mean()}")
        print("Variance values:")
        print(f"train feature {feature_name} varianve: {self.train[feature_name].var()}")
        print(f"Test feature {feature_name} varianve: {self.test[feature_name].var()}")

    def check_na_values(self, check_train=False):
        #Default to check the values for test
        dataframe = "train" if check_train else "test"
        print(f"Nan counts for {dataframe}:")
        data = self.train if check_train else self.test
        features = data.columns
        data_len = len(data)
        for col in features:
            nan_count = data[col].isna().sum()
            print(f"NaN count for column {col} is {nan_count}")
            print(f"NaN % for column {col} is {nan_count/data_len}")
        print("------------------------------------------")

    def affine_transform_bad_train_column(self, feature_name):
        mean_test = self.test[feature_name].mean()
        std_test = self.test[feature_name].std()
        std_train = self.train[feature_name].std()
        mean_train = self.train[feature_name].mean()

        self.train[feature_name] = mean_test + (std_test/std_train)*(self.train[feature_name] - mean_train)

    def preprocess_data(self):
        # Count NaNs per row
        nan_counts = self.train.isna().sum(axis=1)
        self.train = self.train[nan_counts < 5].copy()

        add_isnan_col = ["isolated_conversion_units", "shared_conversion_units", "upper_collector_height", "harvesting_space", "core_reactor_size", "ownership_type"]
        affine_transform_columns = ["nexus_rating", "energy_footprint", "energy_flow_design","grid_connections", "external_collectors", "isolated_conversion_units"]
        drop_cols = []#["power_chambers", "energy_flow_design", "ambient_harvesters", "external_collectors"]#["grid_connections", "shielded_harvesters", "ambient_harvesters", "external_collectors", "shared_conversion_units", "isolated_conversion_units", "internal_collectors"]

        #Affine transform columns where test and train distributions differ
        for col in affine_transform_columns: 
            self.affine_transform_bad_train_column(col)
        
        #Completely remove high NaN columns
        for col in drop_cols:
            self.train.pop(col)
            self.test.pop(col)
        
        self.add_isNan_columns(add_isnan_col)

        for col in self.train.columns:
            self.impute_col(col)
        
        self.engineer_features()
    
    def add_isNan_columns(self, columns):
        for column in columns:
            self.train[column + "_missing"] = self.train[column].isna().astype(int)
            self.test[column + "_missing"] = self.test[column].isna().astype(int)

    def engineer_features(self):
        self.train["feat1"] = self.train["energy_footprint"]*self.train["core_reactor_size"]
        self.test["feat1"] = self.test["energy_footprint"]*self.test["core_reactor_size"]

        self.train["feat2"] = self.train["vertical_alignment"]*self.train["power_chambers"]
        self.test["feat2"] = self.test["vertical_alignment"]*self.test["power_chambers"]

        self.train["feat3"] = ((self.train["isolated_conversion_units_missing"]).astype(int) & (self.train["shared_conversion_units_missing"]).astype(int)).astype(int)
        self.test["feat3"] = ((self.test["isolated_conversion_units_missing"]).astype(int) & (self.test["shared_conversion_units_missing"]).astype(int)).astype(int)

    def impute_col(self, col):
        self.train[col] = self.imputer.fit_transform(self.train[[col]])
        self.test[col] = self.imputer.fit_transform(self.test[[col]])

    
    def rmsle(self, y_true, y_pred):
        """ Root Mean Squared Logarithmic Error """
        y_true = np.clip(np.array(y_true), a_min=0, a_max=None)
        y_pred = np.clip(np.array(y_pred), a_min=0, a_max=None)

        return np.sqrt(mean_squared_log_error(y_true, y_pred))
    
    def check_rmsle(self, y_true, y_preds):
        print('RMSLE: ', self.rmsle(y_true, y_preds))
        print('Required RMSLE: ', 0.294)

    def run(self):
        self.preprocess_data()
        model_weights = [0.7, 0.3]
        model_ensemble = [RandomForestRegressor(random_state=42, max_depth=17,min_samples_leaf=1, max_features=0.8566,
                                                 min_samples_split=6, n_estimators=317, bootstrap=True), 
                          xgb.XGBRegressor(objective='reg:squarederror', 
                                           n_estimators = 192, subsample=0.9, learning_rate= 0.0001, random_state=102, 
                                           max_depth=8, min_child_weight=4, colsample_bytree=0.69, gamma=2.9, reg_alpha=1, reg_lambda=0.98)]
        
        y_train = self.train.pop("nexus_rating")
        y_true = self.test.pop("nexus_rating")

        y_preds = np.zeros(shape=[len(y_true)])

        for i, model in enumerate(model_ensemble):
            model.fit(self.train, y_train)
            self.print_feature_importance(model, self.train.columns)
            y_preds += model_weights[i]*model.predict(self.test)

        self.check_rmsle(y_true, y_preds)

    def print_feature_importance(self, fitted_model, features):
        model_name = fitted_model.__class__.__name__
        importances = fitted_model.coef_ if isinstance(fitted_model, LinearRegression) else fitted_model.feature_importances_
        print(f"Feature importances for model {model_name}")
        for i in range(len(importances)):
            print(f"Feature {features[i]} has importance {importances[i]}")
        print("-----------------------------------------------")
        

        
        