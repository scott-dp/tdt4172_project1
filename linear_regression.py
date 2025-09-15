import numpy as np
import matplotlib.pyplot as plt
class LinearRegression():
    def __init__(self, learning_rate=0.0001, epochs=300):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.bias, self.weights = None, None
        self.learning_errors = None
        
    def fit(self, x, y):
        """
        Estimates parameters for the classifier
        
        Args:
            X (array<m,n>): a matrix of floats with
                m rows (#samples) and n columns (#features)
            y (array<m>): a vector of floats
        """
        self.weights = 0 # There is just one feature, therefor one weight
        self.bias = 0

        self.learning_errors = np.zeros((self.epochs, len(y)))

        for i in range(self.epochs):
            y_preds = self.predict(x)
            self.learning_errors[i] = (y_preds - y)
            grad_w, grad_b = self.get_gradients(x, y, y_preds)
            new_weights = self.weights - self.learning_rate*grad_w
            new_bias = self.bias - self.learning_rate*grad_b
            self.weights = new_weights
            self.bias = new_bias
        
        print(f"Training finished with weights: {self.weights} and bias: {self.bias}")
    
    def predict(self, x):
        return self.weights*x + self.bias

    def get_gradients(self, x, y, y_pred):
        '''
        using mean squared error as loss function
        '''
        grad_b = np.sum(y_pred - y)/(2*len(x))
        grad_w = np.sum((y_pred - y) * x)/(2*len(x))

        return (grad_w, grad_b)
    
    def plot_mean_learning_error_graph(self):
        mean_errors = [np.mean(ei) for ei in self.learning_errors]
        x_vals = range(1, len(mean_errors) + 1)

        plt.plot(x_vals, mean_errors)
        plt.title("Average error for each iteration of learning")
        plt.xlabel("Learning step")
        plt.ylabel("Mean error")
        plt.show()

    def plot_prediction_errors(self, y_preds, y_vals):
        errors = y_preds - y_vals
        plt.hist(errors, bins=40)
        plt.title("Errors distribution")
        plt.xlabel("Error")
        plt.ylabel("Number of occurences")
        plt.show()


    


class LogisticRegression():
    def __init__(self, learning_rate=0.1, epochs=500):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.train_accuracies=[]
        self.bias, self.weights = None, None
        self.prediction_threshold = 0.5
        
    def fit(self, x, y):
        """
        Estimates parameters for the classifier
        
        Args:
            X (array<m,n>): a matrix of floats with
                m rows (#samples) and n columns (#features)
            y (array<m>): a vector of floats
        """
        self.weights = np.zeros(x.shape[1])
        self.bias = 0

        for i in range(self.epochs):
            y_preds = self.predict_y(x)
            grad_w, grad_b = self.get_gradients(x, y, y_preds)
            new_weights = self.weights - self.learning_rate*grad_w
            new_bias = self.bias - self.learning_rate*grad_b
            self.weights = new_weights
            self.bias = new_bias
            
            self.train_accuracies.append(self.calculate_accuracy(y, y_preds))
        print(f"Training finished with weights: {self.weights} and bias: {self.bias}")

    def preprocess_data(self, x):
        x["x2"] = x["x0"] * x["x1"]
    
    def plot_features(self, data):
        plt.scatter(data["x0"], data["x1"], c=data["y"])
        plt.colorbar()
        plt.xlabel("x0")
        plt.ylabel("x1")
        plt.title("x0 vs. x1")
        plt.show()

    
    def calculate_accuracy(self, y, y_pred):
        diffs = y - self.classify_y(y_pred)
        num_correct = 0
        for i in diffs:
            if i == 0:
                num_correct+=1
        return float(num_correct)/len(diffs)

    def predict_z(self, x):
        return x @ self.weights + self.bias
    
    def predict(self, x):
        y_preds = self.predict_y(x)
        return self.classify_y(y_preds)
    
    def classify_y(self, y_preds, thresh=None):
        if (thresh == None):
            thresh = self.prediction_threshold
        return np.array([1 if y > thresh else 0 for y in y_preds])

    
    def sigmoid(self, z_vals):
        return 1/(1 + np.exp(-z_vals))
    
    def predict_y(self, x):
        return self.sigmoid(self.predict_z(x))

    def get_gradients(self, x, y, y_pred):
        grad_b = np.sum(y_pred - y)/len(x)

        grad_w = (x.transpose()@(y_pred - y))/len(x)


        return (grad_w, grad_b)
    
    def plot_y_distribution(self, y):
        plt.hist(y, bins=2)
        plt.show()

    def calculate_fpr(self, y_pred, y):
        '''
        FPR is the amount of rows we predicted to be positive (1) but actually were negative (0) devided by the amount of negatives
        '''
        fp_num = 0
        total_negative = 0
        for i in range(len(y)):
            y_true = y.iloc[i]
            y_pr = y_pred[i]
            if (y_true == 0):
                total_negative+=1
            if (y_pr == 1 and y_true == 0):
                fp_num+=1
        
        return fp_num/total_negative
    
    def calculate_tpr(self, y_pred, y):
        '''
        TPR is the amount of rows we predicted to be positive and actually were positive devided by the true amount of positives
        '''
        tp_num = 0
        total_positive = 0
        for i in range(len(y)):
            y_true = y.iloc[i]
            y_pr = y_pred[i]
            if (y_true == 1):
                total_positive+=1
            if (y_pr == 1 and y_true == 1):
                tp_num+=1
        
        return tp_num/total_positive


    def plot_ROC_curve(self, x, y):
        '''
        x should be x test data and y should be y test data
        '''
        points = 50
        steps = 1.0/50
        thresholds = np.arange(0,1, steps)
        y_preds_not_classified = self.predict_y(x)
        fprs = np.zeros(points)
        tprs = np.zeros(points)

        for i in range(len(thresholds)):
            y_classified = self.classify_y(y_preds_not_classified, thresholds[i])
            fprs[i] = self.calculate_fpr(y_classified, y)
            tprs[i] = self.calculate_tpr(y_classified, y)
        
        plt.scatter(fprs, tprs)
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.show()
        










