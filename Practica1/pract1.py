class Node:
# Clase nodo
    def __call__(self,x):
        return self.forward(x)
    def __str__(self):
        return str(self.out)
    
# El nodo principal para los tres modelos ser ́a el nodo de PreActivation que define la funci  ́on de preactivaci  ́on wx +b

# Define el nodo para la funci  ́on de entrop ́ıa cruzada binaria cuya funci  ́on es −y ln(f )+(1 −y)ln(1 −f )

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

x, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, n_informative=2, random_state=10)
x_train, x_eval, y_train, y_eval = train_test_split(x, y, test_size=0.3)
