class Node:
# Clase nodo
    def __call__(self,x):
        return self.forward(x)
    def __str__(self):
        return str(self.out)