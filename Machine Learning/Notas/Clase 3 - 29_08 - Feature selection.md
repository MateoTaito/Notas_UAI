Feature selection: técnica de reducción de dimensiones basadas en seleccionar features especificas para realizar el entrenamiento.
Para la selección debemos primero eliminar redundancia, luego irrelevancia.
Hay que tener cuidado con entrenar el modelo con variables que buscan ser predichas, lo que quiere decir que el accuracy será casi perfecto.
Es muy caro probar todos los conjuntos de variables para ver cual es el mejor, por lo que hay varias técnicas para esto. Una de las vistas es el ranking, en el cual se rankean las variables según su variabilidad u otras cosas vistas la clase pasada. Dentro de este mismo también hay estrategias de busqueda como foward selection o backward selection (no entendi esto)

# Clusters

Clustering significa "agrupar datos que tengan características similares" 
Un gran problema con los cluster es encontrar el valor agregado de ellos, ya que depende de las decisions que yo pueda tomar con respecto a la segmentación.  También está el tema de cuantos clusters pueden haber, lo cual depende siempre de hiperparametros.
