# Shallow models

Llegue 15 mins tarde, por lo que hay que estudiar todas las diapos de https://datacuber.cl/clases_UAI/tics579/clase-1.html#/red-neuronal-b%C3%A1sica-regresi%C3%B3n-log%C3%ADstica anteriores a la 11 (partes de esas estan en el anterior apunte de [[Clase 2 - 14_08 - Repaso de algebra y Shallow Models]])

Para aplicar el método de descomposición de funciones para su derivación tengo que procurar poder derivar todas las funciones que ocupe como reemplazo.

OJO: {$\sigma'(a) = \sigma(a)(1-\sigma(a)$}

Luego de encontrar el gradiente de la función Loss, deberemos optimizar con el metodo de movimiento en pos del gradiente para encontrar el mínimo de la función Loss, eso es entrenar y lo último mencionado se llama update function.

# Introducción a las redes neuronales

https://datacuber.cl/clases_UAI/tics579/clase-2.html

## ¿Por qué Machine Learning y Deep Learning no son lo mismo?

Uno es un subconjuntos de conocimientos del estudio del otro, siendo machine learning la contiene a deep learning
El ML es una rama que contiene muchas aristas las cuales son buenas (y mejores) que el DL en muchos casos, por lo que no podemos ignorar el resto de ML solo por que DL esté de moda.
Una de las principales diferencias es que en la mayoría del ML los features que se buscan generar son pre impuestos por los que hacen el modelo, mientras que el DL busca algoritmos que generen esas features de manera automática.
La mayoría del tiempo de ML se enfoca en armar las mejores variables posibles para la predicción, es decir que nosotros somos los que definimos cuales son los parámetros y en que combinación serán utilizados por el modelo. En deep learning lo que se busca no es probar parámetros distintos sino que arquitecturas distintas.
En el DL, una vez esté seleccionada la arquitecta se ocupa la mayor parte del tiempo en limpiar los datos, de hecho gpt ocupa una arquitectura muy similar desde el 2, pero han mejorado mucho los datasets.

## ¿Como se crean las features?

Existen varias formas, entre ellas podemos encontrar el investigar otra nueva variable, el crear un nueva con respecto a la combinación entre otras dos o más, etc.
Una forma de crear nuevas features de forma automática y que se usa mucho en DL consiste realizar una combinación lineal de las features existentes, lo que puede encontrar features que no podemos ver a simple vista pero que el modelo podrá utilizar. Por ejemplo podemos definir $\phi(X) = XW$ donde $W \in \mathbb{R}^{nxd}$ 

## Regresión logística + features

Aquí es donde se ve la primera capa, para el ejemplo anterior tenemos el primer modelo de DL que hemos visto que solo tiene una capa. 
OJO: que dependiendo las dimensiones de la matriz $W$ utilizada para la combinación lineal, podemos definir cuantos nodos va a tener la siguiente capa.
OJO2: Antes las capas eran los conjuntos de nodos, ahora se les suele decir nodos a las conexiones intermedias entre conjuntos de nodos y conjunto de nodos.

## ¿Que tan profundo puede ser mi modelo?

Cuanto quiera, pero realmente aquí el problema será la complejidad computacional dada la cantidad de cálculos que supone saltar de un conjunto de nodos a al resultado de la combinación lineal.
No nos olvidemos de que partiendo del dataset $X$ tenemos que la cantidad de capas que tiene el modelo deberá ser igual a la cantidad de combinaciones lineales que se realicen, es decir que algo como $XWKT$ va a ser una arquitectura de 4 capas (3 combinaciones y la de salida).

## El problema de una hipótesis lineal

Como se puede ver en https://datacuber.cl/clases_UAI/tics579/clase-2.html#/el-problema-de-una-hip%C3%B3tesis-lineal hacer hipótesis lineales tiene muchos casos donde palidecen bastante. 

### Entonces ¿Cómo solucionamos este problema?

Hacemos lo que se conoce como una transformación Affine, lo que significa que agregaremos un bias a nuestra transformación lineal. Lo que nos permite la anterior operación es salirnos del origen en cuanto al corte visto en el link de antes.
Más específicamente se ocupa un broadcasting a un bias.

## Definición formal de una red profunda

					$hθ(X)=σ_{L+1}(ϕL(X)W_{L+1}+bT_{L+1})$
					
## Entrenando una red neuronal a mano

