# Repaso de algebra lineal

El ppt de la clase se puede encontrar en https://datacuber.cl/clases_UAI/tics579/clase-P2.html#/derivadas-parciales

La primera parte de la clase es un repaso de derivadas en una o varias funciones.
El gradiente (arreglo de derivadas parciales) indica el cambio instantáneo de una unidad de paso en las direcciones del "plano" sobre la función derivada. Con el gradiente hacemos producto punto por cualquier vector del que queramos saber su aumento.
El gradiente en si es el máximo valor que puede adoptar una derivada direccional.
Una transformación lineal puede alterar las dimensiones de los espacios, haciendo por ejemplo que se pase de una dimensión a n dimensiones tal que: $f: R^m -> R^n$
EL Jacobiano es la derivada parcial de cada componente de la transformación lineal en cada uno de las dimensiones de entrada (ver slide 8).
Dejaremos en standby el hecho de que $f(x) = Ax -> \Delta f = A$ solo se cumple cuando "las dimensiones calcen".
Automatic Differentiation es el método computacional que se utiliza para la resolución de derivadas, esto está explicado en la slide 14. básicamente se trata de descomponer el input en atomicidades muy simples, básicamente se van haciendo cambios de variables hasta simplificar de forma absurda la ecuación original.
Una vez llegamos al final, si nosotros queremos obtener las derivadas intermedias necesitamos retroceder e ir derivando por cada nodo. si hay una bifurcación entonces se suman los caminos. Se sacan todos los valores de los nodos bajo un punto definido especifico, después se aplican todos los valores obtenidos a la cadena. Desarrollo de un ejercicio en slide 15
El método de newton es una aproximación a los puntos raíces de una función a través del avance sobre el eje X y comparando con su derivada.

# Shallow models

El ppt de la clase se puede encontrar en https://datacuber.cl/clases_UAI/tics579/clase-1.html#/shallow-models

