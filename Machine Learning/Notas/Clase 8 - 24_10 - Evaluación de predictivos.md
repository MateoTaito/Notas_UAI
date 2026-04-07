
En cuanto a la pregunta del principio, para comparar dos modelos en base a sus errores debemos saber cual es la desviación estandar del error si o si, pues depende siempre de la muestra de donde fue sacado el error. En caso de ser real se asume que la desviación estandar es 0 dado a que no existe una diferencia entre el error de la muestra y de la población.

Ya subieron la tarea 2... Es de clasificación, stack generalization hay que aprenderlo por nuestra cuenta. Gran parte de la tarea es saber entender los datos, limpiarlos y entrenarlo. Hacer todo con suficiente antelación.

Curva ROC: [[08 Predictivo Evaluacion.key.pdf#page=61&selection=28,42,30,3|08 Predictivo Evaluacion.key, página 61]]
- SOLO CALCULABLE PARA METODOS QUE DAN PROBABILIDADES
- Esta curva lo que nos dice es la relación entre la probabilidad de ser true positive vs false positive. 
- Se ocupa para definir el thereshold, la curva indica para que valores del mismo estamos definiendo los ratios de los positivos que vamos a tener.
- La calidad de un modelo para calificar se define como el area bajo la curva que va entre 0,5 y 1.
- El problema es que esa medición es una estimación puntual (muestra especifica)
- El auc no tiene nada que ver con el thereshold que definimos, para definir ese último se pueden usar varias euristicas, entre ellas tenemos las que vemos en > [[08 Predictivo Evaluacion.key.pdf#page=68&selection=2,5,2,33|08 Predictivo Evaluacion.key, página 68]]

Comparando modelos: 
- Es recomendable usar gráficos para explicar de forma simple, pero LA TABLA TIENE QUE IR EN LA TAREA como se ve en [[08 Predictivo Evaluacion.key.pdf#page=73&selection=0,33,2,7|08 Predictivo Evaluacion.key, página 73]]
- Base Line es lo que en la literatura se usaba desde antes de aplicar lo que estamos proponiendo

Búsqueda de hiperparametros:
- Esta parte requiere demasiado poder computacional dado a que requiere entrenar y evaluar modelos para cada una de las combinaciones de hiperparámetros
- Hay que tener muy en cuenta las combinaciones que estamos evaluando, pues podemos muchas veces estar tomando decisiones estúpidas y quemando recursos de forma weona
- Hay varios métodos para optimizar esta busqueda, están todas en el ppt.

Pipeline para realizar modelos predictivos:
- seleccionar datos
- preprocesar datos: como lo que siempre hacemos en clases, esto incluye limpieza, decisiones, muestreo, etc.
- 