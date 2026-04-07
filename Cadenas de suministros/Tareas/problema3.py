import random
import matplotlib.pyplot as plt
import networkx as nx
from graficasNodos import graficar_proyecto
from nodo import Nodo    

def eliminar_dependencias_redundantes(nodos: list[Nodo]) -> int:
    for nodo in nodos:
        if len(nodo.precedentes) <= 1:
            continue 
        precedentes_a_eliminar = []
        for precedente_directo in nodo.precedentes:
            for otro_precedente in nodo.precedentes:
                if precedente_directo != otro_precedente:
                    if existe_camino(otro_precedente, precedente_directo):
                        precedentes_a_eliminar.append(otro_precedente)
                        break
        for precedente_redundante in precedentes_a_eliminar:
            nodo.eliminar_precedente(precedente_redundante)

def existe_camino(nodo_origen: Nodo, nodo_destino: Nodo) -> bool:
    if nodo_origen == nodo_destino:
        return True
    visitados = set()
    def dfs(nodo_actual):
        if nodo_actual.id in visitados:
            return False
        visitados.add(nodo_actual.id)
        for sucesor in nodo_actual.subsecuentes:
            if sucesor == nodo_destino:
                return True
            if dfs(sucesor):
                return True
        return False
    return dfs(nodo_origen)

def generarProyecto(tareas_totales: int, tareas_iniciales: int, tareas_finales: int):

    nodos = []
    for i in range(tareas_totales):
        nodos.append(Nodo(i+1, tiempo=random.randint(1, 10)))
    
    nodos_iniciales = []
    nodos_intermedios = []
    nodos_finales = []

    for i in range(tareas_iniciales):
        nodo_actual = nodos[i]
        nodo_actual.es_inicial_flag = True
        nodos_iniciales.append(nodo_actual)

    for i in range(tareas_totales - tareas_finales, tareas_totales):
        nodo_actual = nodos[i]
        nodo_actual.es_final_flag = True
        nodos_finales.append(nodo_actual)

    for nodo in nodos:
        if nodo.es_inicial_flag == False:
            if nodo.es_final_flag == False:
                nodos_intermedios.append(nodo) 

    for nodo_actual in nodos_iniciales:
        posibles_sucesores = nodos_intermedios
        n_conexiones = random.randint(1, min(4, len(posibles_sucesores)))
        sucesores = random.sample(posibles_sucesores, n_conexiones)
        for sucesor in sucesores:
            nodo_actual.agregar_subsecuente(sucesor)
    
    todos_enlazados = False
    while todos_enlazados == False:
        for nodo_actual in nodos_intermedios:
            posibles_sucesores = []
            for nodo in nodos:
                if len(nodo.precedentes) == 0:
                    if nodo.es_inicial_flag == False:
                        if nodo.id != nodo_actual.id:
                            posibles_sucesores.append(nodo)
            if len(nodo_actual.precedentes) != 0: 
                try:           
                    n_conexiones = random.randint(1, min(4, len(posibles_sucesores)))
                    sucesores = random.sample(posibles_sucesores, n_conexiones)
                    for sucesor in sucesores:
                        nodo_actual.agregar_subsecuente(sucesor)
                except ValueError:
                    n_conexiones = 1
        todos_enlazados = True
        for nodo in nodos:
            if len(nodo.precedentes) == 0:
                if nodo.es_inicial_flag == False:
                    todos_enlazados = False

    for nodo in nodos:
        if nodo.es_final_flag == False:
            if len(nodo.subsecuentes) == 0:
                posibles_sucesores = []
                for n in nodos:
                    if n.es_final_flag == True:
                        posibles_sucesores.append(n)
                sucesor = random.choice(posibles_sucesores)
                nodo.agregar_subsecuente(sucesor)

    eliminar_dependencias_redundantes(nodos)

    return nodos



nodos = generarProyecto(10, 2, 2)
print("Nodos generados:")
for nodo in nodos:
    print(nodo.__str__())
graficar_proyecto(nodos, "Proyecto de Gestión de Cadenas")