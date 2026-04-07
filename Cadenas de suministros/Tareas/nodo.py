import random
import matplotlib.pyplot as plt
import networkx as nx

class Nodo:
    def __init__(self, id_nodo: int, tiempo: int = 0):

        self.id = id_nodo
        self.tiempo = tiempo
        self.precedentes: list['Nodo'] = []
        self.subsecuentes: list['Nodo'] = []
        self.es_inicial_flag = False
        self.es_final_flag = False
    
    def agregar_precedente(self, nodo: 'Nodo') -> None:
        if nodo not in self.precedentes:
            self.precedentes.append(nodo)
            if self not in nodo.subsecuentes:
                nodo.subsecuentes.append(self)
    
    def agregar_subsecuente(self, nodo: 'Nodo') -> None:
        if nodo not in self.subsecuentes:
            self.subsecuentes.append(nodo)
            if self not in nodo.precedentes:
                nodo.precedentes.append(self)
    
    def eliminar_precedente(self, nodo: 'Nodo') -> None:
        if nodo in self.precedentes:
            self.precedentes.remove(nodo)
            if self in nodo.subsecuentes:
                nodo.subsecuentes.remove(self)
    
    def es_inicial(self) -> bool:
        return len(self.precedentes) == 0
    
    def es_final(self) -> bool:
        return len(self.subsecuentes) == 0
    
    def get_ids_precedentes(self) -> list[int]:
        return [nodo.id for nodo in self.precedentes]
    
    def get_ids_subsecuentes(self) -> list[int]:
        return [nodo.id for nodo in self.subsecuentes]
    
    def __str__(self) -> str:
        precedentes_ids = self.get_ids_precedentes()
        subsecuentes_ids = self.get_ids_subsecuentes()
        return f"Nodo {self.id} (t={self.tiempo}) - Prec: {precedentes_ids} - Subs: {subsecuentes_ids} - es final: {self.es_final_flag} - es inicial: {self.es_inicial_flag}"
